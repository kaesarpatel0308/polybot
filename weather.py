import json
import logging
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import requests

from config import (
    ENTRY_THRESHOLD,
    EXIT_THRESHOLD,
    MAX_WEATHER_TRADES_PER_RUN,
    MIN_HOURS_TO_RESOLUTION,
    NWS_BASE_URL,
    SIMULATION_FILE,
    WEATHER_CITIES,
)

if TYPE_CHECKING:
    from executor import TradeExecutor
    from fees import FeeCalculator
    from risk import RiskManager
    from scanner import MarketScanner

logger = logging.getLogger(__name__)

# NWS office/gridpoint mappings per city
NWS_GRIDS = {
    "nyc":     {"office": "OKX", "gridX": 33,  "gridY": 37},
    "chicago": {"office": "LOT", "gridX": 75,  "gridY": 65},
    "miami":   {"office": "MFL", "gridX": 110, "gridY": 52},
    "dallas":  {"office": "FWD", "gridX": 83,  "gridY": 68},
    "seattle": {"office": "SEW", "gridX": 124, "gridY": 67},
    "atlanta": {"office": "FFC", "gridX": 51,  "gridY": 88},
}

# Nearest observation station per city (ICAO codes)
NWS_STATIONS = {
    "nyc":     "KLGA",
    "chicago": "KORD",
    "miami":   "KMIA",
    "dallas":  "KDAL",
    "seattle": "KSEA",
    "atlanta": "KATL",
}


class WeatherTrader:
    """Executes the NWS-forecast → temperature-bucket Polymarket strategy."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "polybot/1.0 kaesarpatel0308@gmail.com",
            "Accept": "application/geo+json",
        })

    # ------------------------------------------------------------------
    # NWS data
    # ------------------------------------------------------------------

    def get_nws_forecast(self, city: str) -> float | None:
        """Return today's forecast high temperature (°F) from NWS gridpoints."""
        grid = NWS_GRIDS.get(city)
        if not grid:
            logger.warning("No NWS grid configured for city: %s", city)
            return None
        url = f"{NWS_BASE_URL}/gridpoints/{grid['office']}/{grid['gridX']},{grid['gridY']}/forecast"
        try:
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            periods = data.get("properties", {}).get("periods", [])
            today_str = date.today().strftime("%Y-%m-%d")
            for period in periods:
                start = period.get("startTime", "")
                if today_str in start and period.get("isDaytime", True):
                    temp = period.get("temperature")
                    unit = period.get("temperatureUnit", "F")
                    if temp is not None:
                        temp = float(temp)
                        if unit == "C":
                            temp = temp * 9 / 5 + 32
                        logger.info("NWS forecast high for %s: %.1f°F", city, temp)
                        return temp
            # Fallback: return the first daytime period
            for period in periods:
                if period.get("isDaytime", True):
                    temp = period.get("temperature")
                    if temp is not None:
                        return float(temp)
        except requests.RequestException as exc:
            logger.error("NWS forecast fetch failed for %s: %s", city, exc)
        return None

    def get_nws_observation(self, city: str) -> float | None:
        """Return the most recent observed temperature (°F) from the nearest station."""
        station = NWS_STATIONS.get(city)
        if not station:
            return None
        url = f"{NWS_BASE_URL}/stations/{station}/observations/latest"
        try:
            resp = self.session.get(url, timeout=10)
            resp.raise_for_status()
            props = resp.json().get("properties", {})
            temp_c = props.get("temperature", {}).get("value")
            if temp_c is not None:
                temp_f = temp_c * 9 / 5 + 32
                logger.info("NWS observation for %s: %.1f°F", city, temp_f)
                return round(temp_f, 1)
        except requests.RequestException as exc:
            logger.error("NWS observation fetch failed for %s: %s", city, exc)
        return None

    # ------------------------------------------------------------------
    # Bucket matching
    # ------------------------------------------------------------------

    def map_temp_to_bucket(
        self,
        forecast_temp: float,
        available_markets: list[dict],
    ) -> dict | None:
        """
        Find which market's bucket contains forecast_temp.
        Returns the matching market dict (with bucket_range and market_id) or None.
        """
        import re
        for market in available_markets:
            bucket = market.get("bucket_range", "")
            # Parse "72-75°F" style
            m = re.match(r"(\d+)-(\d+)", bucket)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                if lo <= forecast_temp <= hi:
                    return market
            # Parse "above Nnn°F" / "below Nnn°F"
            m2 = re.match(r"(above|below|over|under)\s*(\d+)", bucket, re.IGNORECASE)
            if m2:
                direction = m2.group(1).lower()
                threshold = float(m2.group(2))
                if direction in ("above", "over") and forecast_temp > threshold:
                    return market
                if direction in ("below", "under") and forecast_temp < threshold:
                    return market
        return None

    # ------------------------------------------------------------------
    # Opportunity discovery
    # ------------------------------------------------------------------

    def find_weather_opportunities(
        self,
        scanner: "MarketScanner",
        fee_calculator: "FeeCalculator",
    ) -> list[dict]:
        """
        For each configured city, fetch NWS forecast and check if there is a
        profitable YES entry on the matching temperature bucket market.
        """
        today_str = date.today().isoformat()
        weather_markets = scanner.find_weather_markets(today_str)
        opportunities = []

        for city in WEATHER_CITIES:
            forecast_temp = self.get_nws_forecast(city)
            if forecast_temp is None:
                logger.warning("No forecast for %s, skipping", city)
                continue

            city_markets = [m for m in weather_markets if m.get("city") == city]
            if not city_markets:
                logger.info("No weather markets found for %s on %s", city, today_str)
                continue

            matching_market = self.map_temp_to_bucket(forecast_temp, city_markets)
            if not matching_market:
                logger.info(
                    "Forecast %.1f°F for %s does not match any bucket",
                    forecast_temp, city,
                )
                continue

            yes_price = matching_market.get("yes_price")
            hours_left = matching_market.get("hours_to_resolution")

            if yes_price is None or yes_price > ENTRY_THRESHOLD:
                logger.info(
                    "%s: YES price %.3f above entry threshold %.3f, skip",
                    city, yes_price or 0, ENTRY_THRESHOLD,
                )
                continue

            if hours_left is None or hours_left < MIN_HOURS_TO_RESOLUTION:
                logger.info("%s: only %.1fh to resolution, skip", city, hours_left or 0)
                continue

            # Check profitability: edge = (1 - yes_price) if forecast matches bucket
            raw_edge_pct = (1.0 - yes_price) - yes_price   # rough edge vs cost
            position_size = min(max(yes_price * 10, 2.0), 50.0)  # placeholder sizing
            if not fee_calculator.is_trade_profitable(position_size, raw_edge_pct):
                logger.info("%s: not profitable after fees, skip", city)
                continue

            opportunities.append({
                "city": city,
                "forecast_temp": forecast_temp,
                "bucket_range": matching_market.get("bucket_range"),
                "market_id": matching_market.get("market_id"),
                "yes_price": yes_price,
                "edge_vs_threshold": round(ENTRY_THRESHOLD - yes_price, 4),
                "hours_to_resolution": hours_left,
                "market_title": matching_market.get("title"),
            })

        logger.info("find_weather_opportunities: %d opportunities found", len(opportunities))
        return opportunities

    # ------------------------------------------------------------------
    # Position monitoring
    # ------------------------------------------------------------------

    def check_exit_conditions(self, open_positions: list[dict]) -> list[dict]:
        """
        Return positions where current YES price has risen above EXIT_THRESHOLD.
        open_positions: list of dicts with market_id, yes_price (current).
        """
        exit_list = []
        for pos in open_positions:
            current_price = pos.get("yes_price", 0)
            if current_price >= EXIT_THRESHOLD:
                exit_list.append({**pos, "exit_reason": f"YES price {current_price:.3f} >= exit threshold {EXIT_THRESHOLD}"})
        return exit_list

    # ------------------------------------------------------------------
    # Session runner
    # ------------------------------------------------------------------

    def run_weather_session(
        self,
        scanner: "MarketScanner",
        executor: "TradeExecutor | None",
        fee_calculator: "FeeCalculator",
        risk_manager: "RiskManager",
        mode: str = "signal",
    ) -> list[dict]:
        """
        mode = 'signal' : print opportunities only, no trades
        mode = 'paper'  : simulate trades in simulation.json
        mode = 'live'   : execute real orders via executor
        Returns list of action dicts for the session log.
        """
        logger.info("=== WeatherTrader session starting (mode=%s) ===", mode)
        opportunities = self.find_weather_opportunities(scanner, fee_calculator)
        actions = []
        trades_this_run = 0

        for opp in opportunities:
            if trades_this_run >= MAX_WEATHER_TRADES_PER_RUN:
                logger.info("Reached MAX_WEATHER_TRADES_PER_RUN=%d, stopping", MAX_WEATHER_TRADES_PER_RUN)
                break

            action_record = {**opp, "mode": mode, "timestamp": datetime.now(timezone.utc).isoformat()}

            if mode == "signal":
                action_record["action"] = "SIGNAL"
                logger.info(
                    "[SIGNAL] %s | forecast=%.1f°F | bucket=%s | YES=%.3f | edge=%.3f | hours=%.1f",
                    opp["city"], opp["forecast_temp"], opp["bucket_range"],
                    opp["yes_price"], opp["edge_vs_threshold"], opp["hours_to_resolution"],
                )

            elif mode == "paper":
                sim = self._load_simulation()
                position_size = round(min(opp["yes_price"] * 20, 10.0), 2)  # small paper size
                if risk_manager.can_open_position(position_size):
                    sim["virtual_balance"] -= position_size
                    leg = {
                        **opp,
                        "size_usd": position_size,
                        "entry_time": datetime.now(timezone.utc).isoformat(),
                    }
                    sim["open_legs"].append(leg)
                    self._save_simulation(sim)
                    action_record["action"] = "PAPER_BUY"
                    action_record["size_usd"] = position_size
                    logger.info("[PAPER] BUY %.2f YES on %s @ %.3f", position_size, opp["city"], opp["yes_price"])
                    trades_this_run += 1
                else:
                    action_record["action"] = "SKIP_RISK"
                    logger.info("[PAPER] SKIP %s — risk limit", opp["city"])

            elif mode == "live":
                if executor is None:
                    logger.error("Live mode requires executor; skipping %s", opp["city"])
                    action_record["action"] = "SKIP_NO_EXECUTOR"
                else:
                    position_size = risk_manager.size_position(
                        edge_pct=opp["edge_vs_threshold"],
                        confidence="medium",
                    )
                    if risk_manager.can_open_position(position_size):
                        try:
                            result = executor.buy_shares(
                                market_id=opp["market_id"],
                                outcome="YES",
                                size_usd=position_size,
                                order_type="limit",
                            )
                            action_record["action"] = "LIVE_BUY"
                            action_record["order"] = result
                            action_record["size_usd"] = position_size
                            risk_manager.log_trade({**action_record})
                            trades_this_run += 1
                            logger.info("[LIVE] BUY %.2f YES on %s @ %.3f", position_size, opp["city"], opp["yes_price"])
                        except Exception as exc:
                            action_record["action"] = "ERROR"
                            action_record["error"] = str(exc)
                            logger.error("[LIVE] Failed to buy %s: %s", opp["city"], exc)
                    else:
                        action_record["action"] = "SKIP_RISK"

            actions.append(action_record)

        # Check exits for paper mode
        if mode == "paper":
            self._check_paper_exits(risk_manager)

        return actions

    # ------------------------------------------------------------------
    # Simulation helpers
    # ------------------------------------------------------------------

    def _load_simulation(self) -> dict:
        path = Path(SIMULATION_FILE)
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        return {"virtual_balance": 50.0, "open_legs": [], "closed_legs": [], "pnl": 0.0}

    def _save_simulation(self, sim: dict) -> None:
        Path(SIMULATION_FILE).write_text(json.dumps(sim, indent=2))

    def _check_paper_exits(self, risk_manager: "RiskManager") -> None:
        sim = self._load_simulation()
        remaining = []
        for leg in sim.get("open_legs", []):
            current_price = leg.get("yes_price", 0)  # In live would re-fetch; paper uses static
            if current_price >= EXIT_THRESHOLD:
                pnl = (EXIT_THRESHOLD - leg["yes_price"]) * (leg.get("size_usd", 0) / leg["yes_price"])
                sim["pnl"] = sim.get("pnl", 0) + pnl
                sim["virtual_balance"] += leg.get("size_usd", 0) + pnl
                leg["exit_price"] = EXIT_THRESHOLD
                leg["pnl"] = pnl
                sim.setdefault("closed_legs", []).append(leg)
                logger.info("[PAPER] EXIT %s leg — pnl=%.4f", leg.get("city"), pnl)
            else:
                remaining.append(leg)
        sim["open_legs"] = remaining
        self._save_simulation(sim)
