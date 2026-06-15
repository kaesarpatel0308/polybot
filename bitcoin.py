import logging
import math
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import requests

from config import (
    BTC_MAX_HOURS_TO_RESOLUTION,
    BTC_MIN_HOURS_TO_RESOLUTION,
    BTC_SCAN_INTERVAL_SECONDS,
    GAMMA_BASE_URL,
    MAX_BTC_POSITION_USD,
    MAX_BTC_POSITIONS,
    ORACLE_LAG_THRESHOLD_USD,
    SIMULATION_FILE,
)

if TYPE_CHECKING:
    from executor import TradeExecutor
    from fees import FeeCalculator
    from risk import RiskManager
    from scanner import MarketScanner

logger = logging.getLogger(__name__)

BINANCE_URL  = "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"
COINBASE_URL = "https://api.coinbase.com/v2/prices/BTC-USD/spot"
KRAKEN_URL   = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"

# Maximum divergence between exchanges before flagging
_DIVERGENCE_THRESHOLD = 0.003  # 0.3%


class BitcoinTrader:
    """
    Trades Polymarket BTC price markets using exchange spot consensus
    and Black-Scholes-style digital option probability.

    Mirrors the WeatherTrader pattern exactly:
    signal / paper / live modes, same session runner signature.
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "polybot/1.0"})

    # ------------------------------------------------------------------
    # Spot price consensus
    # ------------------------------------------------------------------

    def get_btc_spot_consensus(self) -> dict:
        """
        Fetch BTC spot from Binance, Coinbase, and Kraken.
        Returns median price and flags if any source diverges > 0.3%.
        """
        prices: dict[str, float | None] = {
            "binance": None, "coinbase": None, "kraken": None,
        }

        try:
            r = self.session.get(BINANCE_URL, timeout=8)
            r.raise_for_status()
            prices["binance"] = float(r.json()["price"])
        except Exception as exc:
            logger.debug("Binance spot error: %s", exc)

        try:
            r = self.session.get(COINBASE_URL, timeout=8)
            r.raise_for_status()
            prices["coinbase"] = float(r.json()["data"]["amount"])
        except Exception as exc:
            logger.debug("Coinbase spot error: %s", exc)

        try:
            r = self.session.get(KRAKEN_URL, timeout=8)
            r.raise_for_status()
            data = r.json()["result"]
            pair = list(data.keys())[0]
            prices["kraken"] = float(data[pair]["c"][0])
        except Exception as exc:
            logger.debug("Kraken spot error: %s", exc)

        valid = [p for p in prices.values() if p is not None]
        if not valid:
            return {"price": 0.0, "divergence_pct": 0.0, "flagged": True, "sources": prices}

        valid_sorted = sorted(valid)
        median = valid_sorted[len(valid_sorted) // 2]
        divergence_pct = max(abs(p - median) / median for p in valid)

        logger.info(
            "BTC consensus: $%.0f | binance=%.0f coinbase=%.0f kraken=%.0f | div=%.3f%%",
            median,
            prices.get("binance") or 0,
            prices.get("coinbase") or 0,
            prices.get("kraken") or 0,
            divergence_pct * 100,
        )

        return {
            "price": median,
            "divergence_pct": round(divergence_pct, 6),
            "flagged": divergence_pct > _DIVERGENCE_THRESHOLD,
            "sources": prices,
        }

    # ------------------------------------------------------------------
    # Volatility
    # ------------------------------------------------------------------

    def get_btc_volatility(self, window_hours: float = 24.0) -> float:
        """
        Calculate annualized realized volatility from Binance hourly klines.
        Returns annualized vol as decimal (e.g., 0.65 = 65%).
        """
        limit = max(2, int(window_hours) + 1)
        try:
            r = self.session.get(
                BINANCE_KLINES_URL,
                params={"symbol": "BTCUSDT", "interval": "1h", "limit": limit},
                timeout=10,
            )
            r.raise_for_status()
            klines = r.json()
            closes = [float(k[4]) for k in klines]
            if len(closes) < 2:
                return 0.65

            log_returns = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
            n = len(log_returns)
            mean = sum(log_returns) / n
            variance = sum((x - mean) ** 2 for x in log_returns) / max(n - 1, 1)
            hourly_vol = math.sqrt(variance)
            annualized = hourly_vol * math.sqrt(8760)
            return round(annualized, 4)
        except Exception as exc:
            logger.debug("get_btc_volatility error: %s", exc)
            return 0.65  # sensible default for BTC

    # ------------------------------------------------------------------
    # Market discovery
    # ------------------------------------------------------------------

    def find_btc_markets(self, scanner: "MarketScanner") -> list[dict]:
        """Fetch active BTC price markets from Polymarket Gamma API."""
        try:
            resp = scanner._get(
                GAMMA_BASE_URL,
                "/markets",
                params={"tag": "crypto", "active": "true", "limit": 100},
            )
            all_markets = resp if isinstance(resp, list) else resp.get("markets", [])
        except Exception as exc:
            logger.error("find_btc_markets error: %s", exc)
            return []

        btc_markets = []
        for m in all_markets:
            title = (m.get("question") or m.get("title") or "").lower()
            if "bitcoin" not in title and "btc" not in title:
                continue

            close_time = m.get("endDate") or m.get("close_time") or ""
            hours = self._hours_until(close_time)
            if not (BTC_MIN_HOURS_TO_RESOLUTION <= hours <= BTC_MAX_HOURS_TO_RESOLUTION):
                continue

            yes_price = self._extract_yes_price(m)
            strike = self._parse_strike_price(m.get("question") or m.get("title") or "")
            direction = self._parse_direction(m.get("question") or m.get("title") or "")

            btc_markets.append({
                "id": m.get("id") or m.get("conditionId") or "",
                "conditionId": m.get("conditionId") or m.get("id") or "",
                "title": m.get("question") or m.get("title") or "",
                "yes_price": yes_price,
                "no_price": round(1 - yes_price, 4),
                "volume": float(m.get("volume") or m.get("volumeNum") or 0),
                "hours_to_resolution": hours,
                "strike_price": strike,
                "direction": direction,
                "platform": "polymarket",
            })

        logger.info("find_btc_markets: %d BTC markets found", len(btc_markets))
        return btc_markets

    # ------------------------------------------------------------------
    # Probability estimation (Black-Scholes digital option)
    # ------------------------------------------------------------------

    def estimate_strike_probability(
        self,
        spot_price: float,
        strike_price: float,
        hours_to_resolution: float,
        volatility: float,
    ) -> float:
        """
        Probability BTC is above strike at resolution time.
        Uses N(d2) from Black-Scholes for a digital call option.
        d2 = (ln(S/K) - 0.5*σ²*T) / (σ*√T)
        T = hours_to_resolution / 8760 (fraction of year)
        """
        try:
            from scipy.stats import norm
        except ImportError:
            # Fallback: simple normal approximation without scipy
            return self._estimate_probability_fallback(spot_price, strike_price, hours_to_resolution, volatility)

        if spot_price <= 0 or strike_price <= 0 or hours_to_resolution <= 0 or volatility <= 0:
            return 0.5

        T = hours_to_resolution / 8760
        ln_sk = math.log(spot_price / strike_price)
        d2 = (ln_sk - 0.5 * volatility ** 2 * T) / (volatility * math.sqrt(T))
        prob = float(norm.cdf(d2))
        return round(max(0.0, min(1.0, prob)), 4)

    @staticmethod
    def _estimate_probability_fallback(spot: float, strike: float, hours: float, vol: float) -> float:
        """Manual normal CDF approximation for environments without scipy."""
        if spot <= 0 or strike <= 0 or hours <= 0 or vol <= 0:
            return 0.5
        T = hours / 8760
        d2 = (math.log(spot / strike) - 0.5 * vol ** 2 * T) / (vol * math.sqrt(T))

        # Abramowitz and Stegun approximation for N(d2)
        def _norm_cdf(x: float) -> float:
            t = 1 / (1 + 0.2316419 * abs(x))
            poly = t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
            return 1 - (1 / math.sqrt(2 * math.pi)) * math.exp(-x ** 2 / 2) * poly if x >= 0 else 1 - _norm_cdf(-x)

        return round(max(0.0, min(1.0, _norm_cdf(d2))), 4)

    # ------------------------------------------------------------------
    # Oracle lag check
    # ------------------------------------------------------------------

    def check_oracle_lag(self, market: dict, spot_price: float) -> bool:
        """
        Return True (flagged) if Polymarket's oracle price is more than
        ORACLE_LAG_THRESHOLD_USD stale AND resolution is within 1 hour.
        """
        hours = float(market.get("hours_to_resolution") or 999)
        if hours > 1.0:
            return False
        strike = market.get("strike_price")
        if not strike or not spot_price:
            return False
        yes_price = float(market.get("yes_price") or 0.5)
        # Approximate oracle implied price from YES price and strike
        # If YES price implies spot >> current spot, oracle may be lagging
        implied_spot_distance = abs(yes_price - 0.5) * 2 * spot_price
        lag = abs(implied_spot_distance - abs(spot_price - float(strike)))
        return lag > ORACLE_LAG_THRESHOLD_USD

    # ------------------------------------------------------------------
    # Opportunity finder
    # ------------------------------------------------------------------

    def find_btc_opportunities(
        self,
        scanner: "MarketScanner",
        fee_calculator: "FeeCalculator",
    ) -> list[dict]:
        """
        For each active BTC market, calculate true probability using spot
        consensus and volatility, compare to market YES price, return
        opportunities where edge exceeds fee threshold.
        """
        consensus = self.get_btc_spot_consensus()
        if consensus["flagged"]:
            logger.warning("BTC: exchange divergence detected, skipping opportunities")
            return []

        spot_price = consensus["price"]
        if spot_price <= 0:
            logger.warning("BTC: no spot price available")
            return []

        volatility = self.get_btc_volatility()
        markets = self.find_btc_markets(scanner)
        opportunities = []

        for market in markets:
            strike_price = market.get("strike_price")
            if not strike_price:
                continue

            hours = float(market.get("hours_to_resolution") or 0)
            direction = market.get("direction", "above")
            yes_price = float(market.get("yes_price") or 0.5)

            true_prob = self.estimate_strike_probability(spot_price, strike_price, hours, volatility)
            if direction == "below":
                true_prob = 1.0 - true_prob

            edge_pct = round(true_prob - yes_price, 4)
            position_size = min(MAX_BTC_POSITION_USD, max(2.0, abs(edge_pct) * 100))

            if abs(edge_pct) < 0.03:
                continue
            if not fee_calculator.is_trade_profitable(position_size, abs(edge_pct)):
                continue

            oracle_lagging = self.check_oracle_lag(market, spot_price)

            action = "buy_yes" if edge_pct > 0 else "buy_no"
            opportunities.append({
                **market,
                "spot_price": spot_price,
                "true_probability": true_prob,
                "edge_pct": edge_pct,
                "volatility": volatility,
                "oracle_lagging": oracle_lagging,
                "recommended_action": action,
                "position_size": position_size,
            })

        logger.info("find_btc_opportunities: %d opportunities found", len(opportunities))
        return opportunities

    # ------------------------------------------------------------------
    # Session runner (mirrors WeatherTrader.run_weather_session exactly)
    # ------------------------------------------------------------------

    def run_btc_session(
        self,
        scanner: "MarketScanner",
        executor: "TradeExecutor | None",
        fee_calculator: "FeeCalculator",
        risk_manager: "RiskManager",
        mode: str = "signal",
    ) -> list[dict]:
        """
        mode = 'signal' : print opportunities only
        mode = 'paper'  : simulate trades in simulation.json
        mode = 'live'   : execute real orders via executor
        Returns list of action dicts for the session log.
        """
        logger.info("=== BitcoinTrader session starting (mode=%s) ===", mode)
        opportunities = self.find_btc_opportunities(scanner, fee_calculator)
        actions = []
        trades_this_run = 0

        for opp in opportunities:
            if trades_this_run >= MAX_BTC_POSITIONS:
                logger.info("BTC: reached MAX_BTC_POSITIONS=%d, stopping", MAX_BTC_POSITIONS)
                break

            action_record = {**opp, "mode": mode, "timestamp": datetime.now(timezone.utc).isoformat()}

            if mode == "signal":
                action_record["action"] = "SIGNAL"
                logger.info(
                    "[BTC/SIGNAL] %s | spot=$%.0f | strike=$%.0f | true_p=%.3f | yes=%.3f | edge=%.3f%% | h=%.1f%s",
                    opp["title"][:50],
                    opp["spot_price"],
                    opp.get("strike_price") or 0,
                    opp["true_probability"],
                    opp["yes_price"],
                    opp["edge_pct"] * 100,
                    opp["hours_to_resolution"],
                    " ⚠️oracle_lag" if opp.get("oracle_lagging") else "",
                )

            elif mode == "paper":
                position_size = min(opp["position_size"], MAX_BTC_POSITION_USD)
                if risk_manager.can_open_position(position_size):
                    sim = self._load_simulation()
                    sim["virtual_balance"] -= position_size
                    sim.setdefault("open_legs", []).append({
                        **opp, "size_usd": position_size,
                        "entry_time": datetime.now(timezone.utc).isoformat(),
                    })
                    self._save_simulation(sim)
                    action_record["action"] = "PAPER_BUY"
                    action_record["size_usd"] = position_size
                    logger.info(
                        "[BTC/PAPER] BUY %.2f on %s | edge=%.3f%%",
                        position_size, opp["title"][:40], opp["edge_pct"] * 100,
                    )
                    trades_this_run += 1
                    risk_manager.log_trade({**action_record})
                else:
                    action_record["action"] = "SKIP_RISK"

            elif mode == "live":
                if executor is None:
                    action_record["action"] = "SKIP_NO_EXECUTOR"
                    logger.error("BTC: live mode requires executor; skipping")
                else:
                    position_size = risk_manager.size_position(
                        abs(opp["edge_pct"]), "medium", max_size=MAX_BTC_POSITION_USD
                    )
                    if risk_manager.can_open_position(position_size):
                        try:
                            outcome = "YES" if opp["recommended_action"] == "buy_yes" else "NO"
                            result = executor.buy_shares(
                                market_id=opp["id"],
                                outcome=outcome,
                                size_usd=position_size,
                                order_type="limit",
                            )
                            action_record["action"] = "LIVE_BUY"
                            action_record["order"] = result
                            action_record["size_usd"] = position_size
                            risk_manager.log_trade({**action_record})
                            trades_this_run += 1
                            logger.info(
                                "[BTC/LIVE] BUY %.2f %s on %s @ %.3f",
                                position_size, outcome, opp["title"][:40], opp["yes_price"],
                            )
                        except Exception as exc:
                            action_record["action"] = "ERROR"
                            action_record["error"] = str(exc)
                            logger.error("[BTC/LIVE] Failed: %s", exc)
                    else:
                        action_record["action"] = "SKIP_RISK"

            actions.append(action_record)

        return actions

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_strike_price(title: str) -> float | None:
        patterns = [
            r"\$([0-9,]+(?:\.[0-9]+)?)[Kk]?\b",
            r"([0-9,]+(?:\.[0-9]+)?)[Kk]?\s*(?:USD|USDT)",
        ]
        for pat in patterns:
            m = re.search(pat, title.replace(",", ""))
            if m:
                val = float(m.group(1).replace(",", ""))
                if "k" in title[m.start():m.end()].lower():
                    val *= 1000
                if val > 1000:
                    return val
        return None

    @staticmethod
    def _parse_direction(title: str) -> str:
        title_lower = title.lower()
        if any(w in title_lower for w in ("above", "over", "exceed", "surpass", "hit")):
            return "above"
        if any(w in title_lower for w in ("below", "under", "fall", "drop")):
            return "below"
        return "above"

    @staticmethod
    def _extract_yes_price(market: dict) -> float:
        for key in ("outcomePrices", "outcome_prices"):
            val = market.get(key)
            if val:
                try:
                    prices = val if isinstance(val, list) else [v for v in val]
                    return float(prices[0])
                except Exception:
                    pass
        return float(market.get("yes_price") or 0.5)

    @staticmethod
    def _hours_until(iso_str: str) -> float:
        if not iso_str:
            return 0.0
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, delta / 3600)
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Simulation helpers (mirrors weather.py exactly)
    # ------------------------------------------------------------------

    def _load_simulation(self) -> dict:
        from pathlib import Path
        path = Path(SIMULATION_FILE)
        if path.exists():
            try:
                import json
                return json.loads(path.read_text())
            except Exception:
                pass
        return {"virtual_balance": 50.0, "open_legs": [], "closed_legs": [], "pnl": 0.0}

    def _save_simulation(self, sim: dict) -> None:
        import json
        from pathlib import Path
        Path(SIMULATION_FILE).write_text(json.dumps(sim, indent=2))
