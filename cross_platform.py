import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    MIN_REQUIRED_EDGE_PCT,
    STATE_FILE,
)

if TYPE_CHECKING:
    from claude_brain import ClaudeBrain
    from executor import TradeExecutor
    from fees import FeeCalculator
    from kalshi_executor import KalshiExecutor
    from kalshi_scanner import KalshiScanner
    from risk import RiskManager
    from scanner import MarketScanner

logger = logging.getLogger(__name__)

# Arb is only worth attempting if net gain (after both taker fees) exceeds this
_MIN_NET_ARB_PCT = 0.03
_LEG_TIMEOUT     = 30.0   # seconds to wait for each leg to fill
_MATCH_CACHE_TTL = 3600   # 1 hour — market titles don't change intraday


class CrossPlatformArbitrage:
    """
    Detects and executes risk-free arbitrage between Polymarket and Kalshi
    when the same event is mispriced across platforms.
    """

    ARB_THRESHOLD = 0.97

    def __init__(
        self,
        poly_scanner:    "MarketScanner",
        kalshi_scanner:  "KalshiScanner",
        poly_executor:   "TradeExecutor | None",
        kalshi_executor: "KalshiExecutor | None",
        claude_brain:    "ClaudeBrain",
        risk_manager:    "RiskManager",
        fee_calculator:  "FeeCalculator",
    ):
        self._poly_scan   = poly_scanner
        self._kal_scan    = kalshi_scanner
        self._poly_exec   = poly_executor
        self._kal_exec    = kalshi_executor
        self._brain       = claude_brain
        self._risk        = risk_manager
        self._fees        = fee_calculator
        self._match_cache: dict[str, list[tuple[dict, dict]]] = {}
        self._cache_ts    = 0.0

    # ------------------------------------------------------------------
    # Event matching
    # ------------------------------------------------------------------

    def match_events(
        self,
        poly_markets:   list[dict],
        kalshi_markets: list[dict],
    ) -> list[tuple[dict, dict]]:
        """
        Use Claude to identify Polymarket+Kalshi market pairs covering the same event.
        Results cached for _MATCH_CACHE_TTL seconds.
        """
        import time
        if time.time() - self._cache_ts < _MATCH_CACHE_TTL and self._match_cache:
            return self._match_cache.get("pairs", [])

        if not poly_markets or not kalshi_markets:
            return []

        poly_titles   = [f"{i}: {m.get('title','')}" for i, m in enumerate(poly_markets[:30])]
        kalshi_titles = [f"{i}: {m.get('title','')}" for i, m in enumerate(kalshi_markets[:30])]

        prompt = (
            "Match Polymarket and Kalshi markets that cover the SAME underlying event.\n"
            "Reply ONLY with a JSON array of [poly_index, kalshi_index] pairs.\n\n"
            f"Polymarket markets:\n" + "\n".join(poly_titles) + "\n\n"
            f"Kalshi markets:\n" + "\n".join(kalshi_titles) + "\n\n"
            "Return ONLY: [[poly_idx, kalshi_idx], ...]"
        )

        pairs: list[tuple[dict, dict]] = []
        try:
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            message = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = message.content[0].text.strip()
            # Strip code fences
            if "```" in raw:
                raw = raw.split("```")[1].lstrip("json").strip()
            index_pairs = json.loads(raw)
            for pi, ki in index_pairs:
                if isinstance(pi, int) and isinstance(ki, int):
                    if 0 <= pi < len(poly_markets) and 0 <= ki < len(kalshi_markets):
                        pairs.append((poly_markets[pi], kalshi_markets[ki]))
        except Exception as exc:
            logger.warning("CrossPlatform.match_events error: %s", exc)

        import time
        self._match_cache["pairs"] = pairs
        self._cache_ts = time.time()
        logger.info("CrossPlatform: matched %d event pairs", len(pairs))
        return pairs

    # ------------------------------------------------------------------
    # Opportunity detection
    # ------------------------------------------------------------------

    def find_arb_opportunities(self) -> list[dict]:
        """
        Scan for cross-platform arb: YES_poly + NO_kalshi < 0.97
        or YES_kalshi + NO_poly < 0.97.
        """
        poly_markets   = self._poly_scan.filter_markets(min_volume=500, max_hours_to_resolution=72)
        kalshi_markets = self._kal_scan.filter_markets(min_volume=500, max_hours_to_resolution=72)
        pairs = self.match_events(poly_markets, kalshi_markets)

        opportunities = []
        for poly_m, kal_m in pairs:
            poly_yes = float(poly_m.get("yes_price") or 0)
            poly_no  = round(1 - poly_yes, 4)
            kal_yes  = float(kal_m.get("yes_price") or 0)
            kal_no   = round(1 - kal_yes, 4)

            # Check both arb directions
            # Direction A: buy YES on Poly, buy NO on Kalshi
            combined_a = poly_yes + kal_no
            # Direction B: buy YES on Kalshi, buy NO on Poly
            combined_b = kal_yes + poly_no

            for combined, long_yes_platform, long_no_platform, long_yes_market, long_no_market in [
                (combined_a, "polymarket", "kalshi", poly_m, kal_m),
                (combined_b, "kalshi", "polymarket", kal_m, poly_m),
            ]:
                if combined < self.ARB_THRESHOLD:
                    gross_arb_pct = 1.0 - combined
                    if gross_arb_pct < _MIN_NET_ARB_PCT:
                        continue
                    opportunities.append({
                        "poly_market":          poly_m,
                        "kalshi_market":        kal_m,
                        "long_yes_platform":    long_yes_platform,
                        "long_no_platform":     long_no_platform,
                        "long_yes_market":      long_yes_market,
                        "long_no_market":       long_no_market,
                        "long_yes_price":       float(long_yes_market.get("yes_price") or 0),
                        "long_no_price":        float(long_no_market.get("no_price") or 0),
                        "combined":             round(combined, 4),
                        "arb_pct":              round(gross_arb_pct, 4),
                        "timestamp":            datetime.now(timezone.utc).isoformat(),
                    })

        if opportunities:
            logger.info("CrossPlatform: %d arb opportunities found", len(opportunities))
        return opportunities

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_arb(self, opportunity: dict) -> dict:
        """Sync wrapper — places both legs simultaneously via asyncio."""
        try:
            return asyncio.run(self._execute_both_legs_async(opportunity))
        except Exception as exc:
            logger.error("CrossPlatform.execute_arb error: %s", exc)
            return {"status": "failed", "error": str(exc), "legs": []}

    async def _execute_both_legs_async(self, opportunity: dict) -> dict:
        """Place YES leg and NO leg simultaneously; cancel both if either fails."""
        long_yes_platform = opportunity["long_yes_platform"]
        long_no_platform  = opportunity["long_no_platform"]
        long_yes_market   = opportunity["long_yes_market"]
        long_no_market    = opportunity["long_no_market"]
        yes_price         = opportunity["long_yes_price"]
        no_price          = opportunity["long_no_price"]

        if long_yes_platform == "polymarket" and not self._poly_exec:
            return {"status": "failed", "error": "poly_executor not available", "legs": []}
        if long_no_platform == "kalshi" and not self._kal_exec:
            return {"status": "failed", "error": "kalshi_executor not available", "legs": []}

        size_usd = min(10.0, self._risk.size_position(opportunity["arb_pct"], "high"))

        yes_executor = self._poly_exec if long_yes_platform == "polymarket" else self._kal_exec
        no_executor  = self._kal_exec  if long_no_platform == "kalshi"       else self._poly_exec
        yes_id = long_yes_market.get("id") or long_yes_market.get("conditionId") or ""
        no_id  = long_no_market.get("id")  or long_no_market.get("conditionId")  or ""

        async def place_yes():
            return await asyncio.to_thread(
                yes_executor.buy_shares, yes_id, "YES", size_usd, "market", yes_price
            )

        async def place_no():
            return await asyncio.to_thread(
                no_executor.buy_shares, no_id, "NO", size_usd, "market", no_price
            )

        try:
            results = await asyncio.gather(
                asyncio.wait_for(place_yes(), timeout=_LEG_TIMEOUT),
                asyncio.wait_for(place_no(),  timeout=_LEG_TIMEOUT),
                return_exceptions=True,
            )
        except Exception as exc:
            return {"status": "failed", "error": str(exc), "legs": []}

        yes_result, no_result = results
        yes_ok = not isinstance(yes_result, Exception)
        no_ok  = not isinstance(no_result,  Exception)

        if yes_ok and no_ok:
            logger.info("CrossPlatform: arb executed. arb_pct=%.2f%%", opportunity["arb_pct"] * 100)
            return {"status": "ok", "arb_pct": opportunity["arb_pct"],
                    "legs": [yes_result, no_result]}

        # One leg failed — try to cancel the successful one
        if yes_ok and not no_ok:
            logger.warning("CrossPlatform: NO leg failed — attempting cancel YES")
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(yes_executor.cancel_all_open_orders),
                    timeout=5.0,
                )
            except Exception as cancel_exc:
                logger.error("CrossPlatform: YES cancel failed: %s — LEGGED OUT", cancel_exc)
                return {"status": "legged", "legs": [yes_result], "error": str(no_result)}
        elif no_ok and not yes_ok:
            logger.warning("CrossPlatform: YES leg failed — attempting cancel NO")
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(no_executor.cancel_all_open_orders),
                    timeout=5.0,
                )
            except Exception as cancel_exc:
                logger.error("CrossPlatform: NO cancel failed: %s — LEGGED OUT", cancel_exc)
                return {"status": "legged", "legs": [no_result], "error": str(yes_result)}

        return {"status": "failed", "legs": [], "errors": [str(yes_result), str(no_result)]}

    # ------------------------------------------------------------------
    # Monitoring
    # ------------------------------------------------------------------

    def monitor_open_arbs(self) -> list[dict]:
        """Read state.json for cross_arb_positions and flag legged-out positions."""
        try:
            path = Path(STATE_FILE)
            if not path.exists():
                return []
            state = json.loads(path.read_text())
            arb_positions = state.get("cross_arb_positions", [])
            legged = [p for p in arb_positions if p.get("status") == "legged"]
            if legged:
                logger.warning("CrossPlatform: %d legged-out arb positions need manual review", len(legged))
            return legged
        except Exception as exc:
            logger.error("CrossPlatform.monitor_open_arbs error: %s", exc)
            return []
