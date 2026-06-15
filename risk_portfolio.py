import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from config import (
    BLACKOUT_EVENTS_FILE,
    CATEGORY_EXPOSURE_LIMIT_PCT,
    MAX_POSITION_USD,
    MIN_POSITION_USD,
    PLATFORM_EXPOSURE_LIMIT_PCT,
    TRADES_FILE,
    WEEKLY_DRAWDOWN_LIMIT_PCT,
)

if TYPE_CHECKING:
    from executor import TradeExecutor
    from risk import RiskManager

logger = logging.getLogger(__name__)

_POLITICAL_KW = ["election", "president", "senate", "congress", "vote", "ballot", "primary", "white house"]
_ECON_KW      = ["fed", "fomc", "interest rate", "inflation", "cpi", "jobs report", "gdp", "unemployment", "pce"]
_CRYPTO_KW    = ["bitcoin", "btc", "ethereum", "eth", "crypto", "blockchain"]
_WEATHER_KW   = ["temperature", "rain", "storm", "hurricane", "forecast", "weather"]
_SPORTS_KW    = ["nfl", "nba", "mlb", "nhl", "soccer", "championship", "playoffs", "super bowl"]


def _infer_category(title: str) -> str:
    t = title.lower()
    if any(k in t for k in _POLITICAL_KW):  return "politics"
    if any(k in t for k in _ECON_KW):       return "economics"
    if any(k in t for k in _CRYPTO_KW):     return "crypto"
    if any(k in t for k in _WEATHER_KW):    return "weather"
    if any(k in t for k in _SPORTS_KW):     return "sports"
    return "general"


class PortfolioRiskManager:
    """
    Portfolio-level risk management that wraps RiskManager via composition.
    Adds: category limits, platform limits, correlation checks,
    pre-event blackouts, and weekly drawdown halt.

    risk.py is never modified. Pass this wherever RiskManager is expected —
    it delegates all base methods.
    """

    def __init__(self, base_risk_manager: "RiskManager"):
        self._base = base_risk_manager
        self._trades_path = Path(TRADES_FILE)
        self._blackout_events = self._load_blackout_events()

    # ------------------------------------------------------------------
    # Primary gate — called before every new trade
    # ------------------------------------------------------------------

    def can_open_position(
        self,
        proposed_size_usd: float,
        proposed_trade: dict | None = None,
    ) -> bool:
        """
        Run all risk checks in order. Returns False + logs on any failure.
        proposed_trade should include 'title', 'platform', 'category'.
        """
        # 1. Delegate base checks (min/max size, open positions, daily loss)
        if not self._base.can_open_position(proposed_size_usd):
            return False

        if proposed_trade is None:
            return True

        # 2. Weekly drawdown
        if not self.weekly_drawdown_check():
            logger.warning("PortfolioRisk: weekly drawdown limit hit — blocking trade")
            return False

        # 3. Category exposure
        if not self.enforce_category_limits(proposed_trade):
            return False

        # 4. Platform exposure
        if not self.enforce_platform_limits(proposed_trade):
            return False

        # 5. Correlated exposure
        if not self.check_correlated_exposure(proposed_trade):
            return False

        # 6. Pre-event blackout
        if not self.pre_event_blackout(proposed_trade):
            return False

        return True

    # ------------------------------------------------------------------
    # Delegated base methods (drop-in for RiskManager)
    # ------------------------------------------------------------------

    def size_position(
        self,
        edge_pct: float,
        confidence: str,
        bankroll_usd: float = 50.0,
        max_size: float | None = None,
    ) -> float:
        return self._base.size_position(
            edge_pct, confidence, bankroll_usd,
            max_size if max_size is not None else MAX_POSITION_USD,
        )

    def log_trade(self, trade_dict: dict) -> None:
        self._base.log_trade(trade_dict)

    def get_daily_pnl(self) -> float:
        return self._base.get_daily_pnl()

    def get_portfolio_exposure(self) -> float:
        return self._base.get_portfolio_exposure()

    def check_daily_loss_limit(self, loss_limit_usd: float | None = None) -> bool:
        return self._base.check_daily_loss_limit(loss_limit_usd)

    # ------------------------------------------------------------------
    # Portfolio risk checks
    # ------------------------------------------------------------------

    def calculate_correlation_matrix(self) -> dict[str, dict[str, float]]:
        """Simplified correlation: same-category positions get 0.7 correlation."""
        open_trades = self._get_open_trades()
        categories = [_infer_category(t.get("market_title") or t.get("title") or "") for t in open_trades]
        matrix: dict[str, dict[str, float]] = {}
        for i, t1 in enumerate(open_trades):
            mid1 = t1.get("market_id", f"trade_{i}")
            matrix[mid1] = {}
            for j, t2 in enumerate(open_trades):
                mid2 = t2.get("market_id", f"trade_{j}")
                matrix[mid1][mid2] = 0.7 if i != j and categories[i] == categories[j] else (1.0 if i == j else 0.1)
        return matrix

    def check_correlated_exposure(self, proposed_trade: dict) -> bool:
        """True = safe. Block if >30% of portfolio is in the same category."""
        title = proposed_trade.get("title") or proposed_trade.get("market_title") or ""
        proposed_category = _infer_category(title)

        open_trades = self._get_open_trades()
        if not open_trades:
            return True

        total_exposure = sum(t.get("size_usd", 0) for t in open_trades)
        if total_exposure == 0:
            return True

        category_exposure = sum(
            t.get("size_usd", 0) for t in open_trades
            if _infer_category(t.get("market_title") or t.get("title") or "") == proposed_category
        )

        ratio = category_exposure / total_exposure
        if ratio >= CATEGORY_EXPOSURE_LIMIT_PCT:
            logger.info(
                "PortfolioRisk: correlated exposure %.1f%% in '%s' >= limit %.0f%% — blocking",
                ratio * 100, proposed_category, CATEGORY_EXPOSURE_LIMIT_PCT * 100,
            )
            return False
        return True

    def enforce_category_limits(self, proposed_trade: dict) -> bool:
        """True = safe. Max 30% of total portfolio in any single category."""
        title = proposed_trade.get("title") or proposed_trade.get("market_title") or ""
        proposed_category = _infer_category(title)
        proposed_size = float(proposed_trade.get("size_usd") or MIN_POSITION_USD)

        open_trades = self._get_open_trades()
        total_after = sum(t.get("size_usd", 0) for t in open_trades) + proposed_size
        if total_after == 0:
            return True

        category_after = sum(
            t.get("size_usd", 0) for t in open_trades
            if _infer_category(t.get("market_title") or t.get("title") or "") == proposed_category
        ) + proposed_size

        ratio = category_after / total_after
        if ratio > CATEGORY_EXPOSURE_LIMIT_PCT:
            logger.info(
                "PortfolioRisk: category '%s' would be %.1f%% > limit %.0f%%",
                proposed_category, ratio * 100, CATEGORY_EXPOSURE_LIMIT_PCT * 100,
            )
            return False
        return True

    def enforce_platform_limits(self, proposed_trade: dict) -> bool:
        """True = safe. Max 50% of portfolio on any single platform."""
        platform = (proposed_trade.get("platform") or "polymarket").lower()
        proposed_size = float(proposed_trade.get("size_usd") or MIN_POSITION_USD)

        open_trades = self._get_open_trades()
        total_after = sum(t.get("size_usd", 0) for t in open_trades) + proposed_size
        if total_after == 0:
            return True

        platform_after = sum(
            t.get("size_usd", 0) for t in open_trades
            if (t.get("platform") or "polymarket").lower() == platform
        ) + proposed_size

        ratio = platform_after / total_after
        if ratio > PLATFORM_EXPOSURE_LIMIT_PCT:
            logger.info(
                "PortfolioRisk: platform '%s' would be %.1f%% > limit %.0f%%",
                platform, ratio * 100, PLATFORM_EXPOSURE_LIMIT_PCT * 100,
            )
            return False
        return True

    def pre_event_blackout(self, proposed_trade: dict) -> bool:
        """True = safe (no blackout). Blocks trades near scheduled elections/FOMC."""
        title = (proposed_trade.get("title") or proposed_trade.get("market_title") or "").lower()
        is_political = any(kw in title for kw in _POLITICAL_KW)
        is_econ      = any(kw in title for kw in _ECON_KW)

        now = datetime.now(timezone.utc)

        for event in self._blackout_events:
            event_date_str = event.get("date", "")
            event_type     = event.get("type", "")
            blackout_hours = float(event.get("blackout_hours_before", 48))

            try:
                event_dt = datetime.fromisoformat(event_date_str + "T00:00:00+00:00")
            except Exception:
                continue

            hours_until = (event_dt - now).total_seconds() / 3600
            in_blackout  = 0 <= hours_until <= blackout_hours

            if not in_blackout:
                continue

            if event_type == "election" and is_political:
                logger.warning(
                    "PortfolioRisk: election blackout active (%.0fh until %s) — blocking political trade",
                    hours_until, event_date_str,
                )
                return False
            if event_type == "fomc" and is_econ:
                logger.warning(
                    "PortfolioRisk: FOMC blackout active (%.0fh until %s) — blocking econ trade",
                    hours_until, event_date_str,
                )
                return False

        return True

    def weekly_drawdown_check(self) -> bool:
        """True = safe. Halt if rolling 7-day P&L < -15% of starting balance."""
        trades = self._load_trades()
        now = datetime.now(timezone.utc)
        week_ago = now.replace(tzinfo=timezone.utc).timestamp() - 7 * 86400

        weekly_pnl = 0.0
        weekly_exposure = 0.0
        for t in trades:
            try:
                ts = datetime.fromisoformat(t.get("timestamp", "")).timestamp()
            except Exception:
                continue
            if ts < week_ago:
                continue
            weekly_pnl      += t.get("pnl", 0) or t.get("profit", 0) or 0
            weekly_exposure += t.get("size_usd", 0) or 0

        if weekly_exposure == 0:
            return True

        drawdown_ratio = weekly_pnl / weekly_exposure
        if drawdown_ratio < -WEEKLY_DRAWDOWN_LIMIT_PCT:
            logger.warning(
                "PortfolioRisk: 7-day drawdown %.1f%% < limit -%.0f%% — HALT",
                drawdown_ratio * 100, WEEKLY_DRAWDOWN_LIMIT_PCT * 100,
            )
            return False
        return True

    def close_political_positions(self, executor: "TradeExecutor | None") -> list[dict]:
        """Close all open political positions (called during pre-election blackout)."""
        open_trades = self._get_open_trades()
        closed = []
        for t in open_trades:
            title = t.get("market_title") or t.get("title") or ""
            if not any(kw in title.lower() for kw in _POLITICAL_KW):
                continue
            if executor is None:
                logger.info("PortfolioRisk: would close political trade (no executor): %s", title[:50])
                closed.append(t)
            else:
                try:
                    executor.sell_shares(
                        market_id=t.get("market_id", ""),
                        outcome=t.get("outcome", "YES"),
                        size_usd=t.get("size_usd", 0),
                    )
                    closed.append(t)
                    logger.info("PortfolioRisk: closed political trade: %s", title[:50])
                except Exception as exc:
                    logger.error("PortfolioRisk: failed to close %s: %s", title[:50], exc)
        return closed

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_open_trades(self) -> list[dict]:
        return self._base._get_open_trades()

    def _load_trades(self) -> list[dict]:
        return self._base._load_trades()

    def _load_blackout_events(self) -> list[dict]:
        path = Path(BLACKOUT_EVENTS_FILE)
        if path.exists():
            try:
                return json.loads(path.read_text())
            except Exception:
                pass
        # Sensible defaults — update blackout_events.json as needed
        return [
            {"date": "2026-11-03", "type": "election",  "blackout_hours_before": 48},
            {"date": "2026-06-17", "type": "fomc",       "blackout_hours_before": 24},
            {"date": "2026-07-29", "type": "fomc",       "blackout_hours_before": 24},
            {"date": "2026-09-16", "type": "fomc",       "blackout_hours_before": 24},
            {"date": "2026-11-04", "type": "fomc",       "blackout_hours_before": 24},
            {"date": "2026-12-16", "type": "fomc",       "blackout_hours_before": 24},
        ]
