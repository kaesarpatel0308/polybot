import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from config import (
    KELLY_FRACTION,
    MAX_OPEN_POSITIONS,
    MAX_POSITION_USD,
    MIN_POSITION_USD,
    TRADES_FILE,
)

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Enforces position limits, daily loss caps, and Kelly-scaled sizing.
    All trades are appended to trades.json for audit and P&L calculation.
    """

    def __init__(self, daily_loss_limit_usd: float = 10.0):
        self.daily_loss_limit_usd = daily_loss_limit_usd
        self._trades_path = Path(TRADES_FILE)

    # ------------------------------------------------------------------
    # Position checks
    # ------------------------------------------------------------------

    def can_open_position(self, proposed_size_usd: float) -> bool:
        """
        Returns True if opening this position doesn't breach:
          - max open positions (10)
          - portfolio exposure cap (MAX_POSITION_USD * MAX_OPEN_POSITIONS)
          - daily loss limit
        """
        if proposed_size_usd < MIN_POSITION_USD:
            logger.info("can_open_position: size $%.2f below minimum $%.2f", proposed_size_usd, MIN_POSITION_USD)
            return False
        if proposed_size_usd > MAX_POSITION_USD:
            logger.info("can_open_position: size $%.2f exceeds maximum $%.2f", proposed_size_usd, MAX_POSITION_USD)
            return False

        open_trades = self._get_open_trades()
        if len(open_trades) >= MAX_OPEN_POSITIONS:
            logger.info("can_open_position: already at max %d positions", MAX_OPEN_POSITIONS)
            return False

        current_exposure = sum(t.get("size_usd", 0) for t in open_trades)
        max_exposure = MAX_POSITION_USD * MAX_OPEN_POSITIONS
        if current_exposure + proposed_size_usd > max_exposure:
            logger.info(
                "can_open_position: exposure $%.2f + $%.2f > max $%.2f",
                current_exposure, proposed_size_usd, max_exposure,
            )
            return False

        if self.check_daily_loss_limit():
            logger.warning("can_open_position: daily loss limit hit, halting")
            return False

        return True

    def get_portfolio_exposure(self) -> float:
        """Return total USD currently at risk across open positions."""
        return sum(t.get("size_usd", 0) for t in self._get_open_trades())

    def check_daily_loss_limit(self, loss_limit_usd: float | None = None) -> bool:
        """
        Returns True (halt trading) if today's realised P&L is worse than -loss_limit_usd.
        """
        limit = loss_limit_usd if loss_limit_usd is not None else self.daily_loss_limit_usd
        pnl = self.get_daily_pnl()
        if pnl <= -limit:
            logger.warning("Daily loss limit breached: P&L=%.4f, limit=%.4f", pnl, limit)
            return True
        return False

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def size_position(
        self,
        edge_pct: float,
        confidence: str,    # "low" / "medium" / "high"
        bankroll_usd: float = 50.0,
        max_size: float = MAX_POSITION_USD,
    ) -> float:
        """
        Kelly criterion scaled to KELLY_FRACTION (25% of full Kelly).

        Full Kelly for a binary bet: f* = edge / odds
        Here edge_pct is the fractional edge on a $1.00 payout bet.
        We model it as: probability = 0.5 + edge_pct/2 (rough approximation).

        Confidence multiplier:
          low    → 0.5×
          medium → 0.75×
          high   → 1.0×
        """
        confidence_scale = {"low": 0.5, "medium": 0.75, "high": 1.0}.get(confidence, 0.5)
        if edge_pct <= 0:
            return MIN_POSITION_USD
        # Simple Kelly: f* = p - (1-p)/b where b = net odds (≈1 for 50/50 binary)
        p = min(0.5 + edge_pct / 2, 0.95)
        b = 1.0 / (1 - p) - 1  # net odds implied by estimated probability
        full_kelly_frac = max(0, (p * b - (1 - p)) / b)
        scaled = full_kelly_frac * KELLY_FRACTION * confidence_scale * bankroll_usd
        result = max(MIN_POSITION_USD, min(scaled, max_size))
        logger.debug(
            "size_position: edge=%.3f conf=%s kelly=%.4f → $%.2f",
            edge_pct, confidence, full_kelly_frac, result,
        )
        return round(result, 2)

    # ------------------------------------------------------------------
    # Trade logging and P&L
    # ------------------------------------------------------------------

    def log_trade(self, trade_dict: dict) -> None:
        """Append a trade record to trades.json."""
        trade_dict.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        trades = self._load_trades()
        trades.append(trade_dict)
        self._save_trades(trades)

    def get_daily_pnl(self) -> float:
        """Sum realised P&L from trades.json for today."""
        today = date.today().isoformat()
        trades = self._load_trades()
        pnl = 0.0
        for t in trades:
            ts = t.get("timestamp", "")
            if not ts.startswith(today):
                continue
            pnl += t.get("pnl", 0) or t.get("profit", 0) or 0
        return round(pnl, 6)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_trades(self) -> list[dict]:
        if self._trades_path.exists():
            try:
                return json.loads(self._trades_path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        return []

    def _save_trades(self, trades: list[dict]) -> None:
        self._trades_path.write_text(json.dumps(trades, indent=2))

    def _get_open_trades(self) -> list[dict]:
        """Return trades logged today that don't have a closing action."""
        today = date.today().isoformat()
        trades = self._load_trades()
        open_ids: set[str] = set()
        closed_ids: set[str] = set()
        for t in trades:
            if not t.get("timestamp", "").startswith(today):
                continue
            action = t.get("action", "")
            tid = t.get("market_id", "") + "_" + t.get("outcome", "")
            if action in ("buy", "PAPER_BUY", "LIVE_BUY", "arb"):
                open_ids.add(tid)
            elif action in ("sell", "PAPER_EXIT", "LIVE_EXIT"):
                closed_ids.add(tid)
        active_ids = open_ids - closed_ids
        return [
            t for t in trades
            if t.get("timestamp", "").startswith(today)
            and (t.get("market_id", "") + "_" + t.get("outcome", "")) in active_ids
            and t.get("action") in ("buy", "PAPER_BUY", "LIVE_BUY", "arb")
        ]
