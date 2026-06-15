import logging

import requests

from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger(__name__)

_LEVEL_EMOJI = {
    "info":     "ℹ️",
    "warning":  "⚠️",
    "error":    "🔴",
    "trade":    "💰",
    "critical": "🚨",
    "arb":      "⚡",
    "news":     "📰",
}


class AlertManager:
    """Push notifications via Telegram. All methods silently swallow errors."""

    MIN_TRADE_ALERT_USD = 25.0
    MIN_DAILY_LOSS_USD  = 50.0

    def __init__(self, bot_token: str | None = None, chat_id: str | None = None):
        self._token   = bot_token or TELEGRAM_BOT_TOKEN
        self._chat_id = chat_id   or TELEGRAM_CHAT_ID
        self._enabled = bool(self._token and self._chat_id)
        if not self._enabled:
            logger.info("AlertManager: Telegram credentials not set — alerts suppressed")

    # ------------------------------------------------------------------
    # Core send
    # ------------------------------------------------------------------

    def send(self, message: str, level: str = "info") -> bool:
        """Send a Telegram message. Returns True on success, False on any failure."""
        if not self._enabled:
            logger.debug("[ALERT/%s] %s", level.upper(), message[:120])
            return False
        try:
            emoji = _LEVEL_EMOJI.get(level, "ℹ️")
            text = f"{emoji} *Polybot* [{level.upper()}]\n{message}"
            resp = requests.post(
                f"https://api.telegram.org/bot{self._token}/sendMessage",
                json={"chat_id": self._chat_id, "text": text, "parse_mode": "Markdown"},
                timeout=10,
            )
            if resp.status_code != 200:
                logger.debug("Telegram returned %d: %s", resp.status_code, resp.text[:200])
                return False
            return True
        except Exception as exc:
            logger.debug("AlertManager.send failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Typed alert helpers
    # ------------------------------------------------------------------

    def trade_alert(self, trade: dict) -> None:
        size = abs(trade.get("size_usd", 0) or 0)
        if size < self.MIN_TRADE_ALERT_USD:
            return
        market = (trade.get("market_title") or trade.get("market_id") or "unknown")[:60]
        action = trade.get("action", "?")
        platform = trade.get("platform", "polymarket")
        self.send(
            f"Trade executed: {action} ${size:.2f} on {platform}\n{market}",
            level="trade",
        )

    def daily_loss_alert(self, loss_usd: float) -> None:
        if loss_usd < self.MIN_DAILY_LOSS_USD:
            return
        self.send(f"Daily loss exceeded ${self.MIN_DAILY_LOSS_USD:.0f}: -${loss_usd:.2f} today", level="warning")

    def budget_alert(self, spent_usd: float, budget_usd: float) -> None:
        self.send(
            f"Monthly API budget exceeded!\nSpent: ${spent_usd:.2f} / ${budget_usd:.2f}",
            level="critical",
        )

    def error_alert(self, error: str, context: str = "") -> None:
        ctx = f" [{context}]" if context else ""
        self.send(f"Error{ctx}: {error[:300]}", level="error")

    def arb_alert(self, opportunity: dict) -> None:
        poly = opportunity.get("poly_market", {}).get("title", "?")[:40]
        kalshi = opportunity.get("kalshi_market", {}).get("title", "?")[:40]
        arb_pct = opportunity.get("arb_pct", 0)
        self.send(
            f"Cross-platform arb {arb_pct:.2%}!\nPoly: {poly}\nKalshi: {kalshi}",
            level="arb",
        )

    def news_alert(self, headline: str, affected_positions: list[str]) -> None:
        positions_str = ", ".join(affected_positions[:3])
        self.send(
            f"Breaking news may affect open positions\n{headline[:200]}\nPositions: {positions_str}",
            level="news",
        )

    def crash_alert(self, error: str) -> None:
        self.send(f"Bot crashed!\n{error[:300]}\nManual restart required.", level="critical")

    def system_halted_alert(self, reason: str) -> None:
        self.send(f"Trading halted: {reason}", level="critical")
