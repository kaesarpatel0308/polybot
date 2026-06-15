import logging
from datetime import datetime, timezone
from typing import Any

import requests

from config import KALSHI_API_KEY, KALSHI_API_SECRET

logger = logging.getLogger(__name__)

KALSHI_REST_BASE = "https://trading-api.kalshi.com/trade-api/v2"

_CATEGORY_MAP = {
    "ECONOMICS": "economics",
    "FINANCIALS": "economics",
    "CRYPTO": "crypto",
    "POLITICS": "politics",
    "SPORTS": "sports",
    "WEATHER": "weather",
    "SCIENCE": "general",
    "CULTURE": "general",
    "ENTERTAINMENT": "general",
}


class KalshiScanner:
    """
    Scans Kalshi markets via REST API v2.
    Returns markets normalized to the same dict shape as MarketScanner
    so CrossPlatformArbitrage can use both interchangeably.
    """

    def __init__(self):
        self._session = requests.Session()
        self._token: str | None = None

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self) -> bool:
        """POST /login with API credentials to obtain JWT token."""
        if not KALSHI_API_KEY or not KALSHI_API_SECRET:
            logger.warning("KalshiScanner: KALSHI_API_KEY or KALSHI_API_SECRET not set")
            return False
        try:
            resp = self._session.post(
                f"{KALSHI_REST_BASE}/login",
                json={"email": KALSHI_API_KEY, "password": KALSHI_API_SECRET},
                timeout=10,
            )
            if resp.status_code == 200:
                self._token = resp.json().get("token")
                if self._token:
                    self._session.headers["Authorization"] = f"Bearer {self._token}"
                    logger.info("KalshiScanner: authenticated")
                    return True
            logger.warning("KalshiScanner: auth failed %d: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.error("KalshiScanner.authenticate error: %s", exc)
        return False

    # ------------------------------------------------------------------
    # Market discovery
    # ------------------------------------------------------------------

    def get_active_markets(self) -> list[dict]:
        """Fetch all open markets from Kalshi and normalize."""
        markets = []
        cursor = None

        for _ in range(20):  # max 20 pages
            params: dict[str, Any] = {"status": "open", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            try:
                resp = self._session.get(f"{KALSHI_REST_BASE}/markets", params=params, timeout=15)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                logger.error("KalshiScanner.get_active_markets error: %s", exc)
                break

            raw_markets = data.get("markets", [])
            for m in raw_markets:
                normalized = self._normalize_market(m)
                if normalized:
                    markets.append(normalized)

            cursor = data.get("cursor")
            if not cursor or not raw_markets:
                break

        logger.info("KalshiScanner: fetched %d active markets", len(markets))
        return markets

    def filter_markets(
        self,
        min_volume: float = 1000.0,
        max_hours_to_resolution: float = 72.0,
    ) -> list[dict]:
        markets = self.get_active_markets()
        return [
            m for m in markets
            if (m.get("volume") or 0) >= min_volume
            and 0 < (m.get("hours_to_resolution") or 0) <= max_hours_to_resolution
        ]

    def find_btc_markets(self) -> list[dict]:
        """Search for BTC price markets on Kalshi."""
        try:
            resp = self._session.get(
                f"{KALSHI_REST_BASE}/markets",
                params={"status": "open", "ticker_contains": "BTC", "limit": 50},
                timeout=10,
            )
            resp.raise_for_status()
            raw = resp.json().get("markets", [])
            markets = [self._normalize_market(m) for m in raw if m]
            return [m for m in markets if m and self._is_btc_market(m)]
        except Exception as exc:
            logger.error("KalshiScanner.find_btc_markets error: %s", exc)
            return []

    def find_arb_opportunities(self, markets: list[dict] | None = None) -> list[dict]:
        """Return markets where YES + NO prices sum below 0.98 (pure arb on Kalshi)."""
        if markets is None:
            markets = self.filter_markets()
        arbs = []
        for m in markets:
            yes = m.get("yes_price") or 0
            no  = m.get("no_price")  or 0
            combined = yes + no
            if combined < 0.98:
                arbs.append({**m, "combined": combined, "arb_pct": round((1 - combined) * 100, 3)})
        return arbs

    def get_orderbook(self, market_ticker: str) -> dict | None:
        """Fetch orderbook for a market ticker."""
        try:
            resp = self._session.get(
                f"{KALSHI_REST_BASE}/markets/{market_ticker}/orderbook",
                timeout=10,
            )
            resp.raise_for_status()
            return resp.json().get("orderbook")
        except Exception as exc:
            logger.error("KalshiScanner.get_orderbook error: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def _normalize_market(self, raw: dict) -> dict | None:
        """Convert Kalshi market dict to canonical bot format."""
        try:
            ticker = raw.get("ticker", "")
            title  = raw.get("title") or raw.get("subtitle") or ticker

            yes_price = float(raw.get("yes_bid") or raw.get("last_price") or 0.5)
            no_price  = round(1.0 - yes_price, 4)
            volume    = float(raw.get("volume") or raw.get("open_interest") or 0)

            close_time = raw.get("close_time") or raw.get("expiration_time") or ""
            hours_to_resolution = self._hours_until(close_time)

            category_raw = raw.get("category") or ""
            category = _CATEGORY_MAP.get(category_raw.upper(), "general")

            return {
                "id": ticker,
                "conditionId": ticker,
                "title": title,
                "yes_price": yes_price,
                "no_price": no_price,
                "volume": volume,
                "hours_to_resolution": hours_to_resolution,
                "category": category,
                "platform": "kalshi",
                "raw": raw,
            }
        except Exception as exc:
            logger.debug("KalshiScanner._normalize_market error: %s", exc)
            return None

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

    @staticmethod
    def _is_btc_market(market: dict) -> bool:
        t = (market.get("title") or "").lower()
        i = (market.get("id") or "").upper()
        return "btc" in t or "bitcoin" in t or "BTC" in i
