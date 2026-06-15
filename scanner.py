import logging
from datetime import datetime, timezone
from typing import Any

import requests

from config import CLOB_BASE_URL, GAMMA_BASE_URL, WEATHER_CITIES

logger = logging.getLogger(__name__)


class MarketScanner:
    """Queries Polymarket CLOB and Gamma APIs to find tradeable opportunities."""

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "polybot/1.0"})

    # ------------------------------------------------------------------
    # Raw API helpers
    # ------------------------------------------------------------------

    def _get(self, base: str, path: str, params: dict | None = None) -> Any:
        url = f"{base}{path}"
        try:
            resp = self.session.get(url, params=params, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            logger.error("GET %s failed: %s", url, exc)
            return None

    # ------------------------------------------------------------------
    # Market discovery
    # ------------------------------------------------------------------

    def get_active_markets(self) -> list[dict]:
        """Fetch active markets from the Gamma API."""
        import json as _json
        data = self._get(GAMMA_BASE_URL, "/markets", {"active": "true", "closed": "false", "limit": 200})
        if data is None:
            return []
        markets = data if isinstance(data, list) else data.get("markets", data.get("data", []))
        # Gamma encodes `outcomes` and `outcomePrices` as JSON strings — parse them in place
        for m in markets:
            for key in ("outcomes", "outcomePrices"):
                val = m.get(key)
                if isinstance(val, str):
                    try:
                        m[key] = _json.loads(val)
                    except _json.JSONDecodeError:
                        pass
        return markets

    def filter_markets(
        self,
        min_volume: float = 1000.0,
        max_hours_to_resolution: float = 72.0,
    ) -> list[dict]:
        """Return markets with sufficient volume and close enough to resolve."""
        markets = self.get_active_markets()
        now = datetime.now(timezone.utc)
        filtered = []
        for m in markets:
            try:
                volume = float(m.get("volume", 0) or m.get("volumeNum", 0) or 0)
                if volume < min_volume:
                    continue
                end_date_str = m.get("endDate") or m.get("end_date_iso")
                if not end_date_str:
                    continue
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                hours_left = (end_dt - now).total_seconds() / 3600
                if hours_left <= 0 or hours_left > max_hours_to_resolution:
                    continue
                m["hours_to_resolution"] = round(hours_left, 2)
                filtered.append(m)
            except (ValueError, TypeError, KeyError):
                continue
        logger.info("filter_markets: %d/%d passed", len(filtered), len(markets))
        return filtered

    # ------------------------------------------------------------------
    # Orderbook
    # ------------------------------------------------------------------

    def get_orderbook(self, token_id: str) -> dict | None:
        """
        Fetch L2 orderbook from the CLOB API.
        token_id is the outcome token ID (YES or NO token address).
        """
        data = self._get(CLOB_BASE_URL, f"/book", {"token_id": token_id})
        return data

    def calculate_spread(self, orderbook: dict) -> float | None:
        """
        Best-ask minus best-bid, expressed as a fraction.
        Returns None if the book is thin.
        """
        try:
            asks = orderbook.get("asks", [])
            bids = orderbook.get("bids", [])
            if not asks or not bids:
                return None
            best_ask = float(min(asks, key=lambda x: float(x["price"]))["price"])
            best_bid = float(max(bids, key=lambda x: float(x["price"]))["price"])
            return round(best_ask - best_bid, 6)
        except (KeyError, ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # Opportunity finders
    # ------------------------------------------------------------------

    def find_arb_opportunities(self, markets: list[dict] | None = None) -> list[dict]:
        """
        Look for markets where YES price + NO price < $0.97.
        A dollar of contracts should always sum to $1.00, so < $0.97
        represents a risk-free arbitrage after fees.
        """
        if markets is None:
            markets = self.filter_markets()

        arbs = []
        for m in markets:
            try:
                tokens = m.get("tokens") or m.get("outcomes") or []
                if len(tokens) < 2:
                    continue
                # Gamma API may embed best prices directly
                yes_price = self._extract_best_ask(m, tokens, "YES")
                no_price = self._extract_best_ask(m, tokens, "NO")
                if yes_price is None or no_price is None:
                    continue
                combined = yes_price + no_price
                if combined < 0.97:
                    arbs.append({
                        "market_id": m.get("id") or m.get("conditionId"),
                        "title": m.get("question") or m.get("title"),
                        "yes_price": yes_price,
                        "no_price": no_price,
                        "combined": combined,
                        "arb_pct": round((1 - combined) * 100, 3),
                        "hours_to_resolution": m.get("hours_to_resolution"),
                        "volume": m.get("volume") or m.get("volumeNum"),
                    })
            except (KeyError, TypeError):
                continue
        logger.info("find_arb_opportunities: %d found", len(arbs))
        return arbs

    def find_mispriced_markets(self, markets: list[dict] | None = None) -> list[dict]:
        """
        Flag markets where the bid-ask spread on YES exceeds 4%.
        Wide spreads suggest thin books or temporary mispricing.
        """
        if markets is None:
            markets = self.filter_markets()

        mispriced = []
        for m in markets:
            tokens = m.get("tokens") or m.get("outcomes") or []
            yes_token_id = self._get_token_id(tokens, "YES")
            if not yes_token_id:
                continue
            ob = self.get_orderbook(yes_token_id)
            if ob is None:
                continue
            spread = self.calculate_spread(ob)
            if spread is not None and spread > 0.04:
                mispriced.append({
                    "market_id": m.get("id") or m.get("conditionId"),
                    "title": m.get("question") or m.get("title"),
                    "spread": spread,
                    "hours_to_resolution": m.get("hours_to_resolution"),
                    "orderbook": ob,
                })
        return mispriced

    def find_weather_markets(self, date_str: str) -> list[dict]:
        """
        Search active markets for daily temperature bucket markets.
        date_str: e.g. "2026-05-05"
        Returns list of dicts with market_id, city, bucket_range, yes_price, hours_to_resolution.
        """
        markets = self.get_active_markets()
        results = []
        date_keywords = [date_str, date_str.replace("-", "/")]
        temp_keywords = ["temperature", "degrees", "high", "°f", "fahrenheit"]

        for m in markets:
            title = (m.get("question") or m.get("title") or "").lower()

            # Must mention temperature
            if not any(kw in title for kw in temp_keywords):
                continue
            # Must mention the date
            if not any(kw in title for kw in date_keywords):
                continue

            city_match = None
            for city in WEATHER_CITIES:
                city_labels = {
                    "nyc": ["nyc", "new york", "central park"],
                    "chicago": ["chicago"],
                    "miami": ["miami"],
                    "dallas": ["dallas"],
                    "seattle": ["seattle"],
                    "atlanta": ["atlanta"],
                }
                if any(label in title for label in city_labels.get(city, [city])):
                    city_match = city
                    break

            if not city_match:
                continue

            # Extract bucket range from title (e.g. "72-75°F")
            bucket_range = self._extract_bucket_range(title)
            tokens = m.get("tokens") or m.get("outcomes") or []
            yes_price = self._extract_best_ask(m, tokens, "YES")

            try:
                end_date_str = m.get("endDate") or m.get("end_date_iso") or ""
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                hours_left = (end_dt - datetime.now(timezone.utc)).total_seconds() / 3600
            except (ValueError, TypeError):
                hours_left = None

            results.append({
                "market_id": m.get("id") or m.get("conditionId"),
                "city": city_match,
                "bucket_range": bucket_range,
                "yes_price": yes_price,
                "hours_to_resolution": round(hours_left, 2) if hours_left else None,
                "title": m.get("question") or m.get("title"),
                "tokens": tokens,
            })

        logger.info("find_weather_markets(%s): %d found", date_str, len(results))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_best_ask(self, market: dict, tokens: list, outcome: str) -> float | None:
        """Try multiple field paths to find the best ask for an outcome."""
        # Path 1: prices embedded in token dicts (CLOB format)
        for t in tokens:
            if not isinstance(t, dict):
                continue
            if (t.get("outcome") or t.get("name") or "").upper() == outcome.upper():
                price = t.get("price") or t.get("bestAsk") or t.get("best_ask")
                if price is not None:
                    return float(price)
        # Path 2: Gamma API embeds outcomePrices + outcomes as parallel lists
        prices = market.get("outcomePrices")
        outcomes = market.get("outcomes")
        if prices and outcomes and isinstance(prices, list) and isinstance(outcomes, list):
            try:
                for i, name in enumerate(outcomes):
                    if str(name).upper() == outcome.upper() and i < len(prices):
                        return float(prices[i])
            except (ValueError, TypeError):
                pass
        return None

    def _get_token_id(self, tokens: list, outcome: str) -> str | None:
        for t in tokens:
            if (t.get("outcome") or t.get("name") or "").upper() == outcome.upper():
                return t.get("token_id") or t.get("id") or t.get("tokenId")
        return None

    @staticmethod
    def _extract_bucket_range(title: str) -> str:
        """Parse a temperature bucket like '72-75' or '72-75°F' from a title."""
        import re
        match = re.search(r"(\d{2,3})\s*[-–]\s*(\d{2,3})\s*°?f?", title, re.IGNORECASE)
        if match:
            return f"{match.group(1)}-{match.group(2)}°F"
        # Single temp threshold ("above 85°F")
        match2 = re.search(r"(above|below|over|under)\s*(\d{2,3})\s*°?f?", title, re.IGNORECASE)
        if match2:
            return f"{match2.group(1)} {match2.group(2)}°F"
        return "unknown"

    # ------------------------------------------------------------------
    # New methods (additive — existing methods unchanged)
    # ------------------------------------------------------------------

    def find_btc_markets(self) -> list[dict]:
        """
        Search Gamma API for active BTC/Bitcoin price markets.
        Adds strike_price (parsed from title) and normalises yes_price.
        """
        import re
        data = self._get(GAMMA_BASE_URL, "/markets", {"tag": "crypto", "active": "true", "limit": 100})
        if data is None:
            return []
        all_markets = data if isinstance(data, list) else data.get("markets", [])

        now = datetime.now(timezone.utc)
        results = []
        for m in all_markets:
            title = (m.get("question") or m.get("title") or "").lower()
            if "bitcoin" not in title and "btc" not in title:
                continue

            end_date_str = m.get("endDate") or m.get("end_date_iso") or ""
            hours_left = 0.0
            try:
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                hours_left = max(0.0, (end_dt - now).total_seconds() / 3600)
            except (ValueError, TypeError):
                pass

            tokens = m.get("tokens") or m.get("outcomes") or []
            yes_price = self._extract_best_ask(m, tokens, "YES") or 0.5

            # Parse strike price from title: "$90,000" or "90k" patterns
            strike = None
            for pat in (r"\$([0-9,]+(?:\.[0-9]+)?)[Kk]?\b", r"([0-9,]+)[Kk]\b"):
                hit = re.search(pat, m.get("question") or m.get("title") or "")
                if hit:
                    val = float(hit.group(1).replace(",", ""))
                    if "k" in (m.get("question") or m.get("title") or "")[hit.start():hit.end()].lower():
                        val *= 1000
                    if val > 1000:
                        strike = val
                        break

            results.append({
                "id":                  m.get("id") or m.get("conditionId", ""),
                "conditionId":         m.get("conditionId") or m.get("id", ""),
                "title":               m.get("question") or m.get("title") or "",
                "yes_price":           yes_price,
                "no_price":            round(1 - yes_price, 4),
                "volume":              float(m.get("volume") or m.get("volumeNum") or 0),
                "hours_to_resolution": round(hours_left, 2),
                "strike_price":        strike,
                "platform":            "polymarket",
            })

        logger.info("find_btc_markets: %d BTC markets", len(results))
        return results

    def find_long_duration_markets(self, min_hours: float = 72.0) -> list[dict]:
        """Return markets resolving in more than min_hours (no upper cap)."""
        markets = self.get_active_markets()
        now = datetime.now(timezone.utc)
        results = []
        for m in markets:
            try:
                end_date_str = m.get("endDate") or m.get("end_date_iso")
                if not end_date_str:
                    continue
                end_dt = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
                hours_left = (end_dt - now).total_seconds() / 3600
                if hours_left < min_hours:
                    continue
                m["hours_to_resolution"] = round(hours_left, 2)
                results.append(m)
            except (ValueError, TypeError, KeyError):
                continue
        logger.info("find_long_duration_markets(min_hours=%.0f): %d found", min_hours, len(results))
        return results

    def filter_by_category(self, markets: list[dict], category: str) -> list[dict]:
        """
        Filter markets by keyword-inferred category.
        category: "crypto" | "politics" | "weather" | "sports" | "economics" | "general"
        """
        _KW: dict[str, list[str]] = {
            "crypto":    ["bitcoin", "btc", "ethereum", "eth", "crypto", "blockchain"],
            "politics":  ["election", "president", "congress", "senate", "vote", "ballot"],
            "weather":   ["temperature", "degrees", "rain", "storm", "hurricane", "forecast"],
            "sports":    ["nfl", "nba", "mlb", "nhl", "soccer", "championship", "playoffs"],
            "economics": ["fed", "fomc", "inflation", "cpi", "gdp", "jobs", "interest rate"],
        }
        if category == "general":
            all_kws = [kw for kws in _KW.values() for kw in kws]
            return [
                m for m in markets
                if not any(kw in (m.get("question") or m.get("title") or "").lower() for kw in all_kws)
            ]
        kws = _KW.get(category, [])
        return [
            m for m in markets
            if any(kw in (m.get("question") or m.get("title") or "").lower() for kw in kws)
        ]
