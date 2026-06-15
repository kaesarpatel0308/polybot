import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import requests

from config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    CRYPTOPANIC_KEY,
    NEWSAPI_KEY,
)

if TYPE_CHECKING:
    from api_cost_tracker import APICostTracker

logger = logging.getLogger(__name__)

_CATEGORY_KEYWORDS = {
    "crypto":    ["bitcoin", "btc", "ethereum", "eth", "crypto", "blockchain", "defi", "solana"],
    "politics":  ["election", "president", "congress", "senate", "vote", "white house", "government"],
    "weather":   ["hurricane", "storm", "temperature", "forecast", "drought", "flood"],
    "sports":    ["nfl", "nba", "mlb", "nhl", "soccer", "championship", "playoffs"],
    "economics": ["fed", "fomc", "interest rate", "inflation", "cpi", "gdp", "recession", "jobs"],
    "general":   [],
}

_REUTERS_RSS = "https://feeds.reuters.com/reuters/topNews"
_AP_RSS       = "https://feeds.apnews.com/apnews/topnews"
_REDDIT_BASE  = "https://www.reddit.com/r/{subreddit}/new.json"

_CACHE_TTL_SECONDS = 21_600  # 6 hours


class NewsEngine:
    """Fetches recent news headlines and scores their relevance to prediction markets."""

    def __init__(self, cost_tracker: "APICostTracker | None" = None):
        self._cost_tracker = cost_tracker
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "polybot/1.0 (news aggregator)"})
        self._relevance_cache: dict[str, tuple[float, float]] = {}  # key → (score, timestamp)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_recent_headlines(self, category: str = "general", hours_back: float = 6.0) -> list[dict]:
        """Fetch recent headlines for a given market category."""
        cutoff = time.time() - hours_back * 3600
        headlines: list[dict] = []

        # NewsAPI
        if NEWSAPI_KEY:
            headlines.extend(self._fetch_newsapi(category, hours_back))

        # Cryptopanic (crypto only)
        if CRYPTOPANIC_KEY and category in ("crypto", "general"):
            headlines.extend(self._fetch_cryptopanic())

        # Reddit
        reddit_map = {
            "politics":  "politics",
            "economics": "economics",
            "crypto":    "CryptoCurrency",
            "general":   "worldnews",
        }
        if category in reddit_map:
            headlines.extend(self._fetch_reddit(reddit_map[category]))

        # RSS (Reuters + AP)
        headlines.extend(self._parse_rss(_REUTERS_RSS))
        headlines.extend(self._parse_rss(_AP_RSS))

        # Deduplicate by title and apply time filter
        seen: set[str] = set()
        filtered: list[dict] = []
        for h in headlines:
            title = h.get("title", "")
            if not title or title in seen:
                continue
            pub = h.get("published_ts", 0)
            if pub and pub < cutoff:
                continue
            seen.add(title)
            filtered.append(h)

        # Filter by category keywords
        if category != "general":
            kws = _CATEGORY_KEYWORDS.get(category, [])
            if kws:
                filtered = [
                    h for h in filtered
                    if any(kw in (h.get("title", "") + h.get("summary", "")).lower() for kw in kws)
                ]

        logger.debug("get_recent_headlines(%s): %d headlines", category, len(filtered))
        return filtered[:30]

    def score_headline_relevance(self, headline: str, market_title: str) -> float:
        """Use Claude to score 0–10 how relevant a headline is to a specific market. Cached."""
        cache_key = hashlib.md5(f"{headline}||{market_title}".encode()).hexdigest()
        cached = self._relevance_cache.get(cache_key)
        if cached and time.time() - cached[1] < _CACHE_TTL_SECONDS:
            return cached[0]

        try:
            import anthropic
            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            message = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=64,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Rate 0-10 how relevant this headline is to this prediction market.\n"
                        f"Headline: {headline}\nMarket: {market_title}\n"
                        f"Reply with ONLY a single number 0-10."
                    ),
                }],
            )
            if self._cost_tracker:
                self._cost_tracker.log_api_call(
                    "anthropic", CLAUDE_MODEL,
                    message.usage.input_tokens, message.usage.output_tokens,
                )
            raw = message.content[0].text.strip()
            score = float(raw.split()[0])
            score = max(0.0, min(10.0, score))
        except Exception as exc:
            logger.debug("score_headline_relevance failed: %s", exc)
            score = 0.0

        self._relevance_cache[cache_key] = (score, time.time())
        return score

    def build_news_context(self, market: dict) -> str:
        """Return the top-3 most relevant recent headlines as a formatted string."""
        title = market.get("title", "")
        category = self._infer_category(title)
        headlines = self.get_recent_headlines(category, hours_back=6.0)
        if not headlines:
            return ""

        scored = []
        for h in headlines[:15]:
            s = self.score_headline_relevance(h["title"], title)
            if s >= 3.0:
                scored.append((s, h))

        scored.sort(key=lambda x: -x[0])
        top3 = scored[:3]
        if not top3:
            return ""

        lines = ["Recent relevant news:"]
        for score, h in top3:
            src = h.get("source", "?")
            lines.append(f"- [{src}] {h['title']}")
        return "\n".join(lines)

    def detect_breaking_news(self) -> dict | None:
        """Flag major breaking headlines that warrant a 30-minute trading pause."""
        try:
            headlines = self.get_recent_headlines("general", hours_back=0.5)
            breaking_keywords = [
                "breaking", "urgent", "flash", "emergency",
                "assassination", "coup", "war declared", "nuclear",
                "crash", "collapse", "bankruptcy",
            ]
            for h in headlines:
                title_lower = h.get("title", "").lower()
                for kw in breaking_keywords:
                    if kw in title_lower:
                        category = self._infer_category(h["title"])
                        return {
                            "headline": h["title"],
                            "category": category,
                            "source": h.get("source", "?"),
                            "impact": "high",
                            "suggested_pause_minutes": 30,
                        }
        except Exception as exc:
            logger.debug("detect_breaking_news error: %s", exc)
        return None

    # ------------------------------------------------------------------
    # Source fetchers
    # ------------------------------------------------------------------

    def _fetch_newsapi(self, category: str, hours_back: float) -> list[dict]:
        if not NEWSAPI_KEY:
            return []
        query_map = {
            "crypto": "bitcoin OR ethereum OR cryptocurrency",
            "politics": "politics OR election OR congress",
            "economics": "federal reserve OR inflation OR GDP OR jobs",
            "weather": "weather OR hurricane OR storm",
            "sports": "NFL OR NBA OR sports championship",
            "general": "top news",
        }
        q = query_map.get(category, "top news")
        try:
            resp = self._session.get(
                "https://newsapi.org/v2/everything",
                params={"q": q, "sortBy": "publishedAt", "pageSize": 20, "apiKey": NEWSAPI_KEY},
                timeout=10,
            )
            resp.raise_for_status()
            articles = resp.json().get("articles", [])
            return [self._normalize_newsapi(a) for a in articles]
        except Exception as exc:
            logger.debug("NewsAPI fetch error: %s", exc)
            return []

    def _fetch_cryptopanic(self) -> list[dict]:
        if not CRYPTOPANIC_KEY:
            return []
        try:
            resp = self._session.get(
                "https://cryptopanic.com/api/v1/posts/",
                params={"auth_token": CRYPTOPANIC_KEY, "public": "true", "kind": "news"},
                timeout=10,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            out = []
            for r in results:
                out.append({
                    "title": r.get("title", ""),
                    "source": r.get("source", {}).get("title", "CryptoPanic"),
                    "url": r.get("url", ""),
                    "published_ts": self._parse_iso_ts(r.get("published_at", "")),
                    "summary": "",
                })
            return out
        except Exception as exc:
            logger.debug("CryptoPanic fetch error: %s", exc)
            return []

    def _fetch_reddit(self, subreddit: str) -> list[dict]:
        try:
            resp = self._session.get(
                _REDDIT_BASE.format(subreddit=subreddit),
                params={"limit": 25},
                timeout=10,
            )
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
            out = []
            for c in children:
                d = c.get("data", {})
                if d.get("is_self") or d.get("stickied"):
                    continue
                out.append({
                    "title": d.get("title", ""),
                    "source": f"r/{subreddit}",
                    "url": d.get("url", ""),
                    "published_ts": float(d.get("created_utc", 0)),
                    "summary": d.get("selftext", "")[:200],
                })
            return out
        except Exception as exc:
            logger.debug("Reddit fetch error (%s): %s", subreddit, exc)
            return []

    def _parse_rss(self, url: str) -> list[dict]:
        try:
            import feedparser
            feed = feedparser.parse(url)
            out = []
            for entry in feed.entries[:20]:
                pub_ts = 0.0
                if hasattr(entry, "published_parsed") and entry.published_parsed:
                    pub_ts = float(datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).timestamp())
                out.append({
                    "title": entry.get("title", ""),
                    "source": feed.feed.get("title", url),
                    "url": entry.get("link", ""),
                    "published_ts": pub_ts,
                    "summary": entry.get("summary", "")[:200],
                })
            return out
        except ImportError:
            logger.debug("feedparser not installed — RSS feeds unavailable")
            return []
        except Exception as exc:
            logger.debug("RSS parse error (%s): %s", url, exc)
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize_newsapi(self, article: dict) -> dict:
        return {
            "title": article.get("title", ""),
            "source": article.get("source", {}).get("name", "NewsAPI"),
            "url": article.get("url", ""),
            "published_ts": self._parse_iso_ts(article.get("publishedAt", "")),
            "summary": article.get("description", "")[:200],
        }

    @staticmethod
    def _parse_iso_ts(iso_str: str) -> float:
        if not iso_str:
            return 0.0
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            return 0.0

    @staticmethod
    def _infer_category(title: str) -> str:
        title_lower = title.lower()
        for category, kws in _CATEGORY_KEYWORDS.items():
            if category == "general":
                continue
            if any(kw in title_lower for kw in kws):
                return category
        return "general"
