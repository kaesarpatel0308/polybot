import json
import logging
from typing import TYPE_CHECKING, Any

import anthropic

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

if TYPE_CHECKING:
    from api_cost_tracker import APICostTracker

logger = logging.getLogger(__name__)

_ANALYSIS_SCHEMA = {
    "estimated_probability": float,
    "market_probability": float,
    "edge_pct": float,
    "confidence": str,          # low / medium / high
    "reasoning": str,
    "recommended_action": str,  # buy_yes / buy_no / skip
    "suggested_position_size_usd": float,
    "model": str,               # "claude" | "ensemble" | "stat" | "xgb"
    "model_weights": dict,      # populated by EnsembleBrain; None otherwise
}

_WEATHER_EXTRA = {
    "weather_confidence": str,          # low / medium / high
    "forecast_vs_bucket_note": str,
}


class ClaudeBrain:
    """Uses Claude to estimate true market probabilities and find edges."""

    def __init__(self, cost_tracker: "APICostTracker | None" = None):
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._cost_tracker = cost_tracker

    # ------------------------------------------------------------------
    # Core analysis
    # ------------------------------------------------------------------

    def analyze_market(
        self,
        market_data: dict,
        news_context: str | None = None,
    ) -> dict | None:
        """
        Ask Claude to assess a market and return a structured edge estimate.

        market_data keys expected: title, yes_price, no_price, volume,
                                   hours_to_resolution.
        """
        yes_price = market_data.get("yes_price", "?")
        no_price = market_data.get("no_price", 1 - float(yes_price or 0)) if yes_price != "?" else "?"
        market_prob = float(yes_price) if yes_price != "?" else 0.5

        prompt = f"""You are an expert prediction market analyst. Analyze the following market and return ONLY a JSON object — no extra text.

Market: {market_data.get('title', 'Unknown')}
Current YES price: {yes_price} (implied probability: {market_prob:.1%})
Current NO price: {no_price}
24h Volume: ${market_data.get('volume', 'N/A')}
Hours to resolution: {market_data.get('hours_to_resolution', 'N/A')}
{f'News context: {news_context}' if news_context else ''}

Estimate the TRUE probability that this market resolves YES based on all available reasoning. Compare to the market's implied probability and identify any edge.

Return this exact JSON structure:
{{
  "estimated_probability": <0.0-1.0>,
  "market_probability": <0.0-1.0>,
  "edge_pct": <signed float, positive = YES is underpriced>,
  "confidence": "<low|medium|high>",
  "reasoning": "<brief rationale>",
  "recommended_action": "<buy_yes|buy_no|skip>",
  "suggested_position_size_usd": <2.0-50.0>
}}"""

        return self._call_claude(prompt, _ANALYSIS_SCHEMA)

    def analyze_weather_market(
        self,
        market_data: dict,
        forecast_temp: float,
        bucket_range: str,
        city: str,
    ) -> dict | None:
        """
        Assess a temperature bucket market using an NWS forecast.

        Returns the standard analysis JSON plus weather_confidence and
        forecast_vs_bucket_note fields.
        """
        yes_price = market_data.get("yes_price", "?")
        market_prob = float(yes_price) if yes_price not in (None, "?") else 0.5

        prompt = f"""You are an expert prediction market analyst specialising in weather markets. Return ONLY a JSON object.

City: {city.upper()}
NWS Forecast High Temperature: {forecast_temp}°F
Market bucket: "{bucket_range}"
Market: {market_data.get('title', 'Unknown')}
Current YES price: {yes_price} (implied prob: {market_prob:.1%})
Hours to resolution: {market_data.get('hours_to_resolution', 'N/A')}

Task:
1. Determine whether {forecast_temp}°F falls inside the bucket "{bucket_range}".
2. Assess NWS forecast reliability (NWS is highly accurate within 24h, less so beyond 48h).
3. Estimate the TRUE probability the bucket resolves YES.
4. Compare to market implied probability to find edge.

Return this exact JSON structure:
{{
  "estimated_probability": <0.0-1.0>,
  "market_probability": <0.0-1.0>,
  "edge_pct": <signed float, positive = YES is underpriced>,
  "confidence": "<low|medium|high>",
  "reasoning": "<brief rationale>",
  "recommended_action": "<buy_yes|buy_no|skip>",
  "suggested_position_size_usd": <2.0-50.0>,
  "weather_confidence": "<low|medium|high>",
  "forecast_vs_bucket_note": "<explanation of forecast-to-bucket mapping>"
}}"""

        schema = {**_ANALYSIS_SCHEMA, **_WEATHER_EXTRA}
        return self._call_claude(prompt, schema)

    # ------------------------------------------------------------------
    # Batch analysis
    # ------------------------------------------------------------------

    def find_micro_opportunities(self, markets_list: list[dict]) -> list[dict]:
        """
        Batch-analyze multiple markets and return only high-confidence edges.
        Limits API calls by filtering low-volume markets first.
        """
        opportunities = []
        for market in markets_list:
            try:
                result = self.analyze_market(market)
                if result is None:
                    continue
                if (
                    result.get("confidence") == "high"
                    and result.get("recommended_action") != "skip"
                    and abs(result.get("edge_pct", 0)) >= 0.03
                ):
                    opportunities.append({**market, "analysis": result})
            except Exception as exc:
                logger.warning("analyze_market failed for %s: %s", market.get("title"), exc)
        logger.info("find_micro_opportunities: %d/%d markets have high-confidence edge", len(opportunities), len(markets_list))
        return opportunities

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _call_claude(self, prompt: str, schema: dict) -> dict | None:
        """Send a prompt to Claude, parse and validate the JSON response."""
        try:
            message = self.client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            if self._cost_tracker:
                self._cost_tracker.log_api_call(
                    "anthropic", CLAUDE_MODEL,
                    message.usage.input_tokens, message.usage.output_tokens,
                )
            raw = message.content[0].text.strip()
            result = self._parse_json(raw)
            if result is None:
                return None
            return self._validate(result, schema)
        except anthropic.APIError as exc:
            logger.error("Claude API error: %s", exc)
            return None
        except Exception as exc:
            logger.error("Unexpected error calling Claude: %s", exc)
            return None

    @staticmethod
    def _parse_json(text: str) -> dict | None:
        """Extract a JSON object from a text response."""
        # Strip markdown code fences if present
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                part = part.strip().lstrip("json").strip()
                try:
                    return json.loads(part)
                except json.JSONDecodeError:
                    continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find the JSON object within the text
            import re
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
        logger.warning("Could not parse Claude response as JSON: %s", text[:200])
        return None

    @staticmethod
    def _validate(data: dict, schema: dict) -> dict | None:
        """Coerce values to expected types; return None if critically malformed."""
        # Keys we supply ourselves — Claude never returns these
        _INJECTED_DEFAULTS: dict[str, Any] = {
            "model": "claude",
            "model_weights": None,
            "weather_confidence": "unknown",
            "forecast_vs_bucket_note": "unknown",
        }

        out: dict[str, Any] = {}
        for key, typ in schema.items():
            val = data.get(key)
            if val is None:
                if key in _INJECTED_DEFAULTS:
                    out[key] = _INJECTED_DEFAULTS[key]
                    continue
                logger.warning("Claude response missing required key: %s", key)
                out[key] = None
                continue
            if key in ("model_weights",) or val is None:
                out[key] = val
                continue
            try:
                out[key] = typ(val)
            except (ValueError, TypeError):
                logger.warning("Could not coerce key %s value %r to %s", key, val, typ)
                out[key] = val
        # Clamp probabilities
        for prob_key in ("estimated_probability", "market_probability"):
            if isinstance(out.get(prob_key), float):
                out[prob_key] = max(0.0, min(1.0, out[prob_key]))
        return out
