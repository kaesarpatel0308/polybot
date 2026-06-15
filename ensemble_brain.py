import asyncio
import json
import logging
from typing import TYPE_CHECKING

from config import (
    ENSEMBLE_AGREEMENT_THRESHOLD,
    ENSEMBLE_DISAGREEMENT_THRESHOLD,
    GEMINI_API_KEY,
    OPENAI_API_KEY,
)

if TYPE_CHECKING:
    from api_cost_tracker import APICostTracker
    from claude_brain import ClaudeBrain
    from outcome_tracker import OutcomeTracker

logger = logging.getLogger(__name__)

_ANALYSIS_PROMPT_TEMPLATE = """You are an expert prediction market analyst. Analyze this market and return ONLY a JSON object.

Market: {title}
Current YES price: {yes_price} (implied probability: {market_prob:.1%})
Current NO price: {no_price}
24h Volume: ${volume}
Hours to resolution: {hours}
{news_section}

Estimate the TRUE probability this market resolves YES.

Return ONLY this JSON:
{{
  "estimated_probability": <0.0-1.0>,
  "market_probability": <0.0-1.0>,
  "edge_pct": <signed float, positive = YES underpriced>,
  "confidence": "<low|medium|high>",
  "reasoning": "<brief rationale>",
  "recommended_action": "<buy_yes|buy_no|skip>",
  "suggested_position_size_usd": <2.0-50.0>
}}"""


class EnsembleBrain:
    """
    Multi-model ensemble: Claude (0.40) + GPT-4o (0.35) + Gemini 1.5 Pro (0.25).
    Falls back gracefully if any provider is unavailable.
    """

    WEIGHTS: dict[str, float] = {"claude": 0.40, "gpt4o": 0.35, "gemini": 0.25}
    _CALL_TIMEOUT = 20.0  # seconds per model

    def __init__(
        self,
        claude_brain: "ClaudeBrain",
        cost_tracker: "APICostTracker | None" = None,
        outcome_tracker: "OutcomeTracker | None" = None,
    ):
        self._claude = claude_brain
        self._cost_tracker = cost_tracker
        self._outcome_tracker = outcome_tracker

    # ------------------------------------------------------------------
    # Public sync entry point
    # ------------------------------------------------------------------

    def analyze_market_ensemble(
        self,
        market_data: dict,
        news_context: str | None = None,
    ) -> dict | None:
        """Run all three models in parallel and return a weighted ensemble result."""
        try:
            return asyncio.run(self._analyze_ensemble_async(market_data, news_context))
        except Exception as exc:
            logger.error("EnsembleBrain.analyze_market_ensemble error: %s", exc)
            return self._claude.analyze_market(market_data, news_context)

    # ------------------------------------------------------------------
    # Async core
    # ------------------------------------------------------------------

    async def _analyze_ensemble_async(
        self,
        market_data: dict,
        news_context: str | None,
    ) -> dict | None:
        tasks = [
            asyncio.wait_for(self._call_claude_async(market_data, news_context), timeout=self._CALL_TIMEOUT),
            asyncio.wait_for(self._call_openai_async(market_data, news_context), timeout=self._CALL_TIMEOUT),
            asyncio.wait_for(self._call_gemini_async(market_data, news_context), timeout=self._CALL_TIMEOUT),
        ]
        results_raw = await asyncio.gather(*tasks, return_exceptions=True)

        model_names = ["claude", "gpt4o", "gemini"]
        failed: set[str] = set()
        results: dict[str, dict] = {}

        for name, res in zip(model_names, results_raw):
            if isinstance(res, Exception) or res is None:
                logger.warning("EnsembleBrain: %s failed: %s", name, res)
                failed.add(name)
            else:
                results[name] = res

        if not results:
            return None

        weights = self._redistribute_weights(failed)

        # Weighted average probability
        weighted_prob = sum(
            results[name]["estimated_probability"] * weights[name]
            for name in results
        )

        probs = [results[name]["estimated_probability"] for name in results]
        spread_max = max(probs) - min(probs) if len(probs) > 1 else 0.0

        if spread_max <= ENSEMBLE_AGREEMENT_THRESHOLD:
            confidence = "high"
        elif spread_max >= ENSEMBLE_DISAGREEMENT_THRESHOLD:
            confidence = "low"
        else:
            confidence = "medium"

        market_prob = float(market_data.get("yes_price") or 0.5)
        edge_pct = round(weighted_prob - market_prob, 4)

        action = "skip"
        if edge_pct > 0.03:
            action = "buy_yes"
        elif edge_pct < -0.03:
            action = "buy_no"

        reasonings = "; ".join(
            f"[{n}: {results[n].get('reasoning', '')[:80]}]"
            for n in results
        )

        result = {
            "estimated_probability": round(weighted_prob, 4),
            "market_probability": round(market_prob, 4),
            "edge_pct": edge_pct,
            "confidence": confidence,
            "reasoning": reasonings[:500],
            "recommended_action": action,
            "suggested_position_size_usd": float(
                results.get("claude", {}).get("suggested_position_size_usd", 5.0)
            ),
            "model": "ensemble",
            "model_weights": {n: round(weights.get(n, 0), 4) for n in results},
            "_model_results": {n: results[n] for n in results},
        }

        if self._outcome_tracker:
            try:
                self._outcome_tracker.record_prediction(
                    market_id=market_data.get("id") or market_data.get("conditionId") or "",
                    market_title=market_data.get("title", ""),
                    predicted_prob=weighted_prob,
                    actual_action=action,
                    models_used=list(results.keys()),
                    model_weights=result["model_weights"],
                )
            except Exception as exc:
                logger.debug("outcome_tracker.record_prediction failed: %s", exc)

        return result

    # ------------------------------------------------------------------
    # Per-model async callers
    # ------------------------------------------------------------------

    async def _call_claude_async(self, market_data: dict, news_context: str | None) -> dict | None:
        result = await asyncio.to_thread(self._claude.analyze_market, market_data, news_context)
        if result:
            result["model"] = "claude"
        return result

    async def _call_openai_async(self, market_data: dict, news_context: str | None) -> dict | None:
        if not OPENAI_API_KEY:
            return None
        try:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=OPENAI_API_KEY)
            prompt = self._build_prompt(market_data, news_context)
            response = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=512,
            )
            raw = response.choices[0].message.content or ""
            usage = response.usage
            if self._cost_tracker and usage:
                self._cost_tracker.log_api_call(
                    "openai", "gpt-4o",
                    usage.prompt_tokens, usage.completion_tokens,
                )
            data = json.loads(raw)
            return self._normalize_result(data, "gpt4o")
        except Exception as exc:
            logger.warning("OpenAI call failed: %s", exc)
            return None

    async def _call_gemini_async(self, market_data: dict, news_context: str | None) -> dict | None:
        if not GEMINI_API_KEY:
            return None
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel("gemini-1.5-pro")
            prompt = self._build_prompt(market_data, news_context)

            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(
                        response_mime_type="application/json",
                        max_output_tokens=512,
                    ),
                ),
            )
            raw = response.text or ""
            # Approximate token count for cost tracking
            if self._cost_tracker:
                input_tokens = len(prompt) // 4
                output_tokens = len(raw) // 4
                self._cost_tracker.log_api_call("google", "gemini-1.5-pro", input_tokens, output_tokens)
            data = json.loads(raw)
            return self._normalize_result(data, "gemini")
        except Exception as exc:
            logger.warning("Gemini call failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _redistribute_weights(self, failed: set[str]) -> dict[str, float]:
        remaining = {k: v for k, v in self.WEIGHTS.items() if k not in failed}
        total = sum(remaining.values())
        if total == 0:
            return {}
        return {k: v / total for k, v in remaining.items()}

    @staticmethod
    def _build_prompt(market_data: dict, news_context: str | None) -> str:
        yes_price = float(market_data.get("yes_price") or 0.5)
        no_price = round(1 - yes_price, 4)
        news_section = f"News context:\n{news_context}" if news_context else ""
        return _ANALYSIS_PROMPT_TEMPLATE.format(
            title=market_data.get("title", "Unknown"),
            yes_price=yes_price,
            market_prob=yes_price,
            no_price=no_price,
            volume=market_data.get("volume", "N/A"),
            hours=market_data.get("hours_to_resolution", "N/A"),
            news_section=news_section,
        )

    @staticmethod
    def _normalize_result(data: dict, model_name: str) -> dict | None:
        try:
            prob = float(data.get("estimated_probability", 0.5))
            market_prob = float(data.get("market_probability", 0.5))
            edge_pct = float(data.get("edge_pct", prob - market_prob))
            return {
                "estimated_probability": max(0.0, min(1.0, prob)),
                "market_probability": max(0.0, min(1.0, market_prob)),
                "edge_pct": edge_pct,
                "confidence": str(data.get("confidence", "low")),
                "reasoning": str(data.get("reasoning", ""))[:300],
                "recommended_action": str(data.get("recommended_action", "skip")),
                "suggested_position_size_usd": float(data.get("suggested_position_size_usd", 5.0)),
                "model": model_name,
                "model_weights": None,
            }
        except Exception as exc:
            logger.warning("_normalize_result failed for %s: %s", model_name, exc)
            return None
