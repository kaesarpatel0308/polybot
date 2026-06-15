import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path

from config import API_COST_FILE, MONTHLY_API_BUDGET_USD

logger = logging.getLogger(__name__)


class BudgetExceededError(Exception):
    pass


class APICostTracker:
    """Tracks AI API spending across all providers and enforces monthly budget cap."""

    PRICING: dict[str, dict[str, float]] = {
        "claude-sonnet-4-6":  {"input": 3.0 / 1_000_000,  "output": 15.0 / 1_000_000},
        "claude-opus-4-7":    {"input": 15.0 / 1_000_000, "output": 75.0 / 1_000_000},
        "gpt-4o":             {"input": 5.0 / 1_000_000,  "output": 15.0 / 1_000_000},
        "gpt-4o-mini":        {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
        "gemini-1.5-pro":     {"input": 1.25 / 1_000_000, "output": 5.0 / 1_000_000},
        "gemini-1.5-flash":   {"input": 0.075 / 1_000_000,"output": 0.30 / 1_000_000},
    }

    def __init__(self, cost_file: str | None = None, budget_usd: float | None = None):
        self._path = Path(cost_file or API_COST_FILE)
        self._budget = budget_usd if budget_usd is not None else MONTHLY_API_BUDGET_USD

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def log_api_call(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float | None = None,
    ) -> float:
        """Append a record and return the computed cost."""
        if cost_usd is None:
            pricing = self.PRICING.get(model, {"input": 0.0, "output": 0.0})
            cost_usd = input_tokens * pricing["input"] + output_tokens * pricing["output"]

        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(cost_usd, 8),
        }
        records = self._load()
        records.append(record)
        self._save(records)
        logger.debug("API cost logged: %s/%s in=%d out=%d $%.6f", provider, model, input_tokens, output_tokens, cost_usd)
        return cost_usd

    # ------------------------------------------------------------------
    # Spend queries
    # ------------------------------------------------------------------

    def get_daily_spend(self) -> float:
        today = date.today().isoformat()
        return round(sum(r["cost_usd"] for r in self._load() if r["ts"].startswith(today)), 6)

    def get_monthly_spend(self) -> float:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        return round(sum(r["cost_usd"] for r in self._load() if r["ts"].startswith(month)), 6)

    def check_budget(self) -> bool:
        """Returns True (= over budget, halt) if monthly spend >= budget cap."""
        spent = self.get_monthly_spend()
        if spent >= self._budget:
            logger.warning("Monthly API budget exceeded: $%.2f / $%.2f", spent, self._budget)
            return True
        return False

    def spend_summary(self) -> dict:
        """Return breakdown by provider and day/month totals."""
        records = self._load()
        today = date.today().isoformat()
        month = datetime.now(timezone.utc).strftime("%Y-%m")

        by_provider: dict[str, float] = {}
        by_model: dict[str, float] = {}
        daily = 0.0
        monthly = 0.0

        for r in records:
            cost = r["cost_usd"]
            by_provider[r["provider"]] = by_provider.get(r["provider"], 0.0) + cost
            by_model[r["model"]] = by_model.get(r["model"], 0.0) + cost
            if r["ts"].startswith(today):
                daily += cost
            if r["ts"].startswith(month):
                monthly += cost

        return {
            "daily_usd": round(daily, 6),
            "monthly_usd": round(monthly, 6),
            "budget_usd": self._budget,
            "budget_remaining_usd": round(max(0.0, self._budget - monthly), 6),
            "by_provider": {k: round(v, 6) for k, v in by_provider.items()},
            "by_model": {k: round(v, 6) for k, v in by_model.items()},
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self) -> list[dict]:
        if self._path.exists():
            try:
                return json.loads(self._path.read_text())
            except (json.JSONDecodeError, OSError):
                pass
        return []

    def _save(self, records: list[dict]) -> None:
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2))
        tmp.rename(self._path)
