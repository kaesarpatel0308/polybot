import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from config import GAMMA_BASE_URL, PREDICTIONS_FILE

if TYPE_CHECKING:
    from scanner import MarketScanner

logger = logging.getLogger(__name__)


class OutcomeTracker:
    """Records every prediction and its eventual outcome for calibration and model retraining."""

    def __init__(self, predictions_file: str | None = None):
        self._path = Path(predictions_file or PREDICTIONS_FILE)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_prediction(
        self,
        market_id: str,
        market_title: str,
        predicted_prob: float,
        actual_action: str,
        models_used: list[str],
        model_weights: dict | None = None,
        timestamp: str | None = None,
    ) -> None:
        record = {
            "market_id": market_id,
            "market_title": market_title,
            "predicted_prob": round(predicted_prob, 6),
            "actual_action": actual_action,
            "models_used": models_used,
            "model_weights": model_weights,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "resolved": False,
            "outcome": None,
            "resolved_at": None,
        }
        records = self._load()
        # Avoid duplicates for same market within same session
        if not any(r["market_id"] == market_id and r["timestamp"] == record["timestamp"] for r in records):
            records.append(record)
            self._save(records)
            logger.debug("Prediction recorded: %s → %.3f (%s)", market_id[:12], predicted_prob, actual_action)

    # ------------------------------------------------------------------
    # Resolution checking
    # ------------------------------------------------------------------

    def check_resolutions(self, scanner: "MarketScanner") -> list[dict]:
        """Poll Gamma API for resolved markets matching unresolved predictions."""
        import requests

        records = self._load()
        unresolved = [r for r in records if not r["resolved"]]
        if not unresolved:
            return []

        resolved_this_run: list[dict] = []
        market_ids = list({r["market_id"] for r in unresolved})

        # Batch up to 20 IDs per request
        for i in range(0, len(market_ids), 20):
            batch = market_ids[i:i + 20]
            try:
                resp = requests.get(
                    f"{GAMMA_BASE_URL}/markets",
                    params={"ids": ",".join(batch)},
                    timeout=15,
                )
                resp.raise_for_status()
                markets_data = resp.json()
                if isinstance(markets_data, dict):
                    markets_data = markets_data.get("markets", [])
            except Exception as exc:
                logger.error("check_resolutions fetch error: %s", exc)
                continue

            resolution_map: dict[str, float | None] = {}
            for m in markets_data:
                mid = m.get("id") or m.get("conditionId", "")
                result = m.get("result") or m.get("resolution")
                if result is not None:
                    outcome_val = 1.0 if str(result).lower() in ("yes", "1", "true") else 0.0
                    resolution_map[mid] = outcome_val

            for record in records:
                if record["market_id"] in resolution_map and not record["resolved"]:
                    record["resolved"] = True
                    record["outcome"] = resolution_map[record["market_id"]]
                    record["resolved_at"] = datetime.now(timezone.utc).isoformat()
                    resolved_this_run.append(record)

        if resolved_this_run:
            self._save(records)
            logger.info("Resolved %d predictions", len(resolved_this_run))

        return resolved_this_run

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    def calculate_brier_score(self, model: str | None = None) -> float:
        """Brier score = mean((predicted_prob - outcome)²). Lower is better (0 is perfect)."""
        records = [r for r in self._load() if r["resolved"] and r["outcome"] is not None]
        if model:
            records = [r for r in records if model in (r.get("models_used") or [])]
        if not records:
            return float("nan")
        score = sum((r["predicted_prob"] - r["outcome"]) ** 2 for r in records) / len(records)
        return round(score, 6)

    def model_performance_breakdown(self) -> dict[str, dict]:
        """Per-model accuracy stats."""
        records = [r for r in self._load() if r["resolved"] and r["outcome"] is not None]
        stats: dict[str, dict] = {}

        for record in records:
            for model in (record.get("models_used") or []):
                if model not in stats:
                    stats[model] = {"n": 0, "brier_sum": 0.0, "correct": 0}
                s = stats[model]
                s["n"] += 1
                s["brier_sum"] += (record["predicted_prob"] - record["outcome"]) ** 2
                predicted_yes = record["predicted_prob"] >= 0.5
                actual_yes = record["outcome"] >= 0.5
                if predicted_yes == actual_yes:
                    s["correct"] += 1

        return {
            model: {
                "n": s["n"],
                "brier_score": round(s["brier_sum"] / s["n"], 6) if s["n"] else None,
                "accuracy": round(s["correct"] / s["n"], 4) if s["n"] else None,
            }
            for model, s in stats.items()
        }

    def export_training_data(self) -> list[dict]:
        """Return resolved predictions formatted for statistical_model / classifier_model training."""
        return [
            {
                "market_id": r["market_id"],
                "market_title": r["market_title"],
                "predicted_prob": r["predicted_prob"],
                "outcome": r["outcome"],
                "models_used": r.get("models_used", []),
                "timestamp": r["timestamp"],
                "resolved_at": r.get("resolved_at"),
            }
            for r in self._load()
            if r["resolved"] and r["outcome"] is not None
        ]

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
