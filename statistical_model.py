import logging
import pickle
from pathlib import Path
from typing import Any

import requests

from config import GAMMA_BASE_URL

logger = logging.getLogger(__name__)

_MODEL_PATH = "stat_model.pkl"
_LABEL_PATH = "stat_label.pkl"

# GraphQL endpoint for Polymarket historical data
_SUBGRAPH_URL = "https://api.thegraph.com/subgraphs/name/polymarket/matic-markets"

FEATURE_COLS = [
    "time_to_resolution_hours",
    "volume_log",
    "price_at_observation",
    "category_encoded",
    "volatility_30d",
    "days_since_creation",
    "liquidity_ratio",
]

_CATEGORY_KEYWORDS = {
    "crypto": ["bitcoin", "btc", "ethereum", "eth", "crypto"],
    "politics": ["election", "president", "congress", "senate", "vote"],
    "economics": ["fed", "fomc", "inflation", "cpi", "gdp", "jobs"],
    "sports": ["nfl", "nba", "mlb", "soccer", "championship"],
    "weather": ["temperature", "rain", "storm", "hurricane"],
}


class StatisticalModel:
    """
    Logistic regression trained on 12 months of historical Polymarket resolution data.
    Returns the same AnalysisResult schema as ClaudeBrain.analyze_market().
    """

    def __init__(self, model_path: str = _MODEL_PATH, label_path: str = _LABEL_PATH):
        self._model_path = Path(model_path)
        self._label_path = Path(label_path)
        self.model = None
        self._category_encoder: dict[str, int] = {}
        self._load_if_exists()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, market_data: dict) -> dict | None:
        """Return AnalysisResult dict or None if model not trained."""
        if self.model is None:
            return None
        try:
            import numpy as np
            features = self._build_features(market_data)
            proba = self.model.predict_proba(features.reshape(1, -1))[0]
            estimated_prob = float(proba[1])
            market_prob = float(market_data.get("yes_price") or 0.5)
            edge_pct = round(estimated_prob - market_prob, 4)

            if abs(edge_pct) >= 0.10:
                confidence = "high"
            elif abs(edge_pct) >= 0.05:
                confidence = "medium"
            else:
                confidence = "low"

            action = "skip"
            if edge_pct > 0.03:
                action = "buy_yes"
            elif edge_pct < -0.03:
                action = "buy_no"

            return {
                "estimated_probability": round(estimated_prob, 4),
                "market_probability": round(market_prob, 4),
                "edge_pct": edge_pct,
                "confidence": confidence,
                "reasoning": f"Logistic regression: p={estimated_prob:.3f} vs market={market_prob:.3f}",
                "recommended_action": action,
                "suggested_position_size_usd": 5.0,
                "model": "stat",
                "model_weights": None,
            }
        except Exception as exc:
            logger.error("StatisticalModel.analyze error: %s", exc)
            return None

    def train(self) -> None:
        """Download historical data and fit logistic regression."""
        try:
            import numpy as np
            import pandas as pd
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import LabelEncoder
        except ImportError as e:
            logger.error("Missing ML dependency for StatisticalModel.train(): %s", e)
            return

        logger.info("StatisticalModel: downloading training data…")
        df = self._download_training_data()
        if df is None or len(df) < 100:
            logger.error("StatisticalModel: insufficient training data (%s rows)", len(df) if df is not None else 0)
            return

        logger.info("StatisticalModel: %d samples. Engineering features…", len(df))
        le = LabelEncoder()
        df["category_encoded"] = le.fit_transform(df["category"].fillna("general"))
        self._category_encoder = {c: i for i, c in enumerate(le.classes_)}

        X = df[FEATURE_COLS].fillna(0).values.astype(float)
        y = df["outcome"].values.astype(int)

        model = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        model.fit(X, y)

        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(model, X, y, cv=5, scoring="neg_brier_score")
        logger.info("StatisticalModel: CV Brier=%.4f ± %.4f", -scores.mean(), scores.std())

        self.model = model
        self._model_path.write_bytes(pickle.dumps(model))
        self._label_path.write_bytes(pickle.dumps(self._category_encoder))
        logger.info("StatisticalModel: saved to %s", self._model_path)

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def _build_features(self, market_data: dict):
        import math
        import numpy as np

        volume = float(market_data.get("volume") or 0)
        hours = float(market_data.get("hours_to_resolution") or 24)
        price = float(market_data.get("yes_price") or 0.5)
        title = (market_data.get("title") or "").lower()

        category = "general"
        for cat, kws in _CATEGORY_KEYWORDS.items():
            if any(kw in title for kw in kws):
                category = cat
                break
        cat_encoded = float(self._category_encoder.get(category, 0))

        created_at = market_data.get("created_at") or ""
        days_since_creation = 30.0
        if created_at:
            try:
                from datetime import datetime, timezone
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                days_since_creation = (datetime.now(timezone.utc) - dt).days
            except Exception:
                pass

        liquidity_ratio = volume / max(hours, 1.0)
        volume_log = math.log1p(volume)

        return np.array([
            hours,
            volume_log,
            price,
            cat_encoded,
            0.0,            # volatility_30d — placeholder, set to 0 if not available
            days_since_creation,
            liquidity_ratio,
        ], dtype=float)

    # ------------------------------------------------------------------
    # Training data download
    # ------------------------------------------------------------------

    def _download_training_data(self):
        try:
            import math
            import pandas as pd
            from datetime import datetime, timedelta, timezone
        except ImportError:
            return None

        markets = []
        cursor = None

        for _ in range(50):  # max 50 pages × ~100 markets = 5000 markets
            query = """
            {
              fixedProductMarketMakers(
                first: 100,
                orderBy: creationTimestamp,
                orderDirection: desc,
                where: {
                  resolutionTimestamp_gt: 0
                  %s
                }
              ) {
                id
                question { title category }
                resolutionTimestamp
                creationTimestamp
                outcomeTokenPrices
                scaledLiquidityParameter
                tradesQuantity
              }
            }
            """ % (f'id_lt: "{cursor}"' if cursor else "")

            try:
                resp = requests.post(_SUBGRAPH_URL, json={"query": query}, timeout=30)
                resp.raise_for_status()
                items = resp.json().get("data", {}).get("fixedProductMarketMakers", [])
            except Exception as exc:
                logger.warning("Subgraph page error: %s", exc)
                break

            if not items:
                break

            for m in items:
                prices = m.get("outcomeTokenPrices") or []
                yes_price = float(prices[0]) if prices else 0.5
                res_ts = float(m.get("resolutionTimestamp") or 0)
                cre_ts = float(m.get("creationTimestamp") or 0)
                if res_ts == 0 or cre_ts == 0:
                    continue

                resolution_dt = datetime.fromtimestamp(res_ts, tz=timezone.utc)
                creation_dt   = datetime.fromtimestamp(cre_ts, tz=timezone.utc)

                # Approximate outcome from final price (>0.95 = YES resolved)
                outcome = 1 if yes_price > 0.95 else (0 if yes_price < 0.05 else None)
                if outcome is None:
                    continue

                volume = float(m.get("tradesQuantity") or 0)
                hours_to_res = max(1.0, (resolution_dt - creation_dt).total_seconds() / 3600)
                title = (m.get("question") or {}).get("title", "")
                category = (m.get("question") or {}).get("category", "general") or "general"

                markets.append({
                    "time_to_resolution_hours": hours_to_res,
                    "volume_log": math.log1p(volume),
                    "price_at_observation": yes_price,
                    "category": category.lower(),
                    "category_encoded": 0,
                    "volatility_30d": 0.0,
                    "days_since_creation": (resolution_dt - creation_dt).days,
                    "liquidity_ratio": volume / max(hours_to_res, 1.0),
                    "outcome": outcome,
                    "title": title,
                })

            cursor = items[-1]["id"]
            if len(markets) >= 5000:
                break

        import pandas as pd
        return pd.DataFrame(markets) if markets else None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_if_exists(self) -> None:
        if self._model_path.exists() and self._label_path.exists():
            try:
                self.model = pickle.loads(self._model_path.read_bytes())
                self._category_encoder = pickle.loads(self._label_path.read_bytes())
                logger.info("StatisticalModel: loaded from %s", self._model_path)
            except Exception as exc:
                logger.warning("StatisticalModel: failed to load model: %s", exc)
                self.model = None
