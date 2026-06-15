import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path

from statistical_model import FEATURE_COLS, StatisticalModel, _CATEGORY_KEYWORDS

logger = logging.getLogger(__name__)

_MODEL_PATH  = "classifier_model.pkl"
_LABEL_PATH  = "classifier_label.pkl"

# Extra features beyond StatisticalModel
_EXTRA_COLS = [
    "bid_ask_spread",
    "hour_of_day",
    "day_of_week",
    "is_political",
    "is_crypto",
    "market_age_days",
]

ALL_FEATURE_COLS = FEATURE_COLS + _EXTRA_COLS

_POLITICAL_KW = ["election", "president", "senate", "congress", "vote", "white house", "primary"]


class ClassifierModel:
    """
    XGBoost gradient boosting classifier trained on the same historical data
    as StatisticalModel but with richer engineered features.
    Same AnalysisResult interface.
    """

    def __init__(self, model_path: str = _MODEL_PATH, label_path: str = _LABEL_PATH):
        self._model_path = Path(model_path)
        self._label_path = Path(label_path)
        self.model = None
        self._category_encoder: dict[str, int] = {}
        self._xgb_available = self._check_xgb()
        if self._xgb_available:
            self._load_if_exists()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyze(self, market_data: dict) -> dict | None:
        """Return AnalysisResult dict or None if model not available/trained."""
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
                "reasoning": f"XGBoost: p={estimated_prob:.3f} vs market={market_prob:.3f}",
                "recommended_action": action,
                "suggested_position_size_usd": 5.0,
                "model": "xgb",
                "model_weights": None,
            }
        except Exception as exc:
            logger.error("ClassifierModel.analyze error: %s", exc)
            return None

    def train(self) -> None:
        """Download historical data and fit XGBoost classifier."""
        if not self._xgb_available:
            logger.error("ClassifierModel.train(): xgboost not installed")
            return

        try:
            import numpy as np
            import pandas as pd
            import xgboost as xgb
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import LabelEncoder
        except ImportError as e:
            logger.error("Missing ML dependency for ClassifierModel.train(): %s", e)
            return

        # Reuse StatisticalModel's data downloader
        base = StatisticalModel()
        df = base._download_training_data()
        if df is None or len(df) < 100:
            logger.error("ClassifierModel: insufficient training data")
            return

        logger.info("ClassifierModel: %d samples. Engineering features…", len(df))

        le = LabelEncoder()
        df["category_encoded"] = le.fit_transform(df["category"].fillna("general"))
        self._category_encoder = {c: i for i, c in enumerate(le.classes_)}

        now = datetime.now(timezone.utc)
        df["hour_of_day"] = 12.0
        df["day_of_week"] = float(now.weekday())
        df["bid_ask_spread"] = 0.02
        df["is_political"] = df["title"].str.lower().apply(
            lambda t: float(any(kw in t for kw in _POLITICAL_KW))
        )
        df["is_crypto"] = df["title"].str.lower().apply(
            lambda t: float(any(kw in t for kw in _CATEGORY_KEYWORDS.get("crypto", [])))
        )
        df["market_age_days"] = df["days_since_creation"]

        X = df[ALL_FEATURE_COLS].fillna(0).values.astype(float)
        y = df["outcome"].values.astype(int)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        from sklearn.metrics import roc_auc_score
        test_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, test_proba)
        logger.info("ClassifierModel: test AUC=%.4f", auc)

        self.model = model
        self._model_path.write_bytes(pickle.dumps(model))
        self._label_path.write_bytes(pickle.dumps(self._category_encoder))
        logger.info("ClassifierModel: saved to %s", self._model_path)

    # ------------------------------------------------------------------
    # Feature engineering
    # ------------------------------------------------------------------

    def _build_features(self, market_data: dict):
        import math
        import numpy as np

        # Base features (same as StatisticalModel)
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

        days_since_creation = 30.0
        created_at = market_data.get("created_at") or ""
        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                days_since_creation = (datetime.now(timezone.utc) - dt).days
            except Exception:
                pass

        volume_log = math.log1p(volume)
        liquidity_ratio = volume / max(hours, 1.0)
        base_features = [
            hours, volume_log, price, cat_encoded,
            0.0, days_since_creation, liquidity_ratio,
        ]

        # Extra features
        now = datetime.now(timezone.utc)
        bid_ask_spread = float(market_data.get("spread") or 0.02)
        hour_of_day = float(now.hour)
        day_of_week = float(now.weekday())
        is_political = float(any(kw in title for kw in _POLITICAL_KW))
        is_crypto = float(any(kw in title for kw in _CATEGORY_KEYWORDS.get("crypto", [])))
        market_age_days = days_since_creation

        extra_features = [bid_ask_spread, hour_of_day, day_of_week, is_political, is_crypto, market_age_days]

        return np.array(base_features + extra_features, dtype=float)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_xgb() -> bool:
        try:
            import xgboost  # noqa: F401
            return True
        except ImportError:
            logger.info("ClassifierModel: xgboost not available — model disabled")
            return False

    def _load_if_exists(self) -> None:
        if self._model_path.exists() and self._label_path.exists():
            try:
                self.model = pickle.loads(self._model_path.read_bytes())
                self._category_encoder = pickle.loads(self._label_path.read_bytes())
                logger.info("ClassifierModel: loaded from %s", self._model_path)
            except Exception as exc:
                logger.warning("ClassifierModel: failed to load model: %s", exc)
                self.model = None
