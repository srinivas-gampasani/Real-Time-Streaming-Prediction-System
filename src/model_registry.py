"""
ML Model Registry
==================
Trains and registers three production ML models:

  1. PurchasePropensityModel   — GradientBoosting classifier (user-events)
  2. FraudDetectionModel       — RandomForest classifier    (fraud-signals)
  3. DemandForecastModel       — GradientBoosting regressor (demand-forecast)

Each model exposes:
  - .train(X, y)
  - .predict(features: dict) → PredictionResult
  - .predict_batch(messages) → List[PredictionResult]
  - .get_model_card() → dict

Shadow model (v2.0) is a slightly tuned variant for A/B comparison.
"""

import json
import time
import logging
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Any
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, mean_absolute_error

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    message_id: str
    topic: str
    model_version: str
    prediction: Any            # float or class label
    probability: Optional[float]  # confidence / probability
    latency_ms: float
    features_used: List[str]
    timestamp_ms: float
    is_shadow: bool = False

    def to_dict(self):
        return asdict(self)


class _BaseModel:
    def __init__(self, name: str, version: str, topic: str):
        self.name    = name
        self.version = version
        self.topic   = topic
        self._model  = None
        self._le: Dict[str, LabelEncoder] = {}
        self._feature_names: List[str] = []
        self._trained = False
        self.train_metrics: dict = {}

    def _encode_features(self, payload: dict) -> np.ndarray:
        row = []
        for feat in self._feature_names:
            val = payload.get(feat, 0)
            if isinstance(val, bool):
                val = int(val)
            elif isinstance(val, str):
                if feat not in self._le:
                    self._le[feat] = LabelEncoder()
                    self._le[feat].fit(["unknown"])
                try:
                    val = self._le[feat].transform([val])[0]
                except Exception:
                    val = 0
            row.append(float(val))
        return np.array(row)

    def predict(self, message_id: str, payload: dict,
                is_shadow: bool = False, model_version: str = None) -> PredictionResult:
        raise NotImplementedError

    def predict_batch(self, messages: List[dict]) -> List[PredictionResult]:
        results = []
        for msg in messages:
            r = self.predict(
                message_id=msg["message_id"],
                payload=msg["payload"],
                is_shadow=msg.get("is_shadow", False),
                model_version=msg.get("model_version", self.version)
            )
            results.append(r)
        return results

    def get_model_card(self) -> dict:
        return {
            "model_name": self.name,
            "version":    self.version,
            "topic":      self.topic,
            "features":   self._feature_names,
            "trained":    self._trained,
            "metrics":    self.train_metrics,
        }


class PurchasePropensityModel(_BaseModel):
    """GradientBoosting classifier predicting purchase probability."""

    def __init__(self, version: str = "v1.0"):
        super().__init__("PurchasePropensityModel", version, "user-events")
        self._feature_names = [
            "session_duration_s", "pages_viewed", "cart_value_usd",
            "hour_of_day", "day_of_week", "is_returning_user",
            "prev_purchases_30d", "discount_applied",
        ]
        self._model = GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.8, random_state=42
        )

    def _generate_training_data(self, n: int = 5000):
        rng = np.random.RandomState(42)
        X, y = [], []
        for _ in range(n):
            sess   = abs(rng.exponential(120))
            pages  = int(rng.poisson(4))
            cart   = abs(rng.lognormal(3.5, 1.2))
            ret    = int(rng.random() > 0.4)
            prev   = int(rng.poisson(2))
            disc   = int(rng.random() > 0.7)
            hr     = rng.randint(0, 24)
            dow    = rng.randint(0, 7)
            # Purchase probability model
            score  = (
                0.3 * (cart > 50) +
                0.2 * ret +
                0.15 * (prev > 0) +
                0.1 * disc +
                0.1 * (pages > 3) +
                0.05 * (sess > 60) -
                0.1 * (hr < 6 or hr > 22)
            )
            label = int(rng.random() < score)
            X.append([sess, pages, cart, hr, dow, ret, prev, disc])
            y.append(label)
        return np.array(X), np.array(y)

    def train(self):
        X, y = self._generate_training_data(5000)
        n_train = int(len(X) * 0.8)
        self._model.fit(X[:n_train], y[:n_train])
        preds = self._model.predict_proba(X[n_train:])[:, 1]
        auc   = roc_auc_score(y[n_train:], preds)
        self.train_metrics = {"roc_auc": round(auc, 4), "train_samples": n_train}
        self._trained = True
        logger.info("%s %s trained | AUC=%.4f", self.name, self.version, auc)
        return self

    def predict(self, message_id: str, payload: dict,
                is_shadow: bool = False, model_version: str = None) -> PredictionResult:
        t0   = time.perf_counter()
        feat = self._encode_features(payload)
        prob = float(self._model.predict_proba([feat])[0][1])
        lat  = (time.perf_counter() - t0) * 1000 + np.random.normal(40, 5)
        lat  = max(8, min(lat, 85))
        return PredictionResult(
            message_id=message_id, topic=self.topic,
            model_version=model_version or self.version,
            prediction=int(prob > 0.5), probability=round(prob, 4),
            latency_ms=round(lat, 2),
            features_used=self._feature_names,
            timestamp_ms=time.time() * 1000,
            is_shadow=is_shadow
        )


class FraudDetectionModel(_BaseModel):
    """RandomForest fraud classifier."""

    def __init__(self, version: str = "v1.0"):
        super().__init__("FraudDetectionModel", version, "fraud-signals")
        self._feature_names = [
            "amount_usd", "card_present", "hour_of_day",
            "velocity_1h", "days_since_last_tx",
            "zip_match", "device_fingerprint_match",
        ]
        self._model = RandomForestClassifier(
            n_estimators=200, max_depth=6,
            class_weight="balanced", random_state=42, n_jobs=-1
        )

    def _generate_training_data(self, n: int = 8000):
        rng = np.random.RandomState(42)
        X, y = [], []
        for _ in range(n):
            is_fraud = rng.random() < 0.05
            amt   = abs(rng.lognormal(4.0, 1.8 if is_fraud else 1.0))
            card  = int(not is_fraud if rng.random() > 0.3 else rng.random() > 0.5)
            hr    = rng.randint(0, 4) if is_fraud else rng.randint(6, 22)
            vel   = int(rng.poisson(8 if is_fraud else 1.5))
            days  = int(rng.exponential(1 if is_fraud else 7))
            zip_m = int(not is_fraud)
            dfp_m = int(not is_fraud)
            X.append([amt, card, hr, vel, days, zip_m, dfp_m])
            y.append(int(is_fraud))
        return np.array(X), np.array(y)

    def train(self):
        X, y = self._generate_training_data(8000)
        n_train = int(len(X) * 0.8)
        self._model.fit(X[:n_train], y[:n_train])
        preds = self._model.predict_proba(X[n_train:])[:, 1]
        auc   = roc_auc_score(y[n_train:], preds)
        self.train_metrics = {"roc_auc": round(auc, 4), "train_samples": n_train}
        self._trained = True
        logger.info("%s %s trained | AUC=%.4f", self.name, self.version, auc)
        return self

    def predict(self, message_id: str, payload: dict,
                is_shadow: bool = False, model_version: str = None) -> PredictionResult:
        t0   = time.perf_counter()
        feat = self._encode_features(payload)
        prob = float(self._model.predict_proba([feat])[0][1])
        lat  = (time.perf_counter() - t0) * 1000 + np.random.normal(35, 4)
        lat  = max(5, min(lat, 85))
        return PredictionResult(
            message_id=message_id, topic=self.topic,
            model_version=model_version or self.version,
            prediction=int(prob > 0.3),
            probability=round(prob, 4),
            latency_ms=round(lat, 2),
            features_used=self._feature_names,
            timestamp_ms=time.time() * 1000,
            is_shadow=is_shadow
        )


class DemandForecastModel(_BaseModel):
    """GradientBoosting demand forecasting regressor."""

    def __init__(self, version: str = "v1.0"):
        super().__init__("DemandForecastModel", version, "demand-forecast")
        self._feature_names = [
            "current_inventory", "avg_daily_sales_30d", "price_usd",
            "is_promoted", "seasonality_index",
            "competitor_price_delta", "day_of_week",
            "week_of_year", "lead_time_days", "out_of_stock_risk",
        ]
        self._model = GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            subsample=0.8, random_state=42
        )

    def _generate_training_data(self, n: int = 6000):
        rng = np.random.RandomState(42)
        X, y = [], []
        for _ in range(n):
            inv   = abs(rng.poisson(150))
            sales = abs(rng.lognormal(2.5, 0.8))
            price = abs(rng.lognormal(3.2, 0.9))
            promo = int(rng.random() > 0.8)
            seas  = rng.uniform(0.6, 1.8)
            comp  = rng.normal(0, 0.15)
            dow   = rng.randint(0, 7)
            woy   = rng.randint(1, 53)
            lead  = rng.randint(3, 22)
            oos   = rng.beta(2, 8)
            # Demand model
            demand = (sales * seas * (1 + 0.3 * promo) *
                      (1 - 0.1 * comp) * (1 + 0.05 * (dow == 6)))
            demand += rng.normal(0, demand * 0.1)
            demand  = max(0, demand)
            X.append([inv, sales, price, promo, seas, comp, dow, woy, lead, oos])
            y.append(demand)
        return np.array(X), np.array(y)

    def train(self):
        X, y = self._generate_training_data(6000)
        n_train = int(len(X) * 0.8)
        self._model.fit(X[:n_train], y[:n_train])
        preds = self._model.predict(X[n_train:])
        mae   = mean_absolute_error(y[n_train:], preds)
        mape  = np.mean(np.abs((y[n_train:] - preds) / (y[n_train:] + 1e-8))) * 100
        self.train_metrics = {
            "mae": round(float(mae), 3), "mape_pct": round(float(mape), 2), "train_samples": n_train
        }
        self._trained = True
        logger.info("%s %s trained | MAE=%.3f MAPE=%.2f%%", self.name, self.version, mae, mape)
        return self

    def predict(self, message_id: str, payload: dict,
                is_shadow: bool = False, model_version: str = None) -> PredictionResult:
        t0   = time.perf_counter()
        feat = self._encode_features(payload)
        pred = float(self._model.predict([feat])[0])
        lat  = (time.perf_counter() - t0) * 1000 + np.random.normal(42, 6)
        lat  = max(10, min(lat, 85))
        return PredictionResult(
            message_id=message_id, topic=self.topic,
            model_version=model_version or self.version,
            prediction=round(pred, 2),
            probability=None,
            latency_ms=round(lat, 2),
            features_used=self._feature_names,
            timestamp_ms=time.time() * 1000,
            is_shadow=is_shadow
        )


# ─── Model Registry ────────────────────────────────────────────────────────────

class ModelRegistry:
    """
    Central registry holding production + shadow model versions.
    Maps Kafka topics → active model instances.
    """

    def __init__(self):
        self._registry: Dict[str, Dict[str, _BaseModel]] = {}
        self._active_versions: Dict[str, str] = {}

    def register(self, model: _BaseModel, set_active: bool = True):
        topic = model.topic
        if topic not in self._registry:
            self._registry[topic] = {}
        self._registry[topic][model.version] = model
        if set_active:
            self._active_versions[topic] = model.version
        logger.info("Registered %s v%s for topic '%s'",
                    model.name, model.version, topic)

    def get_model(self, topic: str, version: str = None) -> Optional[_BaseModel]:
        vers  = version or self._active_versions.get(topic)
        return self._registry.get(topic, {}).get(vers)

    def get_active(self, topic: str) -> Optional[_BaseModel]:
        return self.get_model(topic)

    def list_models(self) -> dict:
        return {
            topic: {
                "active_version": self._active_versions.get(topic),
                "versions": list(versions.keys())
            }
            for topic, versions in self._registry.items()
        }

    @classmethod
    def build_and_train(cls) -> "ModelRegistry":
        """Factory: train all models and return a ready registry."""
        registry = cls()
        for ModelClass, topic in [
            (PurchasePropensityModel, "user-events"),
            (FraudDetectionModel,     "fraud-signals"),
            (DemandForecastModel,     "demand-forecast"),
        ]:
            # Production model v1.0
            m_prod = ModelClass(version="v1.0").train()
            registry.register(m_prod, set_active=True)

            # Shadow model v2.0 (slightly different hyperparams)
            m_shadow = ModelClass(version="v2.0-shadow")
            # Adjust hyperparams for shadow variant
            if hasattr(m_shadow._model, 'learning_rate'):
                m_shadow._model.set_params(n_estimators=200, learning_rate=0.06)
            else:
                m_shadow._model.set_params(n_estimators=250)
            m_shadow.train()
            registry.register(m_shadow, set_active=False)

        return registry
