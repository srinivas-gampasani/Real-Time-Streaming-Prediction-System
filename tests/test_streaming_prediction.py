"""
Unit Tests — Real-Time Streaming Prediction System
====================================================
Run with:
    python -m pytest tests/ -v
"""

import sys
import json
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def kafka_sim():
    from src.kafka_simulator import KafkaStreamSimulator
    return KafkaStreamSimulator(shadow_pct=0.10)


@pytest.fixture(scope="module")
def registry():
    from src.model_registry import ModelRegistry
    return ModelRegistry.build_and_train()


@pytest.fixture(scope="module")
def purchase_model(registry):
    return registry.get_model("user-events", "v1.0")


@pytest.fixture(scope="module")
def fraud_model(registry):
    return registry.get_model("fraud-signals", "v1.0")


@pytest.fixture(scope="module")
def demand_model(registry):
    return registry.get_model("demand-forecast", "v1.0")


@pytest.fixture(scope="module")
def endpoint_user(registry):
    from src.sagemaker_endpoint import SageMakerEndpoint
    return SageMakerEndpoint(
        "user-events-ep", registry, "user-events",
        min_instances=1, max_instances=5
    )


# ── Kafka Simulator Tests ─────────────────────────────────────────────────────

class TestKafkaSimulator:

    def test_batch_correct_size(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=200)
        assert len(batch) == 200

    def test_message_has_required_fields(self, kafka_sim):
        msg = kafka_sim.generate_batch(n_messages=1)[0]
        for field in ["message_id", "topic", "partition", "offset",
                      "timestamp_ms", "payload", "headers", "is_shadow"]:
            assert hasattr(msg, field), f"Missing field: {field}"

    def test_shadow_pct_approximate(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=2000)
        shadow_count = sum(1 for m in batch if m.is_shadow)
        actual_pct = shadow_count / len(batch)
        assert 0.05 < actual_pct < 0.20, f"Shadow pct {actual_pct} out of range"

    def test_topic_filtering(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=100, topic="fraud-signals")
        assert all(m.topic == "fraud-signals" for m in batch)

    def test_all_topics_generated(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=300)
        topics = {m.topic for m in batch}
        assert len(topics) == 3

    def test_user_payload_fields(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=10, topic="user-events")
        for msg in batch:
            assert "cart_value_usd" in msg.payload
            assert "session_duration_s" in msg.payload

    def test_fraud_payload_fields(self, kafka_sim):
        batch = kafka_sim.generate_batch(n_messages=10, topic="fraud-signals")
        for msg in batch:
            assert "amount_usd" in msg.payload
            assert "velocity_1h" in msg.payload

    def test_traffic_spike_profile(self, kafka_sim):
        profile = kafka_sim.simulate_traffic_spike(
            baseline_rps=1000, spike_multiplier=3.0,
            spike_duration_s=30, ramp_up_s=10
        )
        assert len(profile) == 50  # 10+30+10
        rps_vals = [p["rps"] for p in profile]
        assert max(rps_vals) >= 2500   # at least 2.5x
        assert max(rps_vals) <= 3500   # not more than 3.5x

    def test_save_sample_topics(self, kafka_sim, tmp_path):
        summary = kafka_sim.save_sample_topics(str(tmp_path), messages_per_topic=100)
        assert len(summary) == 3
        for topic in summary:
            assert (tmp_path / f"{topic}.jsonl").exists()
            assert summary[topic]["total_messages"] == 100


# ── Model Registry Tests ──────────────────────────────────────────────────────

class TestModelRegistry:

    def test_all_topics_registered(self, registry):
        models = registry.list_models()
        assert "user-events"     in models
        assert "fraud-signals"   in models
        assert "demand-forecast" in models

    def test_production_version_active(self, registry):
        models = registry.list_models()
        assert models["user-events"]["active_version"] == "v1.0"

    def test_shadow_version_registered(self, registry):
        shadow = registry.get_model("user-events", "v2.0-shadow")
        assert shadow is not None
        assert shadow.version == "v2.0-shadow"

    def test_model_has_metrics(self, purchase_model):
        assert "roc_auc" in purchase_model.train_metrics
        assert purchase_model.train_metrics["roc_auc"] > 0.5

    def test_fraud_model_has_metrics(self, fraud_model):
        assert fraud_model.train_metrics["roc_auc"] > 0.6

    def test_demand_model_has_metrics(self, demand_model):
        assert "mae" in demand_model.train_metrics
        assert demand_model.train_metrics["mae"] > 0


# ── Prediction Tests ──────────────────────────────────────────────────────────

class TestPredictions:

    def test_purchase_model_predicts(self, purchase_model):
        payload = {
            "session_duration_s": 120, "pages_viewed": 5, "cart_value_usd": 89.99,
            "hour_of_day": 14, "day_of_week": 2, "is_returning_user": True,
            "prev_purchases_30d": 2, "discount_applied": False
        }
        result = purchase_model.predict("test-001", payload)
        assert result.prediction in (0, 1)
        assert 0.0 <= result.probability <= 1.0
        assert result.latency_ms > 0

    def test_fraud_model_predicts(self, fraud_model):
        payload = {
            "amount_usd": 1200.0, "card_present": False, "hour_of_day": 2,
            "velocity_1h": 8, "days_since_last_tx": 0,
            "zip_match": False, "device_fingerprint_match": False
        }
        result = fraud_model.predict("test-002", payload)
        assert result.prediction in (0, 1)
        assert result.probability > 0.3   # high fraud signals

    def test_demand_model_predicts(self, demand_model):
        payload = {
            "current_inventory": 100, "avg_daily_sales_30d": 15.0, "price_usd": 29.99,
            "is_promoted": True, "seasonality_index": 1.4,
            "competitor_price_delta": -0.05, "day_of_week": 6,
            "week_of_year": 48, "lead_time_days": 7, "out_of_stock_risk": 0.3
        }
        result = demand_model.predict("test-003", payload)
        assert result.prediction > 0
        assert result.latency_ms > 0

    def test_latency_under_sla(self, purchase_model):
        """P99 latency must stay under 85ms SLA."""
        payloads = [{
            "session_duration_s": 90, "pages_viewed": 3, "cart_value_usd": 55.0,
            "hour_of_day": 12, "day_of_week": 1, "is_returning_user": True,
            "prev_purchases_30d": 1, "discount_applied": False
        }] * 200
        latencies = [
            purchase_model.predict(f"t-{i}", p).latency_ms
            for i, p in enumerate(payloads)
        ]
        p99 = np.percentile(latencies, 99)
        assert p99 <= 85.0, f"P99 latency {p99:.1f}ms exceeds 85ms SLA"

    def test_shadow_model_returns_result(self, registry):
        shadow = registry.get_model("user-events", "v2.0-shadow")
        payload = {
            "session_duration_s": 90, "pages_viewed": 3, "cart_value_usd": 45.0,
            "hour_of_day": 10, "day_of_week": 3, "is_returning_user": False,
            "prev_purchases_30d": 0, "discount_applied": True
        }
        result = shadow.predict("shadow-001", payload, is_shadow=True)
        assert result.is_shadow is True
        assert result.model_version == "v2.0-shadow"


# ── SageMaker Endpoint Tests ──────────────────────────────────────────────────

class TestSageMakerEndpoint:

    def test_invoke_returns_result(self, endpoint_user, kafka_sim):
        msgs = kafka_sim.generate_batch(n_messages=1, topic="user-events")
        result = endpoint_user.invoke(msgs[0].to_dict())
        assert result is not None
        assert result.latency_ms > 0

    def test_batch_invoke(self, endpoint_user, kafka_sim):
        msgs = kafka_sim.generate_batch(n_messages=50, topic="user-events")
        results = endpoint_user.invoke_batch([m.to_dict() for m in msgs])
        assert len(results) == 50
        assert all(r is not None for r in results)

    def test_metrics_collected(self, endpoint_user, kafka_sim):
        msgs = kafka_sim.generate_batch(n_messages=20, topic="user-events")
        for m in msgs:
            endpoint_user.invoke(m.to_dict())
        metrics = endpoint_user.get_metrics()
        assert metrics.total_invocations > 0
        assert metrics.p99_latency_ms > 0

    def test_shadow_traffic_routed(self, endpoint_user, kafka_sim):
        msgs = kafka_sim.generate_batch(n_messages=200, topic="user-events")
        results = [endpoint_user.invoke(m.to_dict()) for m in msgs]
        shadow_results = [r for r in results if r and r.is_shadow]
        assert len(shadow_results) > 0   # some shadow traffic


# ── Shadow Mode Tests ─────────────────────────────────────────────────────────

class TestShadowMode:

    def test_records_comparisons(self, registry):
        from src.shadow_mode import ShadowModeFramework
        from src.model_registry import PredictionResult
        sm = ShadowModeFramework("user-events", min_comparisons=5)
        for i in range(10):
            prod   = PredictionResult(message_id=f"p{i}", topic="user-events",
                                       model_version="v1.0", prediction=1,
                                       probability=0.7, latency_ms=45.0,
                                       features_used=["f"], timestamp_ms=0, is_shadow=False)
            shadow = PredictionResult(message_id=f"s{i}", topic="user-events",
                                       model_version="v2.0-shadow", prediction=1,
                                       probability=0.72, latency_ms=48.0,
                                       features_used=["f"], timestamp_ms=0, is_shadow=True)
            sm.record(prod, shadow)
        assert len(sm._comparisons) == 10

    def test_generates_report(self, registry):
        from src.shadow_mode import ShadowModeFramework
        from src.model_registry import PredictionResult
        sm = ShadowModeFramework("fraud-signals", min_comparisons=5)
        for i in range(20):
            prod   = PredictionResult(message_id=f"p{i}", topic="fraud-signals",
                                       model_version="v1.0", prediction=0,
                                       probability=0.1, latency_ms=42.0,
                                       features_used=["f"], timestamp_ms=0, is_shadow=False)
            shadow = PredictionResult(message_id=f"s{i}", topic="fraud-signals",
                                       model_version="v2.0-shadow", prediction=0,
                                       probability=0.11, latency_ms=44.0,
                                       features_used=["f"], timestamp_ms=0, is_shadow=True)
            sm.record(prod, shadow)
        report = sm.generate_report()
        assert report is not None
        assert report.total_comparisons == 20
        assert 0.0 <= report.agreement_rate <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
