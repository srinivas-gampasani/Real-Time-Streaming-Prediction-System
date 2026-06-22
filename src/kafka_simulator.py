"""
Kafka Stream Simulator
========================
Simulates Kafka topic producers for three ML use cases:

  Topic 1: user-events     — click/purchase prediction features
  Topic 2: fraud-signals   — transaction fraud scoring features
  Topic 3: demand-forecast — inventory demand prediction features

Supports:
  - Normal load (baseline traffic)
  - 3x traffic spike (Black Friday simulation)
  - Canary / shadow routing headers
  - Partition-based routing (model version A/B)
"""

import json
import time
import uuid
import random
import numpy as np
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Dict
from pathlib import Path
from datetime import datetime

random.seed(42)
np.random.seed(42)

TOPICS    = ["user-events", "fraud-signals", "demand-forecast"]
REGIONS   = ["us-east-1", "us-west-2", "eu-west-1"]
MODEL_VERSIONS = ["v1.0", "v1.1", "v2.0-shadow"]
PRODUCTS  = [f"SKU-{i:04d}" for i in range(1, 101)]
USER_IDS  = [f"USR-{i:06d}" for i in range(1, 10001)]
MERCHANTS = [f"MER-{i:04d}" for i in range(1, 501)]


@dataclass
class KafkaMessage:
    message_id: str
    topic: str
    partition: int
    offset: int
    timestamp_ms: float
    key: str
    payload: dict
    headers: dict = field(default_factory=dict)
    is_shadow: bool = False          # shadow mode flag
    model_version: str = "v1.0"

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict())


# ─── Payload Generators ────────────────────────────────────────────────────────

def _user_event_payload(traffic_multiplier: float = 1.0) -> dict:
    """Features for purchase propensity model."""
    return {
        "user_id":            random.choice(USER_IDS),
        "session_duration_s": round(abs(np.random.exponential(120)), 1),
        "pages_viewed":       int(np.random.poisson(4 * traffic_multiplier)),
        "cart_value_usd":     round(abs(np.random.lognormal(3.5, 1.2)), 2),
        "device_type":        random.choice(["mobile", "desktop", "tablet"]),
        "hour_of_day":        random.randint(0, 23),
        "day_of_week":        random.randint(0, 6),
        "is_returning_user":  random.random() > 0.4,
        "prev_purchases_30d": int(np.random.poisson(2)),
        "referral_source":    random.choice(["organic", "paid_search", "social", "email", "direct"]),
        "region":             random.choice(REGIONS),
        "product_category":   random.choice(["electronics", "clothing", "home", "beauty", "sports"]),
        "discount_applied":   random.random() > 0.7,
    }


def _fraud_signal_payload(spike: bool = False) -> dict:
    """Features for fraud detection model."""
    is_fraud_like = random.random() < (0.05 if not spike else 0.12)
    return {
        "transaction_id":    str(uuid.uuid4())[:16],
        "merchant_id":       random.choice(MERCHANTS),
        "amount_usd":        round(abs(np.random.lognormal(4.0, 1.8 if is_fraud_like else 1.0)), 2),
        "merchant_category": random.choice(["retail", "restaurant", "travel", "online", "atm"]),
        "card_present":      not is_fraud_like if random.random() > 0.3 else random.random() > 0.5,
        "country_code":      random.choice(["US", "UK", "CA", "AU", "NG", "RO"]) if is_fraud_like
                             else random.choice(["US", "UK", "CA", "AU"]),
        "hour_of_day":       random.randint(0, 4) if is_fraud_like else random.randint(6, 22),
        "velocity_1h":       int(np.random.poisson(8 if is_fraud_like else 1.5)),
        "days_since_last_tx": int(np.random.exponential(1 if is_fraud_like else 7)),
        "zip_match":          not is_fraud_like,
        "device_fingerprint_match": not is_fraud_like,
        "_gt_fraud":          is_fraud_like,   # ground truth (removed before inference)
    }


def _demand_forecast_payload() -> dict:
    """Features for demand forecasting model."""
    sku = random.choice(PRODUCTS)
    dow = random.randint(0, 6)
    return {
        "sku_id":             sku,
        "store_id":           f"STR-{random.randint(1, 50):03d}",
        "forecast_horizon_d": random.choice([7, 14, 28]),
        "current_inventory":  int(np.random.poisson(150)),
        "avg_daily_sales_30d": round(abs(np.random.lognormal(2.5, 0.8)), 2),
        "price_usd":          round(abs(np.random.lognormal(3.2, 0.9)), 2),
        "is_promoted":        random.random() > 0.8,
        "seasonality_index":  round(np.random.uniform(0.6, 1.8), 3),
        "competitor_price_delta": round(np.random.normal(0, 0.15), 3),
        "day_of_week":        dow,
        "week_of_year":       random.randint(1, 52),
        "lead_time_days":     random.randint(3, 21),
        "out_of_stock_risk":  round(np.random.beta(2, 8), 3),
    }


PAYLOAD_GENERATORS = {
    "user-events":    _user_event_payload,
    "fraud-signals":  _fraud_signal_payload,
    "demand-forecast": _demand_forecast_payload,
}


class KafkaStreamSimulator:
    """
    Simulates Kafka producer sending ML inference requests across three topics.
    Supports normal load, traffic spikes, and shadow-mode routing.
    """

    def __init__(self, shadow_pct: float = 0.1, random_seed: int = 42):
        self.shadow_pct = shadow_pct
        self._offsets: Dict[str, int] = {t: 0 for t in TOPICS}
        self._msg_count = 0
        random.seed(random_seed)
        np.random.seed(random_seed)

    def _next_message(
        self,
        topic: str,
        traffic_multiplier: float = 1.0,
        is_spike: bool = False,
        timestamp_ms: float = None
    ) -> KafkaMessage:
        self._offsets[topic] += 1
        self._msg_count += 1
        ts = timestamp_ms or (time.time() * 1000)

        gen = PAYLOAD_GENERATORS[topic]
        if topic == "user-events":
            payload = gen(traffic_multiplier)
        elif topic == "fraud-signals":
            payload = gen(spike=is_spike)
        else:
            payload = gen()

        is_shadow = random.random() < self.shadow_pct
        model_v   = "v2.0-shadow" if is_shadow else "v1.0"
        partition = self._offsets[topic] % 12   # 12 partitions

        return KafkaMessage(
            message_id=str(uuid.uuid4()),
            topic=topic,
            partition=partition,
            offset=self._offsets[topic],
            timestamp_ms=ts,
            key=payload.get("user_id") or payload.get("transaction_id") or payload.get("sku_id") or "k",
            payload=payload,
            headers={
                "content-type": "application/json",
                "model-version": model_v,
                "x-shadow": str(is_shadow).lower(),
                "x-region": random.choice(REGIONS),
                "x-request-id": str(uuid.uuid4())[:8],
            },
            is_shadow=is_shadow,
            model_version=model_v
        )

    def generate_batch(
        self,
        n_messages: int = 100,
        topic: str = None,
        traffic_multiplier: float = 1.0,
        is_spike: bool = False,
        start_ts_ms: float = None
    ) -> List[KafkaMessage]:
        topics  = [topic] * n_messages if topic else \
                  [random.choice(TOPICS) for _ in range(n_messages)]
        ts_base = start_ts_ms or (time.time() * 1000)
        return [
            self._next_message(t, traffic_multiplier, is_spike,
                               timestamp_ms=ts_base + i * 0.1)
            for i, t in enumerate(topics)
        ]

    def simulate_traffic_spike(
        self,
        baseline_rps: int = 1000,
        spike_multiplier: float = 3.0,
        spike_duration_s: float = 60.0,
        ramp_up_s: float = 10.0
    ) -> List[dict]:
        """
        Simulate a 3x Black Friday traffic spike with ramp-up and ramp-down.
        Returns per-second RPS and latency profile for visualization.
        """
        timeline = []
        total_s = int(ramp_up_s * 2 + spike_duration_s)
        for t in range(total_s):
            if t < ramp_up_s:
                mult = 1.0 + (spike_multiplier - 1.0) * (t / ramp_up_s)
            elif t < ramp_up_s + spike_duration_s:
                mult = spike_multiplier
            else:
                elapsed_down = t - ramp_up_s - spike_duration_s
                mult = spike_multiplier - (spike_multiplier - 1.0) * (elapsed_down / ramp_up_s)
                mult = max(1.0, mult)

            rps = int(baseline_rps * mult)
            # Latency model: baseline 45ms + load-dependent component
            base_lat = 45.0
            load_lat  = max(0, (mult - 2.0)) * 15     # extra latency above 2x
            latency   = base_lat + load_lat + np.random.normal(0, 3)
            latency   = max(20, min(latency, 85))       # capped at 85ms

            timeline.append({
                "second": t,
                "rps": rps,
                "traffic_mult": round(mult, 2),
                "p50_latency_ms": round(latency * 0.85, 1),
                "p95_latency_ms": round(latency * 1.15, 1),
                "p99_latency_ms": round(latency, 1),
                "is_spike": mult > 1.5,
                "autoscale_triggered": mult > 2.0,
            })
        return timeline

    def save_sample_topics(self, output_dir: str, messages_per_topic: int = 500):
        """Save sample Kafka messages to disk for each topic."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        summary = {}
        for topic in TOPICS:
            messages = self.generate_batch(n_messages=messages_per_topic, topic=topic)
            out_path = Path(output_dir) / f"{topic}.jsonl"
            with open(out_path, "w") as f:
                for msg in messages:
                    f.write(msg.to_json() + "\n")
            shadow_count = sum(1 for m in messages if m.is_shadow)
            summary[topic] = {
                "total_messages": len(messages),
                "shadow_messages": shadow_count,
                "shadow_pct": round(shadow_count / len(messages), 3),
            }
            print(f"  [{topic}] {len(messages)} messages "
                  f"({shadow_count} shadow) → {out_path}")
        return summary


if __name__ == "__main__":
    sim = KafkaStreamSimulator(shadow_pct=0.10)
    sim.save_sample_topics("data/kafka_topics", messages_per_topic=500)
