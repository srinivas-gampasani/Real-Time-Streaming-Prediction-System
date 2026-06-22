"""
Grafana Metrics Collector
==========================
Collects real-time inference metrics and generates Grafana-style
time-series data for dashboards.

Panels simulated:
  1. Request rate (RPS) over time
  2. P50 / P95 / P99 latency
  3. Instance count (autoscaling)
  4. Error rate
  5. Shadow vs production agreement rate
  6. CPU utilization per instance
  7. Fraud detection alert rate
  8. Demand forecast MAPE

In production: metrics are pushed to Prometheus → scraped by Grafana.
Here: metrics are written to JSON files + rendered as matplotlib plots.
"""

import json
import time
import logging
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict
from pathlib import Path
from collections import defaultdict

logger = logging.getLogger(__name__)


@dataclass
class MetricPoint:
    timestamp_ms: float
    metric_name: str
    value: float
    labels: Dict[str, str]

    def to_dict(self):
        return asdict(self)


class GrafanaMetricsCollector:
    """
    Collects inference metrics and builds time-series for dashboard panels.
    """

    def __init__(self, output_dir: str = "outputs/metrics"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._series: Dict[str, List[MetricPoint]] = defaultdict(list)
        self._start_ts = time.time()

    def record(self, metric_name: str, value: float, labels: Dict[str, str] = None):
        pt = MetricPoint(
            timestamp_ms=time.time() * 1000,
            metric_name=metric_name,
            value=value,
            labels=labels or {}
        )
        self._series[metric_name].append(pt)

    def record_inference(self, result, topic: str, variant: str = "production"):
        """Record all metrics for a single inference result."""
        if result is None:
            self.record("inference_errors_total", 1, {"topic": topic, "variant": variant})
            return
        self.record("inference_latency_ms",   result.latency_ms,   {"topic": topic, "variant": variant})
        self.record("inference_requests_total", 1,                  {"topic": topic, "variant": variant})
        if result.probability is not None:
            self.record("prediction_score",   result.probability,   {"topic": topic, "model": result.model_version})

    def record_endpoint_metrics(self, metrics_dict: dict, topic: str):
        """Record endpoint-level metrics snapshot."""
        for key in ["p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
                    "instance_count", "cpu_utilization_pct", "total_invocations"]:
            self.record(key, metrics_dict.get(key, 0), {"topic": topic})

    def record_scaling_event(self, event_type: str, old_count: int,
                             new_count: int, topic: str):
        self.record("autoscale_instance_count", new_count, {"topic": topic, "event": event_type})
        logger.info("Scaling event recorded: %s %d→%d [%s]",
                    event_type, old_count, new_count, topic)

    def build_traffic_timeline(
        self,
        spike_profile: List[dict],
        baseline_rps: int = 1000
    ) -> List[dict]:
        """Build synthetic traffic + latency timeline from spike profile."""
        timeline = []
        for pt in spike_profile:
            timeline.append({
                "second":          pt["second"],
                "rps":             pt["rps"],
                "traffic_mult":    pt["traffic_mult"],
                "p50_latency_ms":  pt["p50_latency_ms"],
                "p95_latency_ms":  pt["p95_latency_ms"],
                "p99_latency_ms":  pt["p99_latency_ms"],
                "is_spike":        pt["is_spike"],
                "autoscale_triggered": pt["autoscale_triggered"],
            })
            self.record("rps",             pt["rps"],             {"phase": "spike_sim"})
            self.record("p99_latency_ms",  pt["p99_latency_ms"],  {"phase": "spike_sim"})
            self.record("traffic_mult",    pt["traffic_mult"],     {"phase": "spike_sim"})
        return timeline

    def build_instance_scaling_timeline(
        self,
        traffic_timeline: List[dict],
        scale_out_rps: int = 800,
        scale_out_cooldown_s: float = 90.0,
        min_inst: int = 1,
        max_inst: int = 10
    ) -> List[dict]:
        """Simulate autoscaling instance count alongside traffic."""
        instances     = min_inst
        last_scale_ts = -999
        scaling_tl    = []

        for pt in traffic_timeline:
            t   = pt["second"]
            rps = pt["rps"]
            rps_per_inst = rps / max(instances, 1)

            if rps_per_inst > scale_out_rps and (t - last_scale_ts) >= scale_out_cooldown_s:
                new_inst  = min(max_inst, instances + max(1, int(rps / scale_out_rps - instances) + 1))
                if new_inst > instances:
                    instances     = new_inst
                    last_scale_ts = t

            scaling_tl.append({
                "second":         t,
                "instance_count": instances,
                "rps":            rps,
                "rps_per_inst":   round(rps / max(instances, 1), 1),
            })
        return scaling_tl

    def get_series(self, metric_name: str) -> List[float]:
        return [pt.value for pt in self._series.get(metric_name, [])]

    def save_all_series(self) -> str:
        out = {name: [pt.to_dict() for pt in pts]
               for name, pts in self._series.items()}
        path = self.output_dir / "metrics_series.json"
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        logger.info("Metrics series saved → %s (%d series)", path, len(out))
        return str(path)

    def summary(self) -> dict:
        def safe_stats(vals):
            if not vals:
                return {}
            arr = np.array(vals)
            return {"mean": round(float(arr.mean()), 3),
                    "p50":  round(float(np.percentile(arr, 50)), 3),
                    "p95":  round(float(np.percentile(arr, 95)), 3),
                    "p99":  round(float(np.percentile(arr, 99)), 3),
                    "count": len(arr)}

        return {
            "latency":    safe_stats(self.get_series("inference_latency_ms")),
            "p99_spike":  safe_stats(self.get_series("p99_latency_ms")),
            "total_requests": sum(self.get_series("inference_requests_total")),
            "total_errors":   sum(self.get_series("inference_errors_total")),
            "uptime_s": round(time.time() - self._start_ts, 2),
        }
