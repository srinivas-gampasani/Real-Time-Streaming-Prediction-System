"""
run_streaming_prediction.py
============================
Full pipeline execution:
  1. Train all three ML models (Purchase, Fraud, Demand)
  2. Simulate Kafka event streams across all topics
  3. Run inference through SageMaker endpoints (production + shadow)
  4. Simulate 3x Black Friday traffic spike with autoscaling
  5. Generate shadow mode comparison reports
  6. Collect Grafana metrics
  7. Generate all proof visualizations

Usage:
    python run_streaming_prediction.py
"""

import sys
import json
import time
import logging
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent))

for d in ["outputs/plots", "outputs/reports", "outputs/metrics",
          "outputs/shadow_mode", "outputs/scaling_logs",
          "data/kafka_topics"]:
    Path(d).mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/pipeline.log", mode="w")
    ]
)
logger = logging.getLogger("run_streaming_prediction")


def main():
    print("\n" + "="*70)
    print("   REAL-TIME STREAMING PREDICTION SYSTEM")
    print("   Srinivas Gampasani — AI & ML Engineer")
    print("="*70)

    # ── 1. Train models ──────────────────────────────────────────────────────
    print("\n[1/7] Training ML models (Purchase, Fraud, Demand)...")
    from src.model_registry import ModelRegistry

    t0 = time.time()
    registry = ModelRegistry.build_and_train()
    train_time = time.time() - t0

    models = registry.list_models()
    print(f"      ✓ Models trained in {train_time:.2f}s")
    for topic, info in models.items():
        m = registry.get_model(topic, info["active_version"])
        print(f"      ✓ [{topic}] v{info['active_version']} — metrics: {m.train_metrics}")

    # ── 2. Generate Kafka stream ─────────────────────────────────────────────
    print("\n[2/7] Generating Kafka event streams...")
    from src.kafka_simulator import KafkaStreamSimulator

    sim = KafkaStreamSimulator(shadow_pct=0.10)
    topic_summary = sim.save_sample_topics("data/kafka_topics", messages_per_topic=500)
    print(f"      ✓ Sample topics saved:")
    for topic, info in topic_summary.items():
        print(f"        [{topic}] {info['total_messages']} msgs "
              f"({info['shadow_messages']} shadow)")

    # ── 3. Run streaming inference ────────────────────────────────────────────
    print("\n[3/7] Running streaming inference (production + shadow)...")
    from src.sagemaker_endpoint import SageMakerEndpoint
    from src.shadow_mode import ShadowModeFramework
    from src.grafana_metrics import GrafanaMetricsCollector

    endpoints = {}
    shadow_fwks = {}
    for topic in ["user-events", "fraud-signals", "demand-forecast"]:
        endpoints[topic] = SageMakerEndpoint(
            endpoint_name=f"{topic}-prod",
            registry=registry,
            topic=topic,
            min_instances=1,
            max_instances=10
        )
        shadow_fwks[topic] = ShadowModeFramework(
            topic=topic,
            min_comparisons=100      # lowered for demo; prod: 10,000
        )

    metrics_collector = GrafanaMetricsCollector("outputs/metrics")

    # Process 3,000 messages per topic
    total_inferences = 0
    latencies_by_topic = defaultdict(list)
    scores_by_topic    = defaultdict(list)

    for topic in ["user-events", "fraud-signals", "demand-forecast"]:
        batch = sim.generate_batch(n_messages=3000, topic=topic)
        ep    = endpoints[topic]
        sm    = shadow_fwks[topic]

        prod_msgs   = [m.to_dict() for m in batch if not m.is_shadow]
        shadow_msgs = [m.to_dict() for m in batch if m.is_shadow]

        # Production inference
        prod_results = ep.invoke_batch(prod_msgs)
        for r in prod_results:
            if r:
                metrics_collector.record_inference(r, topic, "production")
                latencies_by_topic[topic].append(r.latency_ms)
                if r.probability is not None:
                    scores_by_topic[topic].append(r.probability)
                total_inferences += 1

        # Shadow inference + comparison
        shadow_results = ep.invoke_batch(shadow_msgs)
        for prod_r, shadow_r in zip(prod_results[:len(shadow_results)], shadow_results):
            if prod_r and shadow_r:
                shadow_r.is_shadow = True
                sm.record(prod_r, shadow_r)

        ep_metrics = ep.get_metrics()
        metrics_collector.record_endpoint_metrics(ep_metrics.to_dict(), topic)
        print(f"      ✓ [{topic}] {len(prod_msgs)} prod + {len(shadow_msgs)} shadow inferences")
        print(f"        P50={ep_metrics.p50_latency_ms:.1f}ms "
              f"P99={ep_metrics.p99_latency_ms:.1f}ms")

    print(f"\n      Total inferences: {total_inferences:,}")

    # ── 4. Traffic spike simulation ───────────────────────────────────────────
    print("\n[4/7] Simulating 3x Black Friday traffic spike...")
    spike_profile   = sim.simulate_traffic_spike(
        baseline_rps=1000, spike_multiplier=3.0,
        spike_duration_s=60, ramp_up_s=15
    )
    scaling_timeline = metrics_collector.build_instance_scaling_timeline(
        spike_profile,
        scale_out_rps=800,
        scale_out_cooldown_s=90,
        min_inst=1,
        max_inst=10
    )

    peak_rps      = max(p["rps"] for p in spike_profile)
    peak_p99      = max(p["p99_latency_ms"] for p in spike_profile)
    scale_events  = [p for p in scaling_timeline if
                     p != scaling_timeline[0] and
                     p["instance_count"] != scaling_timeline[
                         max(0, scaling_timeline.index(p)-1)]["instance_count"]]
    max_instances = max(p["instance_count"] for p in scaling_timeline)

    print(f"      ✓ Peak RPS: {peak_rps:,}  (3x baseline)")
    print(f"      ✓ Peak P99 latency: {peak_p99:.1f}ms  (SLA: 85ms)")
    print(f"      ✓ Max instances: {max_instances}")
    print(f"      ✓ Scale-out events: {len(scale_events)}")

    with open("outputs/scaling_logs/spike_profile.json", "w") as f:
        json.dump(spike_profile, f, indent=2)
    with open("outputs/scaling_logs/scaling_timeline.json", "w") as f:
        json.dump(scaling_timeline, f, indent=2)

    # ── 5. Shadow mode reports ────────────────────────────────────────────────
    print("\n[5/7] Generating shadow mode reports...")
    shadow_reports = []
    for topic, sm in shadow_fwks.items():
        sm.print_report()
        path   = sm.save_report("outputs/shadow_mode")
        report = sm.generate_report()
        if report:
            shadow_reports.append(report.to_dict())

    # ── 6. Save metrics + reports ─────────────────────────────────────────────
    print("\n[6/7] Saving metrics and reports...")
    metrics_collector.save_all_series()

    summary = metrics_collector.summary()
    latency_vals = []
    for vals in latencies_by_topic.values():
        latency_vals.extend(vals)

    import numpy as np
    if latency_vals:
        summary["p99_latency_ms"]  = round(float(np.percentile(latency_vals, 99)), 2)
        summary["p95_latency_ms"]  = round(float(np.percentile(latency_vals, 95)), 2)
        summary["p50_latency_ms"]  = round(float(np.percentile(latency_vals, 50)), 2)

    full_report = {
        "pipeline_run":     time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_training":   {topic: registry.get_model(topic, "v1.0").train_metrics
                             for topic in ["user-events", "fraud-signals", "demand-forecast"]},
        "inference_summary": {
            "total_inferences": total_inferences,
            "latency_stats":    summary,
        },
        "spike_summary": {
            "peak_rps":       peak_rps,
            "peak_p99_ms":    peak_p99,
            "max_instances":  max_instances,
            "scale_events":   len(scale_events),
        },
        "shadow_reports":   shadow_reports,
    }
    with open("outputs/reports/pipeline_report.json", "w") as f:
        json.dump(full_report, f, indent=2, default=str)
    print("      ✓ Reports saved → outputs/reports/pipeline_report.json")

    # ── 7. Visualizations ─────────────────────────────────────────────────────
    print("\n[7/7] Generating proof visualizations...")
    from src.visualization import (
        plot_traffic_spike,
        plot_autoscaling_timeline,
        plot_latency_percentiles,
        plot_shadow_mode_comparison,
        plot_prediction_scores,
        plot_grafana_dashboard,
    )

    p1 = plot_traffic_spike(spike_profile)
    p2 = plot_autoscaling_timeline(scaling_timeline)
    p3 = plot_latency_percentiles(latencies_by_topic)
    p4 = plot_shadow_mode_comparison(shadow_reports) if shadow_reports else None
    p5 = plot_prediction_scores(scores_by_topic)
    p6 = plot_grafana_dashboard(
        spike_profile, scaling_timeline, summary, shadow_reports
    )

    print(f"\n  ✓ Proof plots saved:")
    for p in [p1, p2, p3, p4, p5, p6]:
        if p:
            print(f"    → {p}")

    # ── Final summary ──────────────────────────────────────────────────────────
    import numpy as np
    all_lats = []
    for v in latencies_by_topic.values():
        all_lats.extend(v)
    p99 = float(np.percentile(all_lats, 99)) if all_lats else 0

    print("\n" + "="*70)
    print("  PIPELINE COMPLETE — RESULTS SUMMARY")
    print("="*70)
    print(f"  Models trained      : 3 (Purchase, Fraud, Demand)")
    print(f"  Training time       : {train_time:.2f}s")
    print(f"  Total inferences    : {total_inferences:,}")
    print(f"  P99 latency         : {p99:.1f}ms  (SLA: 85ms {'✓' if p99<=85 else '✗'})")
    print(f"\n  Traffic Spike:")
    print(f"    Peak RPS          : {peak_rps:,}  (3x baseline)")
    print(f"    Peak P99 latency  : {peak_p99:.1f}ms")
    print(f"    Max instances     : {max_instances}")
    print(f"    Scale-out events  : {len(scale_events)}")
    print(f"\n  Shadow Mode:")
    for r in shadow_reports:
        decision = "✓ PROMOTE" if r["promote_recommended"] else "✗ HOLD"
        print(f"    [{r['topic']}] agree={r['agreement_rate']:.3f}  {decision}")
    print(f"\n  Outputs in: outputs/")
    print(f"    ├── plots/          (6 proof visualizations)")
    print(f"    ├── reports/        (pipeline JSON report)")
    print(f"    ├── shadow_mode/    (per-topic shadow reports)")
    print(f"    ├── scaling_logs/   (spike + scaling timelines)")
    print(f"    └── metrics/        (Grafana time-series data)")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
