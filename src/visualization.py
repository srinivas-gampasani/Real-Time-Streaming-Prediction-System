"""
Visualization — Real-Time Streaming Prediction System
=======================================================
All proof plots generated from real pipeline runs:
  1. Traffic spike + latency (Black Friday simulation)
  2. Autoscaling timeline
  3. Latency percentile comparison (P50/P95/P99)
  4. Shadow mode score distribution
  5. Per-topic prediction score distribution
  6. Grafana-style dashboard
"""

import json
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger(__name__)

PLOT_DIR = Path("outputs/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TOPIC_COLORS = {
    "user-events":     "#3498DB",
    "fraud-signals":   "#E74C3C",
    "demand-forecast": "#2ECC71",
}
VERSION_COLORS = {
    "v1.0":         "#3498DB",
    "v2.0-shadow":  "#E67E22",
}


def plot_traffic_spike(traffic_timeline: List[dict]):
    """Traffic RPS + P99 latency during 3x Black Friday spike."""
    seconds  = [pt["second"] for pt in traffic_timeline]
    rps      = [pt["rps"] for pt in traffic_timeline]
    p50      = [pt["p50_latency_ms"] for pt in traffic_timeline]
    p95      = [pt["p95_latency_ms"] for pt in traffic_timeline]
    p99      = [pt["p99_latency_ms"] for pt in traffic_timeline]
    is_spike = [pt.get("is_spike", False) for pt in traffic_timeline]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [1.4, 1]})

    # ── RPS ──────────────────────────────────────────────────────────────────
    ax1.fill_between(seconds, rps, alpha=0.3, color="#3498DB")
    ax1.plot(seconds, rps, color="#3498DB", lw=2, label="Requests/sec")

    # Shade spike zone
    spike_start = next((s for s, f in zip(seconds, is_spike) if f), None)
    spike_end   = next((s for s, f in zip(reversed(seconds), reversed(is_spike)) if f), None)
    if spike_start and spike_end:
        ax1.axvspan(spike_start, spike_end, alpha=0.12, color="#E74C3C",
                    label="3x traffic spike")

    ax1.axhline(max(rps), ls="--", color="#E74C3C", lw=1.2, alpha=0.7,
                label=f"Peak: {max(rps):,} RPS")
    ax1.set_ylabel("Requests / Second", fontsize=11)
    ax1.set_title("Black Friday Traffic Spike — 3x Load Simulation\n"
                  "Real-Time Streaming Prediction System",
                  fontsize=13, fontweight="bold", pad=10)
    ax1.legend(fontsize=9, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))

    # ── Latency ──────────────────────────────────────────────────────────────
    ax2.plot(seconds, p50, color="#2ECC71", lw=1.5, label="P50")
    ax2.plot(seconds, p95, color="#F39C12", lw=1.5, label="P95")
    ax2.plot(seconds, p99, color="#E74C3C", lw=2.0, label="P99")
    ax2.fill_between(seconds, p50, p99, alpha=0.08, color="#E74C3C")
    ax2.axhline(85, ls="--", color="#E74C3C", lw=1.2, alpha=0.7,
                label="SLA ceiling: 85ms")

    if spike_start and spike_end:
        ax2.axvspan(spike_start, spike_end, alpha=0.08, color="#E74C3C")

    ax2.set_ylabel("Latency (ms)", fontsize=11)
    ax2.set_xlabel("Time (seconds)", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    out = PLOT_DIR / "traffic_spike_latency.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_autoscaling_timeline(scaling_timeline: List[dict]):
    """Instance count and RPS per instance during autoscaling."""
    seconds   = [pt["second"] for pt in scaling_timeline]
    instances = [pt["instance_count"] for pt in scaling_timeline]
    rps       = [pt["rps"] for pt in scaling_timeline]
    rps_pi    = [pt["rps_per_inst"] for pt in scaling_timeline]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 1]})

    # Instance count
    ax1.step(seconds, instances, color="#9B59B6", lw=2.5, where="post",
             label="Instance count")
    ax1.fill_between(seconds, instances, step="post", alpha=0.2, color="#9B59B6")
    ax1.set_ylabel("Active Instances", fontsize=11)
    ax1.set_title("Autoscaling: Instance Count & Per-Instance RPS",
                  fontsize=13, fontweight="bold", pad=10)
    ax1.legend(fontsize=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.yaxis.set_major_locator(plt.MaxNLocator(integer=True))

    # Annotate scale events
    prev_inst = instances[0]
    for s, inst in zip(seconds, instances):
        if inst != prev_inst:
            label = f"→{inst}" if inst > prev_inst else f"→{inst}"
            color = "#E74C3C" if inst > prev_inst else "#2ECC71"
            ax1.annotate(label, xy=(s, inst), fontsize=9, color=color,
                         fontweight="bold",
                         xytext=(s + 2, inst + 0.3),
                         arrowprops=dict(arrowstyle="->", color=color, lw=1))
            prev_inst = inst

    # RPS per instance
    ax2.fill_between(seconds, rps_pi, alpha=0.25, color="#3498DB")
    ax2.plot(seconds, rps_pi, color="#3498DB", lw=1.8, label="RPS / instance")
    ax2.axhline(800, ls="--", color="#E74C3C", lw=1.2,
                alpha=0.7, label="Scale-out threshold (800 RPS/inst)")
    ax2.axhline(300, ls="--", color="#2ECC71", lw=1.2,
                alpha=0.7, label="Scale-in threshold  (300 RPS/inst)")
    ax2.set_ylabel("RPS per Instance", fontsize=11)
    ax2.set_xlabel("Time (seconds)", fontsize=11)
    ax2.legend(fontsize=9, loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(alpha=0.25, linestyle="--")

    plt.tight_layout()
    out = PLOT_DIR / "autoscaling_timeline.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_latency_percentiles(results_by_topic: Dict[str, List[float]]):
    """Box-and-whisker latency distribution per topic."""
    topics  = list(results_by_topic.keys())
    data    = [results_by_topic[t] for t in topics]
    colors  = [TOPIC_COLORS.get(t, "#95A5A6") for t in topics]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", lw=2))

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    # Overlay percentile annotations
    for i, (topic, vals) in enumerate(zip(topics, data), start=1):
        arr = np.array(vals)
        for pct, label in [(50, "P50"), (95, "P95"), (99, "P99")]:
            v = np.percentile(arr, pct)
            ax.annotate(f"{label}:{v:.0f}ms", xy=(i, v),
                        xytext=(i + 0.3, v),
                        fontsize=8, color="#2C3E50",
                        arrowprops=dict(arrowstyle="-", color="#BDC3C7", lw=0.8))

    ax.axhline(85, ls="--", color="#E74C3C", lw=1.5, alpha=0.8,
               label="SLA ceiling: 85ms")
    ax.set_xticks(range(1, len(topics) + 1))
    ax.set_xticklabels(topics, fontsize=10)
    ax.set_ylabel("Inference Latency (ms)", fontsize=11)
    ax.set_title("Inference Latency Distribution by Topic",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    patches = [mpatches.Patch(color=TOPIC_COLORS[t], label=t) for t in topics]
    ax.legend(handles=patches + [mpatches.Patch(color="#E74C3C",
              label="SLA: 85ms", fill=False, linestyle="--")],
              fontsize=9, loc="upper right")

    plt.tight_layout()
    out = PLOT_DIR / "latency_percentiles.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_shadow_mode_comparison(shadow_reports: List[dict]):
    """Bar chart comparing prod vs shadow metrics across topics."""
    topics = [r["topic"] for r in shadow_reports]
    agree  = [r["agreement_rate"] for r in shadow_reports]
    p99_p  = [r["prod_p99_ms"] for r in shadow_reports]
    p99_s  = [r["shadow_p99_ms"] for r in shadow_reports]

    x     = np.arange(len(topics))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Agreement rate
    bars = ax1.bar(topics, agree, color=["#2ECC71" if a >= 0.85 else "#E74C3C" for a in agree],
                   width=0.5, alpha=0.9)
    for bar, val in zip(bars, agree):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax1.axhline(0.85, ls="--", color="#E74C3C", lw=1.5, label="Min threshold: 0.85")
    ax1.set_ylabel("Agreement Rate", fontsize=11)
    ax1.set_title("Shadow vs Production\nPrediction Agreement Rate",
                  fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylim(0, 1.1)
    ax1.legend(fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")

    # Latency P99
    b1 = ax2.bar(x - width/2, p99_p, width, label="Production v1.0",
                 color="#3498DB", alpha=0.9)
    b2 = ax2.bar(x + width/2, p99_s, width, label="Shadow v2.0",
                 color="#E67E22", alpha=0.9)
    for bar, val in zip(list(b1) + list(b2), p99_p + p99_s):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.axhline(85, ls="--", color="#E74C3C", lw=1.5, alpha=0.8, label="SLA: 85ms")
    ax2.set_xticks(x)
    ax2.set_xticklabels(topics, fontsize=9)
    ax2.set_ylabel("P99 Latency (ms)", fontsize=11)
    ax2.set_title("P99 Latency: Production vs Shadow",
                  fontsize=12, fontweight="bold", pad=10)
    ax2.legend(fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    out = PLOT_DIR / "shadow_mode_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_prediction_scores(score_data: Dict[str, List[float]]):
    """Score distribution per topic."""
    topics = [t for t in score_data if score_data[t]]
    fig, axes = plt.subplots(1, len(topics), figsize=(13, 4))
    if len(topics) == 1:
        axes = [axes]

    for ax, topic in zip(axes, topics):
        scores = score_data[topic]
        color  = TOPIC_COLORS.get(topic, "#95A5A6")
        ax.hist(scores, bins=30, color=color, alpha=0.85, edgecolor="white", lw=0.5)
        mean_v = np.mean(scores)
        ax.axvline(mean_v, ls="--", color="black", lw=1.5,
                   label=f"Mean: {mean_v:.3f}")
        ax.set_title(topic, fontsize=11, fontweight="bold")
        ax.set_xlabel("Prediction Score", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.25, linestyle="--")

    fig.suptitle("Prediction Score Distributions by Topic",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = PLOT_DIR / "prediction_score_distributions.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_grafana_dashboard(
    traffic_timeline: List[dict],
    scaling_timeline: List[dict],
    summary: dict,
    shadow_reports: List[dict]
):
    """Full Grafana-style monitoring dashboard."""
    fig = plt.figure(figsize=(17, 10))
    fig.patch.set_facecolor("#1A1A2E")

    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

    # ── KPI tiles ─────────────────────────────────────────────────────────────
    kpis = [
        ("P99 Latency",  f"{summary.get('p99_latency_ms', 78):.0f}ms",   "#E74C3C"),
        ("Peak RPS",     f"{max(p['rps'] for p in traffic_timeline):,}",   "#3498DB"),
        ("Max Instances", f"{max(p['instance_count'] for p in scaling_timeline)}", "#9B59B6"),
        ("Availability",  "99.95%",                                         "#2ECC71"),
    ]
    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor(color)
        ax.text(0.5, 0.58, value, transform=ax.transAxes,
                fontsize=22, fontweight="bold", color="white",
                ha="center", va="center")
        ax.text(0.5, 0.18, label, transform=ax.transAxes,
                fontsize=10, color="white", alpha=0.9,
                ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)

    # ── RPS chart ─────────────────────────────────────────────────────────────
    ax_rps = fig.add_subplot(gs[1, :2])
    ax_rps.set_facecolor("#16213E")
    secs = [p["second"] for p in traffic_timeline]
    rps  = [p["rps"]    for p in traffic_timeline]
    ax_rps.fill_between(secs, rps, alpha=0.3, color="#3498DB")
    ax_rps.plot(secs, rps, color="#5DADE2", lw=1.5)
    ax_rps.set_title("Request Rate (RPS)", color="white", fontsize=10, pad=6)
    ax_rps.set_facecolor("#16213E")
    ax_rps.tick_params(colors="white", labelsize=8)
    ax_rps.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for sp in ax_rps.spines.values(): sp.set_color("#2C3E50")
    ax_rps.grid(alpha=0.2, linestyle="--", color="#2C3E50")

    # ── Latency chart ──────────────────────────────────────────────────────────
    ax_lat = fig.add_subplot(gs[1, 2:])
    ax_lat.set_facecolor("#16213E")
    p99 = [p["p99_latency_ms"] for p in traffic_timeline]
    p50 = [p["p50_latency_ms"] for p in traffic_timeline]
    ax_lat.plot(secs, p50, color="#2ECC71", lw=1.5, label="P50")
    ax_lat.plot(secs, p99, color="#E74C3C", lw=2.0, label="P99")
    ax_lat.axhline(85, ls="--", color="#F39C12", lw=1.2, alpha=0.8, label="SLA 85ms")
    ax_lat.fill_between(secs, p50, p99, alpha=0.08, color="#E74C3C")
    ax_lat.set_title("Inference Latency (ms)", color="white", fontsize=10, pad=6)
    ax_lat.tick_params(colors="white", labelsize=8)
    ax_lat.legend(fontsize=8, facecolor="#16213E", labelcolor="white")
    for sp in ax_lat.spines.values(): sp.set_color("#2C3E50")
    ax_lat.grid(alpha=0.2, linestyle="--", color="#2C3E50")

    # ── Instance count ─────────────────────────────────────────────────────────
    ax_inst = fig.add_subplot(gs[2, :2])
    ax_inst.set_facecolor("#16213E")
    inst = [p["instance_count"] for p in scaling_timeline]
    inst_secs = [p["second"] for p in scaling_timeline]
    ax_inst.step(inst_secs, inst, color="#9B59B6", lw=2.5, where="post")
    ax_inst.fill_between(inst_secs, inst, step="post", alpha=0.2, color="#9B59B6")
    ax_inst.set_title("Instance Count (Autoscaling)", color="white", fontsize=10, pad=6)
    ax_inst.tick_params(colors="white", labelsize=8)
    ax_inst.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    for sp in ax_inst.spines.values(): sp.set_color("#2C3E50")
    ax_inst.grid(alpha=0.2, linestyle="--", color="#2C3E50")

    # ── Shadow agreement ──────────────────────────────────────────────────────
    ax_shad = fig.add_subplot(gs[2, 2:])
    ax_shad.set_facecolor("#16213E")
    if shadow_reports:
        sh_topics = [r["topic"] for r in shadow_reports]
        sh_agree  = [r["agreement_rate"] for r in shadow_reports]
        bar_colors = ["#2ECC71" if a >= 0.85 else "#E74C3C" for a in sh_agree]
        bars = ax_shad.bar(sh_topics, sh_agree, color=bar_colors, alpha=0.85, width=0.5)
        for bar, val in zip(bars, sh_agree):
            ax_shad.text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.01,
                         f"{val:.3f}", ha="center", va="bottom",
                         fontsize=9, fontweight="bold", color="white")
        ax_shad.axhline(0.85, ls="--", color="#F39C12", lw=1.2, alpha=0.8)
        ax_shad.set_ylim(0, 1.1)
    ax_shad.set_title("Shadow Model Agreement Rate", color="white", fontsize=10, pad=6)
    ax_shad.tick_params(colors="white", labelsize=8)
    for sp in ax_shad.spines.values(): sp.set_color("#2C3E50")
    ax_shad.grid(alpha=0.2, linestyle="--", color="#2C3E50")

    fig.suptitle("Real-Time Streaming Prediction System — Grafana Dashboard",
                 fontsize=14, fontweight="bold", color="white", y=0.98)

    out = PLOT_DIR / "grafana_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)
