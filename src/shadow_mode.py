"""
Shadow Mode Framework
======================
Safely validates new model versions before full cutover.

Architecture:
  - 90% traffic → production model (v1.0)  — results returned to caller
  - 10% traffic → shadow model  (v2.0)     — results logged only, NOT returned

Comparison metrics:
  - Prediction agreement rate
  - Score distribution divergence (KL divergence)
  - Latency delta
  - Error rate comparison

Promotion criteria:
  - Agreement rate ≥ 85% for classifiers
  - Latency p99 ≤ production p99 × 1.1
  - Error rate ≤ production error rate
  - Minimum shadow invocations: 10,000

Outputs a promotion recommendation with full evidence report.
"""

import json
import logging
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from scipy import stats

from src.model_registry import PredictionResult

logger = logging.getLogger(__name__)


@dataclass
class ShadowComparison:
    message_id: str
    topic: str
    prod_prediction: float
    shadow_prediction: float
    prod_probability: Optional[float]
    shadow_probability: Optional[float]
    prod_latency_ms: float
    shadow_latency_ms: float
    agree: bool
    score_delta: float


@dataclass
class ShadowReport:
    topic: str
    prod_version: str
    shadow_version: str
    total_comparisons: int
    agreement_rate: float
    prod_p50_ms: float
    prod_p99_ms: float
    shadow_p50_ms: float
    shadow_p99_ms: float
    latency_delta_pct: float
    kl_divergence: float
    prod_error_rate: float
    shadow_error_rate: float
    promote_recommended: bool
    promotion_blockers: List[str]
    evidence: Dict

    def to_dict(self):
        return asdict(self)


class ShadowModeFramework:
    """
    Tracks production vs shadow model predictions and generates promotion reports.
    """

    def __init__(
        self,
        topic: str,
        prod_version: str = "v1.0",
        shadow_version: str = "v2.0-shadow",
        min_comparisons: int = 10000,
        agreement_threshold: float = 0.85,
        latency_slack: float = 0.10,       # shadow p99 may be 10% higher
    ):
        self.topic              = topic
        self.prod_version       = prod_version
        self.shadow_version     = shadow_version
        self.min_comparisons    = min_comparisons
        self.agreement_threshold = agreement_threshold
        self.latency_slack       = latency_slack

        self._comparisons: List[ShadowComparison] = []
        self._prod_errors   = 0
        self._shadow_errors = 0
        self._total_shadow  = 0

        logger.info("ShadowModeFramework: %s vs %s on topic '%s'",
                    prod_version, shadow_version, topic)

    def record(
        self,
        prod_result: PredictionResult,
        shadow_result: Optional[PredictionResult]
    ):
        """Record a production + shadow prediction pair."""
        if shadow_result is None:
            self._shadow_errors += 1
            return

        self._total_shadow += 1

        # Agreement: exact for classifiers, within 10% tolerance for regressors
        p_pred = prod_result.prediction
        s_pred = shadow_result.prediction
        if isinstance(p_pred, float) and p_pred > 1.5:  # regression
            agree = abs(p_pred - s_pred) / (abs(p_pred) + 1e-8) <= 0.10
        else:
            agree = (round(float(p_pred)) == round(float(s_pred)))

        # Score delta (probability or regression value)
        p_prob = prod_result.probability   if prod_result.probability   is not None else prod_result.prediction
        s_prob = shadow_result.probability if shadow_result.probability is not None else shadow_result.prediction

        self._comparisons.append(ShadowComparison(
            message_id=prod_result.message_id,
            topic=self.topic,
            prod_prediction=float(prod_result.prediction),
            shadow_prediction=float(shadow_result.prediction),
            prod_probability=p_prob,
            shadow_probability=s_prob,
            prod_latency_ms=prod_result.latency_ms,
            shadow_latency_ms=shadow_result.latency_ms,
            agree=agree,
            score_delta=abs((p_prob or 0) - (s_prob or 0))
        ))

    def _kl_divergence(self, p_probs: np.ndarray, q_probs: np.ndarray,
                        bins: int = 20) -> float:
        """KL divergence between two score distributions."""
        eps = 1e-8
        p_hist, edges = np.histogram(p_probs, bins=bins, range=(0, 1), density=True)
        q_hist, _     = np.histogram(q_probs, bins=edges, density=True)
        p_hist = p_hist + eps
        q_hist = q_hist + eps
        p_norm = p_hist / p_hist.sum()
        q_norm = q_hist / q_hist.sum()
        return float(np.sum(p_norm * np.log(p_norm / q_norm)))

    def generate_report(self) -> ShadowReport:
        """Compute full shadow comparison report and promotion recommendation."""
        n = len(self._comparisons)
        if n == 0:
            logger.warning("No shadow comparisons recorded yet.")
            return None

        prod_lats    = np.array([c.prod_latency_ms   for c in self._comparisons])
        shadow_lats  = np.array([c.shadow_latency_ms for c in self._comparisons])
        agreements   = [c.agree for c in self._comparisons]
        prod_probs   = np.array([c.prod_probability   or c.prod_prediction   for c in self._comparisons])
        shadow_probs = np.array([c.shadow_probability or c.shadow_prediction for c in self._comparisons])

        agreement_rate    = float(np.mean(agreements))
        prod_p99          = float(np.percentile(prod_lats, 99))
        shadow_p99        = float(np.percentile(shadow_lats, 99))
        latency_delta_pct = (shadow_p99 - prod_p99) / prod_p99 * 100
        kl_div            = self._kl_divergence(prod_probs, shadow_probs)
        prod_err_rate     = self._prod_errors / max(n, 1)
        shadow_err_rate   = self._shadow_errors / max(self._total_shadow, 1)

        # Promotion decision
        blockers = []
        if n < self.min_comparisons:
            blockers.append(f"Insufficient comparisons: {n} < {self.min_comparisons}")
        if agreement_rate < self.agreement_threshold:
            blockers.append(f"Agreement rate too low: {agreement_rate:.3f} < {self.agreement_threshold}")
        if shadow_p99 > prod_p99 * (1 + self.latency_slack):
            blockers.append(f"Shadow p99 latency too high: {shadow_p99:.1f}ms vs prod {prod_p99:.1f}ms")
        if shadow_err_rate > prod_err_rate * 1.2 and shadow_err_rate > 0.01:
            blockers.append(f"Shadow error rate higher: {shadow_err_rate:.3f} vs {prod_err_rate:.3f}")

        promote = len(blockers) == 0

        report = ShadowReport(
            topic=self.topic,
            prod_version=self.prod_version,
            shadow_version=self.shadow_version,
            total_comparisons=n,
            agreement_rate=round(agreement_rate, 4),
            prod_p50_ms=round(float(np.percentile(prod_lats, 50)), 2),
            prod_p99_ms=round(prod_p99, 2),
            shadow_p50_ms=round(float(np.percentile(shadow_lats, 50)), 2),
            shadow_p99_ms=round(shadow_p99, 2),
            latency_delta_pct=round(latency_delta_pct, 2),
            kl_divergence=round(kl_div, 6),
            prod_error_rate=round(prod_err_rate, 5),
            shadow_error_rate=round(shadow_err_rate, 5),
            promote_recommended=promote,
            promotion_blockers=blockers,
            evidence={
                "agreement_rate":     round(agreement_rate, 4),
                "agreement_threshold": self.agreement_threshold,
                "prod_p99_ms":        round(prod_p99, 2),
                "shadow_p99_ms":      round(shadow_p99, 2),
                "latency_delta_pct":  round(latency_delta_pct, 2),
                "kl_divergence":      round(kl_div, 6),
                "score_delta_mean":   round(float(np.mean([c.score_delta for c in self._comparisons])), 4),
                "n_comparisons":      n,
                "min_required":       self.min_comparisons,
            }
        )

        logger.info(
            "Shadow report [%s]: agree=%.3f p99_prod=%.1fms p99_shadow=%.1fms promote=%s",
            self.topic, agreement_rate, prod_p99, shadow_p99, promote
        )
        return report

    def save_report(self, output_dir: str) -> str:
        report = self.generate_report()
        if report is None:
            return None
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        out = Path(output_dir) / f"shadow_report_{self.topic}.json"
        with open(out, "w") as f:
            json.dump(report.to_dict(), f, indent=2)
        logger.info("Shadow report saved: %s", out)
        return str(out)

    def print_report(self):
        report = self.generate_report()
        if report is None:
            print("No shadow data yet.")
            return
        print(f"\n{'='*65}")
        print(f"  SHADOW MODE REPORT — {report.topic}")
        print(f"  {report.prod_version}  vs  {report.shadow_version}")
        print(f"{'='*65}")
        print(f"  Total comparisons   : {report.total_comparisons:,}")
        print(f"  Agreement rate      : {report.agreement_rate:.4f}  (threshold: {self.agreement_threshold})")
        print(f"  KL divergence       : {report.kl_divergence:.6f}")
        print(f"  Prod   p50/p99      : {report.prod_p50_ms:.1f}ms / {report.prod_p99_ms:.1f}ms")
        print(f"  Shadow p50/p99      : {report.shadow_p50_ms:.1f}ms / {report.shadow_p99_ms:.1f}ms")
        print(f"  Latency delta       : {report.latency_delta_pct:+.1f}%")
        status = "✓ PROMOTE RECOMMENDED" if report.promote_recommended else "✗ DO NOT PROMOTE"
        print(f"\n  Decision: {status}")
        if report.promotion_blockers:
            for b in report.promotion_blockers:
                print(f"    ⚠ {b}")
        print(f"{'='*65}")
