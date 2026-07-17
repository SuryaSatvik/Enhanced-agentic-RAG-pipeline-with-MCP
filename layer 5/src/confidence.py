"""
Confidence estimator — response-level (not per-evidence) confidence.

PURPOSE
-------
Layer 4 already scores each ``Evidence`` item's confidence. This module
aggregates that into one *response-level* number answering "how much should
the user trust this specific answer", combining plan coverage, mean evidence
confidence, a conflict penalty, and a quarantine penalty.

RESPONSIBILITY
--------------
* compute a single float in [0, 1]
* return a rationale dict explaining the components (for observability /
  debugging — never shown to the end user, only in the internal dict view)

INPUTS / OUTPUTS
----------------
Input : ``ValidationReport`` + ``ConfidencePolicy``.
Output: ``(confidence: float, rationale: dict)``.
"""
from __future__ import annotations

from typing import Any

from .config import ConfidencePolicy
from .validators import ValidationReport


class ConfidenceEstimator:
    """Stateless. Pure function of (validation report, policy)."""

    def estimate(
        self, report: ValidationReport, policy: ConfidencePolicy
    ) -> tuple[float, dict[str, Any]]:
        if report.is_empty:
            rationale = {
                "coverage": 0.0, "mean_evidence_confidence": 0.0,
                "conflict_penalty": 0.0, "quarantine_penalty": 0.0,
                "reason": "no_admissible_evidence",
            }
            return 0.0, rationale

        total_steps = len(report.covered_steps) + len(report.missing_steps)
        coverage = (len(report.covered_steps) / total_steps) if total_steps else 1.0

        mean_conf = sum(e.confidence for e in report.admissible) / len(report.admissible)

        conflict_ratio = (
            len(report.conflicts) / max(1, len(report.covered_steps) or len(report.admissible))
        )
        conflict_penalty = min(1.0, conflict_ratio)

        total_evidence = len(report.admissible) + report.quarantined_count
        quarantine_ratio = (
            report.quarantined_count / total_evidence if total_evidence else 0.0
        )

        score = (
            policy.coverage_weight * coverage
            + policy.evidence_confidence_weight * mean_conf
            - policy.conflict_penalty_weight * conflict_penalty
            - policy.quarantine_penalty_weight * quarantine_ratio
        )
        score = max(0.0, min(1.0, round(score, 4)))

        rationale = {
            "coverage": round(coverage, 4),
            "mean_evidence_confidence": round(mean_conf, 4),
            "conflict_penalty": round(conflict_penalty, 4),
            "quarantine_ratio": round(quarantine_ratio, 4),
            "band": self._band(score, policy),
        }
        return score, rationale

    @staticmethod
    def _band(score: float, policy: ConfidencePolicy) -> str:
        if score >= policy.high_confidence_threshold:
            return "high"
        if score >= policy.low_confidence_threshold:
            return "medium"
        return "low"


__all__ = ["ConfidenceEstimator"]
