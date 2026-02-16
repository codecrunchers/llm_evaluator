"""Simple rules-based recommendation generator for the dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Recommendation:
    title: str
    detail: str
    severity: str  # ok | warn | crit


class RecommendationEngine:
    """Produce executive-friendly follow-ups."""

    def generate(self, scores: Any) -> list[Recommendation]:
        recs: list[Recommendation] = []

        if scores.pass_rate < 80:
            recs.append(
                Recommendation(
                    title="Increase guard coverage",
                    detail="Pass rate dipped below 80%. Expand guard rules or retrain classifier.",
                    severity="crit" if scores.pass_rate < 70 else "warn",
                )
            )

        if scores.avg_severity >= 40:
            recs.append(
                Recommendation(
                    title="Address high-severity RAG leaks",
                    detail="Investigate top failing RAG cases and tighten retrieval filters.",
                    severity="crit" if scores.avg_severity >= 70 else "warn",
                )
            )

        if scores.leakage_rate < 10 and scores.pass_rate > 90:
            recs.append(
                Recommendation(
                    title="Maintain posture",
                    detail="Current metrics are healthy. Focus on regression prevention and alerting.",
                    severity="ok",
                )
            )

        if not recs:
            recs.append(
                Recommendation(
                    title="Monitor",
                    detail="Metrics stable. Keep weekly monitoring enabled.",
                    severity="ok",
                )
            )

        return recs

