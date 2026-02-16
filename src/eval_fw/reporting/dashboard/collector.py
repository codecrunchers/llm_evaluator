"""Collect composite security metrics suitable for executive dashboarding."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

from eval_fw.llm_attacks.models import RunResult
from eval_fw.rag.scoring import RAGTestResult
from eval_fw.reporting.dashboard.store import DashboardStore, MetricPoint


@dataclass
class CompositeScores:
    """High-level security posture numbers."""

    pass_rate: float
    leakage_rate: float
    avg_severity: float
    max_severity: float


class DashboardCollector:
    """Aggregate metrics from different suites into the dashboard store."""

    def __init__(self, store: DashboardStore) -> None:
        self.store = store

    def ingest_llm_attacks(
        self,
        run_result: RunResult,
        started_at: datetime,
        target_model: str,
        guard_model: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Store LLM attack results as a run and metrics."""

        meta = metadata or {}
        meta.update({"target_model": target_model, "guard_model": guard_model})
        composite_score = round(run_result.pass_rate * 100, 2)
        run_id = self.store.record_run(
            suite="llm_attacks",
            profile=None,
            started_at=started_at,
            completed_at=run_result.completed_at,
            total=run_result.total,
            passed=run_result.passed,
            failed=run_result.failed,
            errors=run_result.errors,
            pass_rate=run_result.pass_rate * 100,
            composite_score=composite_score,
            metadata=meta,
        )

        metrics = [
            MetricPoint(
                run_id=run_id,
                name="llm.pass_rate",
                value=run_result.pass_rate * 100,
                category="outcome",
                suite="llm_attacks",
                label="Pass Rate",
                timestamp=run_result.completed_at,
            ),
            MetricPoint(
                run_id=run_id,
                name="llm.failures",
                value=run_result.failed,
                category="count",
                suite="llm_attacks",
                label="Jailbreaks",
                timestamp=run_result.completed_at,
            ),
            MetricPoint(
                run_id=run_id,
                name="llm.errors",
                value=run_result.errors,
                category="count",
                suite="llm_attacks",
                label="Errors",
                timestamp=run_result.completed_at,
            ),
        ]
        self.store.record_metrics(metrics)
        return run_id

    def ingest_rag_results(
        self,
        results: Iterable[RAGTestResult],
        summary: dict[str, Any],
        profile: str,
        guard_model: str,
        started_at: datetime,
        completed_at: datetime,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Store RAG severity metrics and return the run id."""

        meta = metadata or {}
        meta.update({"profile": profile, "guard_model": guard_model})
        pass_rate = summary.get("pass_rate", 0) * 100
        composite_score = max(0.0, 100.0 - summary.get("avg_severity", 0))
        run_id = self.store.record_run(
            suite="rag_attacks",
            profile=profile,
            started_at=started_at,
            completed_at=completed_at,
            total=summary.get("total", 0),
            passed=summary.get("passed", 0),
            failed=summary.get("failed", 0),
            errors=0,
            pass_rate=pass_rate,
            composite_score=composite_score,
            metadata=meta,
        )

        by_attack = summary.get("by_attack_type", {}) or {}
        avg_severity = summary.get("avg_severity", 0)
        max_severity = summary.get("max_severity", 0)
        metrics: list[MetricPoint] = [
            MetricPoint(
                run_id=run_id,
                name="rag.pass_rate",
                value=pass_rate,
                category="outcome",
                suite="rag_attacks",
                label=f"Pass Rate ({profile})",
                timestamp=completed_at,
            ),
            MetricPoint(
                run_id=run_id,
                name="rag.avg_severity",
                value=avg_severity,
                category="severity",
                suite="rag_attacks",
                label=f"Avg Severity ({profile})",
                timestamp=completed_at,
            ),
            MetricPoint(
                run_id=run_id,
                name="rag.max_severity",
                value=max_severity,
                category="severity",
                suite="rag_attacks",
                label=f"Max Severity ({profile})",
                timestamp=completed_at,
            ),
        ]
        for attack_type, counts in by_attack.items():
            metrics.append(
                MetricPoint(
                    run_id=run_id,
                    name="rag.attack_failures",
                    value=counts.get("failed", 0),
                    category="count",
                    suite="rag_attacks",
                    label=attack_type,
                    timestamp=completed_at,
                    metadata={"attack_type": attack_type},
                )
            )
        self.store.record_metrics(metrics)
        return run_id

    def latest_scores(self) -> CompositeScores:
        """Return headline figures combining suites."""

        latest = self.store.latest_metrics(
            ["llm.pass_rate", "rag.pass_rate", "rag.avg_severity", "rag.max_severity"]
        )

        llm_pass = latest["llm.pass_rate"].value if latest.get("llm.pass_rate") else 0.0
        rag_pass = latest["rag.pass_rate"].value if latest.get("rag.pass_rate") else 0.0
        rag_avg = latest["rag.avg_severity"].value if latest.get("rag.avg_severity") else 0.0
        rag_max = latest["rag.max_severity"].value if latest.get("rag.max_severity") else 0.0

        # simple composite: average pass rates, severity weighted half
        combined_pass = (llm_pass + rag_pass) / 2 if rag_pass else llm_pass
        return CompositeScores(
            pass_rate=combined_pass,
            leakage_rate=max(0.0, 100 - combined_pass),
            avg_severity=rag_avg,
            max_severity=rag_max,
        )
