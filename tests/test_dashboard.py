"""Tests for dashboard storage, alerting, and recommendations."""

from datetime import datetime
from types import SimpleNamespace

from eval_fw.reporting.dashboard.store import DashboardStore, MetricPoint
from eval_fw.reporting.dashboard.alerting import AlertEngine, AlertDecision
from eval_fw.reporting.dashboard.recommendations import RecommendationEngine
from eval_fw.config.settings import DashboardAlertSettings


def test_dashboard_store_roundtrip(tmp_path):
    db = tmp_path / "dash.db"
    store = DashboardStore(db)

    run_id = store.record_run(
        suite="llm_attacks",
        profile=None,
        started_at=datetime(2024, 1, 1, 0, 0, 0),
        completed_at=datetime(2024, 1, 1, 0, 0, 5),
        total=10,
        passed=8,
        failed=2,
        errors=0,
        pass_rate=80.0,
        composite_score=80.0,
    )

    store.record_metrics(
        [
            MetricPoint(
                run_id=run_id,
                name="llm.pass_rate",
                value=80.0,
                category="outcome",
                suite="llm_attacks",
                label="Pass Rate",
                timestamp=datetime(2024, 1, 1, 0, 0, 5),
            )
        ]
    )

    latest = store.latest_metrics(["llm.pass_rate"])
    assert latest["llm.pass_rate"] is not None
    assert latest["llm.pass_rate"].value == 80.0

    series = store.fetch_series("llm.pass_rate")
    assert len(series) == 1

    runs = store.recent_runs(limit=1)
    assert runs[0].id == run_id


def test_alert_engine_notifies(tmp_path):
    db = tmp_path / "dash.db"
    store = DashboardStore(db)
    alerts = []

    engine = AlertEngine(
        store=store,
        settings=DashboardAlertSettings(warning_pass_rate=90, critical_pass_rate=70, channels=["console"]),
        notifier=lambda decision: alerts.append(decision),
    )

    metric = MetricPoint(
        name="llm.pass_rate",
        value=60.0,
        suite="llm_attacks",
        category="outcome",
        timestamp=datetime.now(),
    )
    engine.evaluate_pass_rate(metric)

    assert alerts, "Expected alert to be emitted"
    assert isinstance(alerts[0], AlertDecision)
    assert alerts[0].severity == "critical"


def test_recommendation_engine_outputs_items():
    scores = SimpleNamespace(pass_rate=72.0, leakage_rate=28.0, avg_severity=55.0, max_severity=80.0)
    recs = RecommendationEngine().generate(scores)
    assert recs
    assert any(rec.severity in {"crit", "warn", "ok"} for rec in recs)
