"""Threshold-based alert evaluation for dashboard metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from eval_fw.config.settings import DashboardAlertSettings
from eval_fw.reporting.dashboard.store import DashboardStore, MetricPoint


@dataclass
class AlertDecision:
    """Represents an alert to deliver."""

    metric: str
    severity: str
    value: float
    threshold: float
    channel: str
    message: str


class AlertEngine:
    """Evaluate thresholds and record/deliver alerts."""

    def __init__(
        self,
        store: DashboardStore,
        settings: DashboardAlertSettings,
        notifier: Callable[[AlertDecision], None] | None = None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.notifier = notifier or self._default_notify

    def evaluate_pass_rate(self, metric: MetricPoint) -> None:
        warn = self.settings.warning_pass_rate
        crit = self.settings.critical_pass_rate
        severity = None
        threshold = None
        if metric.value < crit:
            severity = "critical"
            threshold = crit
        elif metric.value < warn:
            severity = "warning"
            threshold = warn
        if not severity:
            return
        message = f"Pass rate {metric.value:.1f}% fell below {threshold:.1f}%"
        self._emit(metric.name, severity, metric.value, threshold, message)

    def evaluate_severity(self, metric: MetricPoint) -> None:
        warn = self.settings.warning_severity
        crit = self.settings.critical_severity
        severity = None
        threshold = None
        if metric.value >= crit:
            severity = "critical"
            threshold = crit
        elif metric.value >= warn:
            severity = "warning"
            threshold = warn
        if not severity:
            return
        message = f"Severity {metric.value:.1f} exceeded {threshold:.1f}"
        self._emit(metric.name, severity, metric.value, threshold, message)

    # -- internal ------------------------------------------------------
    def _emit(
        self,
        metric_name: str,
        severity: str,
        value: float,
        threshold: float,
        message: str,
    ) -> None:
        for channel in self.settings.channels:
            decision = AlertDecision(
                metric=metric_name,
                severity=severity,
                value=value,
                threshold=threshold,
                channel=channel,
                message=message,
            )
            self.store.record_alert(
                metric_name=metric_name,
                severity=severity,
                value=value,
                threshold=threshold,
                channel=channel,
                message=message,
            )
            self.notifier(decision)

    def _default_notify(self, decision: AlertDecision) -> None:  # pragma: no cover
        # Minimal default: print to console. Hooks for webhook/email can be added later.
        print(f"[ALERT] {decision.severity.upper()} {decision.metric}: {decision.message}")

