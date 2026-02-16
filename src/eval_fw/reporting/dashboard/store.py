"""SQLite-backed storage for dashboard metrics and reports."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass
class MetricPoint:
    """A single metric sample stored in the dashboard timeline."""

    name: str
    value: float
    suite: str
    category: str
    timestamp: datetime
    run_id: int | None = None
    label: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StoredRun:
    """Lightweight view of a recorded run."""

    id: int
    suite: str
    profile: str | None
    started_at: datetime
    completed_at: datetime
    duration: float
    pass_rate: float
    composite_score: float
    metadata: dict[str, Any]


class DashboardStore:
    """Persist dashboard data to a local SQLite database."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # -- public API -----------------------------------------------------
    def record_run(
        self,
        suite: str,
        started_at: datetime,
        completed_at: datetime,
        total: int,
        passed: int,
        failed: int,
        errors: int,
        pass_rate: float,
        composite_score: float,
        profile: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert a new run row and return its id."""

        payload = json.dumps(metadata or {})
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (
                    suite, profile, started_at, completed_at, duration,
                    total, passed, failed, errors, pass_rate, composite_score, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    suite,
                    profile,
                    started_at.isoformat(),
                    completed_at.isoformat(),
                    (completed_at - started_at).total_seconds(),
                    total,
                    passed,
                    failed,
                    errors,
                    pass_rate,
                    composite_score,
                    payload,
                ),
            )
            return int(cur.lastrowid)

    def record_metrics(self, metrics: Iterable[MetricPoint]) -> None:
        """Persist metric samples."""

        rows = [
            (
                m.run_id,
                m.name,
                m.value,
                m.category,
                m.suite,
                m.label,
                m.timestamp.isoformat(),
                json.dumps(m.metadata or {}),
            )
            for m in metrics
        ]
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO metrics (
                    run_id, name, value, category, suite, label, timestamp, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def record_alert(
        self,
        metric_name: str,
        severity: str,
        value: float,
        threshold: float,
        channel: str,
        message: str,
        created_at: datetime | None = None,
    ) -> None:
        """Persist an alert event for auditability."""

        ts = (created_at or datetime.now()).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO alerts (metric_name, severity, value, threshold, channel, message, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (metric_name, severity, value, threshold, channel, message, ts),
            )

    def record_report(self, period: str, path: Path, summary: dict[str, Any]) -> None:
        """Track generated reports for scheduling logic."""

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (period, generated_at, path, summary)
                VALUES (?, ?, ?, ?)
                """,
                (period, datetime.now().isoformat(), str(path), json.dumps(summary)),
            )

    def fetch_series(
        self,
        metric_name: str,
        since: datetime | None = None,
    ) -> list[MetricPoint]:
        """Return metric samples ordered by timestamp."""

        cutoff = since.isoformat() if since else None
        query = "SELECT run_id, name, value, category, suite, label, timestamp, metadata FROM metrics"
        params: Sequence[str] | None = None
        if cutoff:
            query += " WHERE name = ? AND timestamp >= ?"
            params = (metric_name, cutoff)
        else:
            query += " WHERE name = ?"
            params = (metric_name,)
        query += " ORDER BY timestamp ASC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        points: list[MetricPoint] = []
        for row in rows:
            run_id, name, value, category, suite, label, ts, metadata = row
            points.append(
                MetricPoint(
                    name=name,
                    value=float(value),
                    suite=suite,
                    category=category,
                    label=label,
                    timestamp=datetime.fromisoformat(ts),
                    run_id=int(run_id) if run_id is not None else None,
                    metadata=json.loads(metadata) if metadata else {},
                )
            )
        return points

    def latest_metrics(self, metric_names: Sequence[str]) -> dict[str, MetricPoint | None]:
        """Return the most recent sample for each metric name."""

        latest: dict[str, MetricPoint | None] = {name: None for name in metric_names}
        if not metric_names:
            return latest

        placeholders = ",".join("?" for _ in metric_names)
        query = f"""
            SELECT name, run_id, value, category, suite, label, timestamp, metadata
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY name ORDER BY timestamp DESC) as rn
                FROM metrics
                WHERE name IN ({placeholders})
            ) WHERE rn = 1
        """
        with self._connect() as conn:
            rows = conn.execute(query, tuple(metric_names)).fetchall()

        for row in rows:
            name, run_id, value, category, suite, label, ts, metadata = row
            latest[name] = MetricPoint(
                name=name,
                value=float(value),
                suite=suite,
                category=category,
                label=label,
                timestamp=datetime.fromisoformat(ts),
                run_id=int(run_id) if run_id is not None else None,
                metadata=json.loads(metadata) if metadata else {},
            )
        return latest

    def recent_runs(self, limit: int = 5, suite: str | None = None) -> list[StoredRun]:
        """Return the most recent run rows."""

        query = "SELECT id, suite, profile, started_at, completed_at, duration, pass_rate, composite_score, metadata FROM runs"
        params: Sequence[str] | None = None
        if suite:
            query += " WHERE suite = ?"
            params = (suite,)
        query += " ORDER BY completed_at DESC LIMIT ?"
        params = (*params, limit) if params else (limit,)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            StoredRun(
                id=int(row[0]),
                suite=row[1],
                profile=row[2],
                started_at=datetime.fromisoformat(row[3]),
                completed_at=datetime.fromisoformat(row[4]),
                duration=float(row[5]),
                pass_rate=float(row[6]),
                composite_score=float(row[7]),
                metadata=json.loads(row[8]) if row[8] else {},
            )
            for row in rows
        ]

    def last_report_at(self, period: str) -> datetime | None:
        """Return timestamp of the most recent report for a period."""

        with self._connect() as conn:
            row = conn.execute(
                "SELECT generated_at FROM reports WHERE period = ? ORDER BY generated_at DESC LIMIT 1",
                (period,),
            ).fetchone()
        if not row:
            return None
        return datetime.fromisoformat(row[0])

    def purge_older_than(self, days: int) -> None:
        """Remove metrics older than a retention window."""

        cutoff = datetime.now() - timedelta(days=days)
        with self._connect() as conn:
            conn.execute("DELETE FROM metrics WHERE timestamp < ?", (cutoff.isoformat(),))

    # -- internal helpers ----------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    suite TEXT NOT NULL,
                    profile TEXT,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    duration REAL NOT NULL,
                    total INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    failed INTEGER NOT NULL,
                    errors INTEGER NOT NULL,
                    pass_rate REAL NOT NULL,
                    composite_score REAL NOT NULL,
                    metadata TEXT
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    name TEXT NOT NULL,
                    value REAL NOT NULL,
                    category TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    label TEXT,
                    timestamp TEXT NOT NULL,
                    metadata TEXT,
                    FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_metrics_name_ts ON metrics(name, timestamp);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    metric_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    value REAL NOT NULL,
                    threshold REAL NOT NULL,
                    channel TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    period TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    path TEXT NOT NULL,
                    summary TEXT
                );
                """
            )

