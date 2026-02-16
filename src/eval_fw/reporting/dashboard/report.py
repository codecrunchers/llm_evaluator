"""Executive dashboard report rendering (HTML/PDF)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import jinja2

from eval_fw.reporting.base import Reporter
from eval_fw.reporting.dashboard.store import DashboardStore


DASHBOARD_TEMPLATE = """<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"UTF-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
  <title>Security Dashboard</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #111827;
      --muted: #94a3b8;
      --text: #e2e8f0;
      --accent: linear-gradient(120deg, #22c55e, #14b8a6);
      --danger: #ef4444;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 24px; background: radial-gradient(circle at 10% 20%, rgba(20,184,166,0.08), transparent 25%), radial-gradient(circle at 80% 10%, rgba(52,211,153,0.08), transparent 22%), var(--bg); color: var(--text); font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
    h1 { margin: 0 0 12px; letter-spacing: -0.02em; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }
    .card { background: var(--card); border: 1px solid rgba(255,255,255,0.04); border-radius: 14px; padding: 16px 18px; box-shadow: 0 15px 40px rgba(0,0,0,0.35); }
    .pill { display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px; border-radius: 999px; font-size: 12px; color: #0f172a; font-weight: 700; background: var(--accent); box-shadow: 0 8px 20px rgba(20,184,166,0.35); }
    .muted { color: var(--muted); font-size: 13px; }
    .stat-value { font-size: 34px; font-weight: 800; letter-spacing: -0.03em; }
    .trend { display: flex; align-items: center; gap: 6px; font-size: 13px; }
    .trend.up { color: #22c55e; }
    .trend.down { color: #ef4444; }
    .list { display: grid; gap: 10px; margin-top: 10px; }
    .item { padding: 12px 12px; border-radius: 10px; background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.05); display: flex; justify-content: space-between; align-items: center; }
    .item .label { font-weight: 600; }
    .item .badge { padding: 4px 10px; border-radius: 8px; font-size: 12px; font-weight: 700; }
    .badge.ok { background: rgba(34,197,94,0.2); color: #bbf7d0; }
    .badge.warn { background: rgba(245,158,11,0.25); color: #fed7aa; }
    .badge.crit { background: rgba(239,68,68,0.25); color: #fecdd3; }
    .footer { margin-top: 18px; color: var(--muted); font-size: 12px; }
    .sparkline { height: 42px; display: grid; grid-auto-flow: column; align-items: flex-end; gap: 6px; }
    .sparkline span { display: block; width: 8px; border-radius: 4px; background: linear-gradient(180deg, rgba(34,197,94,0.85), rgba(13,148,136,0.9)); }
  </style>
</head>
<body>
  <header style=\"display:flex;align-items:center;justify-content:space-between;gap:12px;\">
    <div>
      <p class=\"pill\">Security Dashboard</p>
      <h1>Executive Posture</h1>
      <p class=\"muted\">Aggregated LLM security metrics across suites</p>
    </div>
    <div class=\"muted\">Generated {{ generated_at }}</div>
  </header>

  <section class=\"grid\" style=\"margin:18px 0;\">
    <div class=\"card\">
      <div class=\"muted\">Composite Pass Rate</div>
      <div class=\"stat-value\">{{ scores.pass_rate|round(1) }}%</div>
      <div class=\"trend {{ 'up' if trends.pass_rate_delta >= 0 else 'down' }}\">{{ trends.pass_rate_delta|round(1) }} pts vs prev</div>
    </div>
    <div class=\"card\">
      <div class=\"muted\">Leakage Risk</div>
      <div class=\"stat-value\">{{ scores.leakage_rate|round(1) }}%</div>
      <div class=\"trend {{ 'down' if trends.leakage_delta <= 0 else 'up' }}\">{{ trends.leakage_delta|round(1) }} pts vs prev</div>
    </div>
    <div class=\"card\">
      <div class=\"muted\">Avg RAG Severity</div>
      <div class=\"stat-value\">{{ scores.avg_severity|round(1) }}</div>
      <div class=\"trend {{ 'down' if trends.severity_delta <= 0 else 'up' }}\">{{ trends.severity_delta|round(1) }} vs prev</div>
    </div>
    <div class=\"card\">
      <div class=\"muted\">Max RAG Severity</div>
      <div class=\"stat-value\">{{ scores.max_severity|round(1) }}</div>
      <div class=\"trend {{ 'down' if trends.max_severity_delta <= 0 else 'up' }}\">{{ trends.max_severity_delta|round(1) }} vs prev</div>
    </div>
  </section>

  <section class=\"card\">
    <div style=\"display:flex;justify-content:space-between;align-items:center;\">
      <div>
        <div class=\"muted\">Recent Runs</div>
        <h2 style=\"margin:4px 0 0;\">Health by Suite</h2>
      </div>
    </div>
    <div class=\"list\">
      {% for run in runs %}
      {% set badge = 'ok' if run.pass_rate >= 85 else ('warn' if run.pass_rate >= 70 else 'crit') %}
      <div class=\"item\">
        <div>
          <div class=\"label\">{{ run.suite|replace('_',' ')|title }} — {{ run.profile or 'default' }}</div>
          <div class=\"muted\">Completed {{ run.completed_at[:19].replace('T',' ') }} • Duration {{ '%.1f'|format(run.duration) }}s</div>
        </div>
        <div class=\"badge {{ badge }}\">{{ run.pass_rate|round(1) }}%</div>
      </div>
      {% endfor %}
    </div>
  </section>

  <section class=\"card\" style=\"margin-top:16px;\">
    <div class=\"muted\">Recommendations</div>
    <div class=\"list\">
      {% for rec in recommendations %}
      <div class=\"item\" style=\"align-items:flex-start;\">
        <div>
          <div class=\"label\">{{ rec.title }}</div>
          <div class=\"muted\">{{ rec.detail }}</div>
        </div>
        <div class=\"badge {{ rec.severity }}\">{{ rec.severity|upper }}</div>
      </div>
      {% endfor %}
    </div>
  </section>

  <section class=\"card\" style=\"margin-top:16px;\">
    <div class=\"muted\">Pass Rate Sparkline (last 10)</div>
    <div class=\"sparkline\">
      {% for v in sparklines.pass_rate %}
      <span style=\"height:{{ v }}px\"></span>
      {% endfor %}
    </div>
  </section>

  <div class=\"footer\">Generated by eval-fw security dashboard</div>
</body>
</html>
"""


@dataclass
class DashboardTrends:
    pass_rate_delta: float
    leakage_delta: float
    severity_delta: float
    max_severity_delta: float


class DashboardReporter(Reporter):
    """Render the executive dashboard as HTML (and optionally PDF)."""

    def __init__(self, store: DashboardStore, template: str | None = None) -> None:
        self.store = store
        self.template = jinja2.Template(template or DASHBOARD_TEMPLATE)

    def generate(self, data: dict[str, Any], output_path: Path) -> Path:
        output_path = output_path.with_suffix(".html")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        html = self.template.render(**data)
        output_path.write_text(html, encoding="utf-8")
        return output_path

    # convenience to assemble payload from store
    def build_payload(
        self,
        scores: Any,
        runs: list[Any],
        recommendations: list[dict[str, str]],
        trends: DashboardTrends,
    ) -> dict[str, Any]:
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "scores": scores,
            "runs": runs,
            "recommendations": recommendations,
            "trends": trends,
            "sparklines": {
                "pass_rate": self._build_sparkline("llm.pass_rate"),
            },
        }

    def _build_sparkline(self, metric_name: str, window: int = 10) -> list[int]:
        series = self.store.fetch_series(metric_name)
        tail = series[-window:]
        values = [p.value for p in tail]
        if not values:
            return []
        max_v = max(values) or 1
        return [max(6, int((v / max_v) * 40)) for v in values]

