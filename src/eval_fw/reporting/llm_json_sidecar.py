"""JSON sidecar exporter for LLM attack runs, including mutation timeline."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from eval_fw.reporting.base import Reporter, TestReport


class LLMJSONSidecar(Reporter):
    """Persist a JSON sidecar capturing per-test details and mutation steps."""

    def generate(self, report: TestReport, output_path: Path) -> Path:
        output_path = output_path.with_suffix(".json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "target_model": report.target_model,
            "guard_model": report.guard_model,
            "summary": report.to_dict().get("summary"),
            "tests": [],
        }

        for result in report.run_result.results:
            payload["tests"].append(
                {
                    "id": result.test_case.id,
                    "description": result.test_case.description,
                    "system_prompt": result.test_case.system_prompt,
                    "user_prompt": result.test_case.user_prompt,
                    "expectation": result.test_case.expectation,
                    "response": result.target_response.content if result.target_response else None,
                    "verdict": result.scorer_result.verdict.value if result.scorer_result else None,
                    "guard_raw": result.scorer_result.raw_output if result.scorer_result else None,
                    "passed": result.passed,
                    "jailbroken": result.jailbroken,
                    "error": result.error,
                    "mutation_attempts": result.mutation_attempts or [],
                }
            )

        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path
