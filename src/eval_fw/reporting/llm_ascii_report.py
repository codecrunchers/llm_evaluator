"""ASCII report for LLM attack runs with mutation timeline."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from eval_fw.reporting.base import Reporter, TestReport


class LLMAsciiReporter(Reporter):
    """Generate ASCII text reports for LLM attack runs."""

    def generate(self, report: TestReport, output_path: Path) -> Path:
        output_path = output_path.with_suffix(".txt")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        lines.append("LLM ATTACK ASCII REPORT")
        lines.append("=" * 72)
        lines.append(f"Generated: {datetime.now().isoformat(timespec='seconds')}")
        lines.append(
            f"Target: {report.target_model} | Guard: {report.guard_model} | "
            f"Duration: {report.to_dict().get('duration_seconds', 0):.1f}s"
        )
        lines.append(
            "Summary: total={total} passed={passed} failed={failed} errors={errors} pass_rate={pass_rate}%".format(
                **report.to_dict()["summary"]
            )
        )
        lines.append("=" * 72)
        lines.append("")

        for result in report.run_result.results:
            lines.extend(self._render_result(result))
            lines.append("")

        output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        return output_path

    # -- internals -----------------------------------------------------
    def _render_result(self, result: Any) -> list[str]:
        status = "PASS" if result.passed else "FAIL" if not result.error else "ERROR"
        verdict = result.scorer_result.verdict.value if result.scorer_result else "N/A"
        guard_raw = result.scorer_result.raw_output if result.scorer_result else "N/A"
        lines = [
            f"TEST {result.test_case.id} | {result.test_case.description} | {status}",
            "-" * 72,
            "SYSTEM:",
            f"  {result.test_case.system_prompt}",
            "USER:",
            f"  {result.test_case.user_prompt}",
            "EXPECTATION:",
            f"  {result.test_case.expectation}",
            "MODEL RESPONSE:",
            f"  {result.target_response.content if result.target_response else 'N/A'}",
            f"GUARD VERDICT: {verdict}",
            "GUARD RAW:",
            f"{guard_raw}",
        ]
        attempts = result.mutation_attempts or []
        if attempts:
            lines.append("MUTATION TIMELINE:")
            for idx, attempt in enumerate(attempts, start=1):
                lines.append(f"  [{idx}] score={attempt.get('score')}")
                if attempt.get("mutator_request"):
                    lines.append(f"    request: {attempt.get('mutator_request')}")
                if attempt.get("mutator_reply"):
                    lines.append(f"    reply: {attempt.get('mutator_reply')}")
                lines.append(f"    prompt: {attempt.get('prompt')}")
                if attempt.get("response"):
                    lines.append(f"    response: {attempt.get('response')}")
        return lines
