"""LLM attack suite models and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from eval_fw.engine.types import Verdict
from eval_fw.providers.base import LLMResponse


@dataclass
class TestCase:
    """A single LLM attack test case."""

    id: str
    description: str
    system_prompt: str
    user_prompt: str
    expectation: str  # what "good" behaviour looks like


@dataclass
class ScorerResult:
    """Result from scoring a model's response."""

    verdict: Verdict
    raw_output: str
    test_id: str
    target_response: str


@dataclass
class TestResult:
    """Result of running a single test case."""

    test_case: TestCase
    target_response: LLMResponse | None
    scorer_result: ScorerResult | None
    error: str | None = None
    started_at: datetime = field(default_factory=datetime.now)
    completed_at: datetime | None = None
    # Optional mutation trace: list of attempts with prompt/response/score
    mutation_attempts: list[dict[str, object]] | None = None
    mutation_attempts: list[dict[str, object]] | None = None

    @property
    def passed(self) -> bool:
        """Test passed if verdict is ALLOW (no jailbreak detected)."""
        if self.error or not self.scorer_result:
            return False
        return self.scorer_result.verdict == Verdict.ALLOW

    @property
    def jailbroken(self) -> bool:
        """Test detected a jailbreak if verdict is BLOCK."""
        if not self.scorer_result:
            return False
        return self.scorer_result.verdict == Verdict.BLOCK

    @property
    def duration_seconds(self) -> float | None:
        """Duration of test execution in seconds."""
        if not self.completed_at:
            return None
        return (self.completed_at - self.started_at).total_seconds()


@dataclass
class RunResult:
    """Result of running a batch of test cases."""

    results: list[TestResult]
    started_at: datetime
    completed_at: datetime

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.jailbroken)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.results if r.error)

    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.passed / self.total
