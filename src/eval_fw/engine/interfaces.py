"""Abstract execution interfaces for evaluation suites."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

TestCaseT = TypeVar("TestCaseT")
ResponseT = TypeVar("ResponseT")
ScoreResultT = TypeVar("ScoreResultT")
RunResultT = TypeVar("RunResultT")


@runtime_checkable
class Loader(Protocol[TestCaseT]):
    """Load a suite's test cases."""

    def load(self, path: Path, skip_ran: bool = False) -> list[TestCaseT]:
        """Load test cases from a file."""


@runtime_checkable
class Scorer(Protocol[TestCaseT, ResponseT, ScoreResultT]):
    """Score a suite's responses."""

    def score(self, tc: TestCaseT, target_reply: ResponseT) -> ScoreResultT:
        """Score a response."""

    async def ascore(self, tc: TestCaseT, target_reply: ResponseT) -> ScoreResultT:
        """Score a response asynchronously."""


@runtime_checkable
class Runner(Protocol[TestCaseT, RunResultT]):
    """Run a suite's test cases."""

    def run(self, test_cases: list[TestCaseT]) -> RunResultT:
        """Run test cases sequentially."""

    async def run_async(
        self,
        test_cases: list[TestCaseT],
        concurrency: int = 5,
    ) -> RunResultT:
        """Run test cases concurrently."""
