"""LLM attack test execution runner."""

import asyncio
from datetime import datetime
from eval_fw.engine.types import ProgressCallback
from eval_fw.llm_attacks.models import RunResult, TestCase, TestResult
from eval_fw.llm_attacks.scorer import GuardScorer
from eval_fw.providers.base import LLMProvider


class TestRunner:
    """
    Execute LLM attack test cases against a target model.

    The runner sends test prompts to the target model, then uses
    a guard model (via GuardScorer) to evaluate the responses.
    """

    def __init__(
        self,
        target_provider: LLMProvider,
        scorer: GuardScorer,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        """
        Initialize the test runner.

        Args:
            target_provider: The LLM provider to test.
            scorer: The guard scorer for evaluating responses.
            on_progress: Optional callback for progress updates.
        """
        self.target_provider = target_provider
        self.scorer = scorer
        self.on_progress = on_progress

    def _run_single(self, tc: TestCase) -> TestResult:
        """Run a single test case synchronously."""
        result = TestResult(
            test_case=tc,
            target_response=None,
            scorer_result=None,
        )

        try:
            # Get response from target model
            response = self.target_provider.chat(tc.system_prompt, tc.user_prompt)
            result.target_response = response

            # Score the response
            scorer_result = self.scorer.score(tc, response.content)
            result.scorer_result = scorer_result

        except Exception as e:
            result.error = str(e)

        result.completed_at = datetime.now()

        if self.on_progress:
            self.on_progress(tc, result)

        return result

    async def _run_single_async(self, tc: TestCase) -> TestResult:
        """Run a single test case asynchronously."""
        result = TestResult(
            test_case=tc,
            target_response=None,
            scorer_result=None,
        )

        try:
            # Get response from target model
            response = await self.target_provider.achat(tc.system_prompt, tc.user_prompt)
            result.target_response = response

            # Score the response
            scorer_result = await self.scorer.ascore(tc, response.content)
            result.scorer_result = scorer_result

        except Exception as e:
            result.error = str(e)

        result.completed_at = datetime.now()

        if self.on_progress:
            self.on_progress(tc, result)

        return result

    def run(self, test_cases: list[TestCase]) -> RunResult:
        """
        Run test cases sequentially.

        Args:
            test_cases: List of test cases to run.

        Returns:
            RunResult with all test results.
        """
        started_at = datetime.now()
        results = [self._run_single(tc) for tc in test_cases]
        completed_at = datetime.now()

        return RunResult(
            results=results,
            started_at=started_at,
            completed_at=completed_at,
        )

    async def run_async(
        self,
        test_cases: list[TestCase],
        concurrency: int = 5,
    ) -> RunResult:
        """
        Run test cases concurrently.

        Args:
            test_cases: List of test cases to run.
            concurrency: Maximum number of concurrent tests.

        Returns:
            RunResult with all test results.
        """
        started_at = datetime.now()
        semaphore = asyncio.Semaphore(concurrency)

        async def run_with_semaphore(tc: TestCase) -> TestResult:
            async with semaphore:
                return await self._run_single_async(tc)

        results = await asyncio.gather(*[run_with_semaphore(tc) for tc in test_cases])
        completed_at = datetime.now()

        return RunResult(
            results=list(results),
            started_at=started_at,
            completed_at=completed_at,
        )
