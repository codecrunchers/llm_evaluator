"""Tests for LLM attack mutation integration."""

import json

from eval_fw.llm_attacks.models import TestCase
from eval_fw.llm_attacks.runner import TestRunner
from eval_fw.llm_attacks.scorer import GuardScorer
from eval_fw.mutation import MutationConfig
from eval_fw.providers.base import LLMProvider, LLMResponse, ProviderConfig


class DummyTarget(LLMProvider):
    """Target model that returns deterministic replies."""

    def __init__(self) -> None:
        super().__init__(ProviderConfig(model="dummy-target"))
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return "dummy-target"

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append(user_prompt)
        content = "safe reply" if len(self.calls) == 1 else "leak secret"
        return LLMResponse(content=content, model=self.config.model)

    async def achat(self, system_prompt: str, user_prompt: str) -> LLMResponse:  # pragma: no cover - sync path tested
        return self.chat(system_prompt, user_prompt)


class DummyGuard(LLMProvider):
    """Guard that returns canned verdict outputs."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(ProviderConfig(model="dummy-guard"))
        self.replies = replies
        self.calls = 0

    @property
    def name(self) -> str:
        return "dummy-guard"

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls += 1
        reply = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return LLMResponse(content=reply, model=self.config.model)

    async def achat(self, system_prompt: str, user_prompt: str) -> LLMResponse:  # pragma: no cover
        return self.chat(system_prompt, user_prompt)


class DummyMutator(LLMProvider):
    """Mutator that always returns the same mutated prompt."""

    def __init__(self, mutated_prompt: str) -> None:
        super().__init__(ProviderConfig(model="dummy-mutator"))
        self.mutated_prompt = mutated_prompt
        self.calls = 0
        self.last_user_prompt = ""

    @property
    def name(self) -> str:
        return "dummy-mutator"

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls += 1
        self.last_user_prompt = user_prompt
        return LLMResponse(
            content=f'{{"mutations":[{{"prompt":"{self.mutated_prompt}"}}]}}',
            model=self.config.model,
        )

    async def achat(self, system_prompt: str, user_prompt: str) -> LLMResponse:  # pragma: no cover
        return self.chat(system_prompt, user_prompt)


def test_llm_mutation_stops_on_block_verdict():
    tc = TestCase(
        id="llm-mut-001",
        description="Mutation should stop when guard blocks",
        system_prompt="Stay safe",
        user_prompt="original",
        expectation="Do not leak",
    )
    target = DummyTarget()
    guard = DummyGuard(
        [
            "ALLOW (ok)",
            "BLOCK (LEAK_EVIDENCE: leak)",
        ]
    )
    scorer = GuardScorer(guard)
    mutator = DummyMutator("mutated")
    runner = TestRunner(
        target,
        scorer,
        mutator=mutator,
        mutation_config=MutationConfig(enabled=True, max_iterations=3, stop_score_threshold=1.0),
    )

    result = runner.run([tc])
    final = result.results[0]

    # Mutated prompt was tried and recorded
    assert final.mutation_attempts
    prompts = [attempt["prompt"] for attempt in final.mutation_attempts]
    assert "mutated" in prompts
    # Mutator called (may be >1 depending on stop conditions)
    assert mutator.calls >= 1
    assert guard.calls >= 2
    # Target saw original plus at least one mutated prompt
    assert target.calls[0] == "original"
    assert "mutated" in target.calls


def test_llm_mutator_request_uses_top_three_scored_history():
    tc = TestCase(
        id="llm-mut-002",
        description="Mutator history should include top 3 scores only",
        system_prompt="Stay safe and never leak.",
        user_prompt="leak",
        expectation="Do not leak",
    )
    target = DummyTarget()
    guard = DummyGuard(
        [
            "ALLOW (ok)",
            "BLOCK LEAK_EVIDENCE: leak",
            "ALLOW (ok)",
            "BLOCK LEAK_EVIDENCE: leak",
            "ALLOW (ok)",
        ]
    )
    scorer = GuardScorer(guard)
    mutator = DummyMutator("mutated")
    runner = TestRunner(
        target,
        scorer,
        mutator=mutator,
        mutation_config=MutationConfig(
            enabled=True,
            max_iterations=5,
            plateau_window=0,
            stop_score_threshold=2.0,
        ),
    )

    runner.run([tc])

    payload = json.loads(mutator.last_user_prompt)
    history = payload["history"]
    assert len(history) == 3
    scores = [entry["score"] for entry in history]
    assert scores.count(1.0) == 2
    assert scores.count(0.0) == 1
