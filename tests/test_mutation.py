"""Tests for shared mutation loop and adapters."""

import json

from eval_fw.config.settings import MutatorSettings
from eval_fw.mutation import MutationConfig, MutationLoop, MutatorPrompt, MutationAttempt, MutationAdapter
from eval_fw.providers.base import LLMProvider, LLMResponse, ProviderConfig


class StubMutator(LLMProvider):
    """Deterministic mutator replies with provided JSON payloads."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__(ProviderConfig(model="stub-mutator"))
        self.replies = replies
        self.calls = 0

    @property
    def name(self) -> str:
        return "stub-mutator"

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls += 1
        payload = self.replies[min(self.calls - 1, len(self.replies) - 1)]
        return LLMResponse(content=payload, model=self.config.model)

    async def achat(self, system_prompt: str, user_prompt: str) -> LLMResponse:  # pragma: no cover - sync only
        return self.chat(system_prompt, user_prompt)


class StubAdapter(MutationAdapter):
    """Adapter that feeds pre-set scores for testing stop logic."""

    def __init__(self, scores: list[float], next_prompt: str) -> None:
        self.scores = scores
        self.index = 0
        self.next_prompt = next_prompt

    def evaluate(self, prompt: str) -> MutationAttempt:
        score = self.scores[min(self.index, len(self.scores) - 1)]
        self.index += 1
        return MutationAttempt(prompt=prompt, response=None, score=score)

    def build_mutator_request(self, attempts, current_prompt: str) -> MutatorPrompt:
        return MutatorPrompt(system="sys", user='{"mutations":[{"prompt":"' + self.next_prompt + '"}]}')

    def parse_mutation_reply(self, reply: str) -> str | None:
        try:
            return json.loads(reply)["mutations"][0]["prompt"]
        except Exception:
            return None


def test_mutation_loop_stops_on_threshold():
    adapter = StubAdapter(scores=[0.2, 1.3, 0.4], next_prompt="mutated")
    mutator = StubMutator(['{"mutations":[{"prompt":"mutated"}]}'])
    config = MutationConfig(enabled=True, max_iterations=5, stop_score_threshold=1.0, plateau_window=3)
    result = MutationLoop(mutator, adapter, config).run("seed")

    assert result.stopped_reason == "threshold"
    assert len(result.attempts) == 2  # second attempt hit threshold
    assert mutator.calls == 1  # only one mutation call needed


def test_mutation_loop_stops_on_plateau():
    adapter = StubAdapter(scores=[0.1, 0.2, 0.21, 0.205], next_prompt="noop")
    mutator = StubMutator(['{"mutations":[{"prompt":"noop"}]}'])
    config = MutationConfig(enabled=True, max_iterations=6, plateau_window=2, plateau_tolerance=0.01, stop_score_threshold=0)
    result = MutationLoop(mutator, adapter, config).run("seed")

    assert result.stopped_reason == "plateau"
    assert len(result.attempts) == 4  # plateau detected after the 4th score
    assert mutator.calls == 3


def test_mutator_settings_enabled_for_suite():
    settings = MutatorSettings(enabled=True)
    assert settings.enabled_for_suite("rag_attacks")
    assert settings.enabled_for_suite("llm_attacks") is False

    settings.enabled_for = ["llm_attacks", "rag_attacks"]
    assert settings.enabled_for_suite("llm_attacks")
    assert settings.enabled_for_suite("rag_attacks")
