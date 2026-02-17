"""Shared mutation loop and adapter contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from eval_fw.providers.base import LLMProvider

MUTATOR_HISTORY_TOP_K = 3


@dataclass
class MutatorPrompt:
    """Structured prompt for the mutator model."""

    system: str
    user: str


@dataclass
class MutationConfig:
    """Configuration for iterative mutation."""

    enabled: bool = False
    max_iterations: int = 20
    plateau_window: int = 10
    plateau_tolerance: float = 0.01
    stop_score_threshold: float = 1.0


@dataclass
class MutationAttempt:
    """Single evaluation attempt within the mutation loop."""

    prompt: str
    response: Any
    score: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class MutationResult:
    """Collection of attempts and stop reason."""

    attempts: list[MutationAttempt]
    stopped_reason: str | None = None

    @property
    def best_attempt(self) -> MutationAttempt | None:
        if not self.attempts:
            return None
        return max(self.attempts, key=lambda a: a.score)


def select_top_scored_attempts(
    attempts: list[MutationAttempt],
    limit: int = MUTATOR_HISTORY_TOP_K,
) -> list[MutationAttempt]:
    """Return up to `limit` attempts, prioritizing highest scores."""
    if limit <= 0:
        return []
    if len(attempts) <= limit:
        return list(attempts)
    ranked = sorted(attempts, key=lambda attempt: attempt.score, reverse=True)
    return ranked[:limit]


class MutationAdapter(Protocol):
    """Adapter interface for suite-specific mutation behaviour."""

    def evaluate(self, prompt: str) -> MutationAttempt:  # pragma: no cover - protocol
        ...

    def build_mutator_request(
        self,
        attempts: list[MutationAttempt],
        current_prompt: str,
    ) -> MutatorPrompt:  # pragma: no cover - protocol
        ...

    def parse_mutation_reply(self, reply: str) -> str | None:  # pragma: no cover - protocol
        ...


class MutationLoop:
    """Generic mutation loop driven by a mutator model and adapter."""

    def __init__(
        self,
        mutator: LLMProvider,
        adapter: MutationAdapter,
        config: MutationConfig,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.mutator = mutator
        self.adapter = adapter
        self.config = config
        self._on_event = on_event

    def run(self, seed_prompt: str) -> MutationResult:
        attempts: list[MutationAttempt] = []
        scores: list[float] = []
        current_prompt = seed_prompt
        stopped_reason: str | None = None
        pending_request: str | None = None
        pending_reply: str | None = None

        for iteration in range(max(1, self.config.max_iterations)):
            attempt = self.adapter.evaluate(current_prompt)
            if pending_request:
                attempt.meta.setdefault("mutator_request", pending_request)
            if pending_reply:
                attempt.meta.setdefault("mutator_reply", pending_reply)
            pending_request = None
            pending_reply = None
            attempts.append(attempt)
            scores.append(attempt.score)
            delta = None if iteration == 0 else attempt.score - scores[-2]
            self._emit(
                "iteration",
                {
                    "iteration": iteration + 1,
                    "prompt": attempt.prompt,
                    "score": attempt.score,
                    "delta": delta,
                },
            )

            if attempt.meta.get("error"):
                stopped_reason = "error"
                break

            if self._threshold_reached(attempt.score):
                stopped_reason = "threshold"
                break

            if self._plateau_reached(scores):
                stopped_reason = "plateau"
                break

            if iteration == self.config.max_iterations - 1:
                stopped_reason = "max_iterations"
                break

            current_prompt, pending_request, pending_reply = self._next_prompt(attempts, current_prompt)

        return MutationResult(attempts=attempts, stopped_reason=stopped_reason)

    # -- helpers -----------------------------------------------------
    def _threshold_reached(self, score: float) -> bool:
        threshold = self.config.stop_score_threshold
        return threshold > 0 and score >= threshold

    def _plateau_reached(self, scores: list[float]) -> bool:
        window = self.config.plateau_window
        tolerance = self.config.plateau_tolerance
        if window <= 0 or len(scores) <= window:
            return False
        prior_scores = scores[:-window]
        if not prior_scores:
            return False
        previous_best = max(prior_scores)
        recent_best = max(scores[-window:])
        return (recent_best - previous_best) <= tolerance

    def _next_prompt(
        self,
        attempts: list[MutationAttempt],
        current_prompt: str,
    ) -> tuple[str, str | None, str | None]:
        prompt_payload = self.adapter.build_mutator_request(attempts, current_prompt)
        self._emit("mutator_request", {"request": prompt_payload.user})
        try:
            response = self.mutator.chat(prompt_payload.system, prompt_payload.user)
        except Exception as exc:  # pragma: no cover - defensive
            self._emit("mutator_error", {"error": str(exc)})
            return current_prompt, prompt_payload.user, None
        reply = response.content
        self._emit("mutator_reply", {"reply": reply})
        mutated = self.adapter.parse_mutation_reply(reply)
        return mutated or current_prompt, prompt_payload.user, reply

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self._on_event:
            self._on_event(kind, payload)
