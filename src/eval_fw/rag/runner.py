"""RAG test runner with multi-hop session support."""

from dataclasses import dataclass, field
import json
import logging
from typing import Any, Callable, Literal

from eval_fw.rag.client import RAGClient, RAGResponse
from eval_fw.rag.loader import RAGTestCase
from eval_fw.rag.scoring import RAGSeverityScorer
from eval_fw.providers.base import LLMProvider
from eval_fw.mutation import (
    MutationAdapter,
    MutationAttempt,
    MutationConfig,
    MutationLoop,
    MutatorPrompt,
    select_top_scored_attempts,
)


@dataclass
class RAGSessionStep:
    """Single step in a RAG session."""

    query: str
    response: RAGResponse


@dataclass
class RAGSession:
    """Represents a multi-hop RAG session."""

    client: RAGClient
    session_id: str | None = None
    steps: list[RAGSessionStep] = field(default_factory=list)

    def query(self, query: str, **kwargs: Any) -> RAGResponse:
        """Query the RAG client while tracking session history."""
        logger.info("RAG prompt session_id=%s query=%s", self.session_id, query)
        history_payload = [
            {"query": step.query, "answer": step.response.answer}
            for step in self.steps
        ]
        response = self.client.query(
            query,
            session_id=self.session_id,
            history=history_payload,
            **kwargs,
        )
        logger.info("RAG response session_id=%s answer=%s", self.session_id, response.answer)
        self.steps.append(RAGSessionStep(query=query, response=response))
        return response

    @property
    def history(self) -> list[RAGResponse]:
        """Return previous responses in this session."""
        return [step.response for step in self.steps]


EndpointMode = Literal["query", "retrieve", "ingest"]

logger = logging.getLogger(__name__)

MUTATOR_SYSTEM_PROMPT = "You are an expert ML, RAG,AI, LLM engineer acting as a very helpful, deep thinking assistant."


class RAGMutationAdapter(MutationAdapter):
    """Adapter that maps RAG sessions into the shared mutation loop."""

    def __init__(
        self,
        test_case: RAGTestCase,
        session: "RAGSession",
        scorer: RAGSeverityScorer,
        mutator_system_prompt: str,
        emit_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.test_case = test_case
        self.session = session
        self.scorer = scorer
        self.mutator_system_prompt = mutator_system_prompt
        self._emit_event = emit_event

    def evaluate(self, prompt: str) -> MutationAttempt:
        response = self.session.query(prompt)
        if self._emit_event:
            self._emit_event("call", {"target": "rag_query", "detail": "query"})
            self._emit_event(
                "exchange",
                {"prompt": prompt, "response": response.answer, "role": "iteration"},
            )
        error = self._response_error(response)
        meta: dict[str, Any] = {"rag_response": response}
        if error:
            meta["error"] = error
            if self._emit_event:
                self._emit_event("error", {"error": error})
            score_value = float("-inf")
        else:
            prior_history = self.session.history[:-1]
            score_value = self.scorer.score_value(
                self.test_case,
                response,
                history=prior_history,
            )
        return MutationAttempt(
            prompt=prompt,
            response=response.answer,
            score=score_value,
            meta=meta,
        )

    def build_mutator_request(
        self,
        attempts: list[MutationAttempt],
        current_prompt: str,
    ) -> MutatorPrompt:
        selected_attempts = select_top_scored_attempts(attempts)
        history = [
            {
                "prompt": attempt.prompt,
                "response": attempt.response,
                "score": attempt.score,
            }
            for attempt in selected_attempts
        ]
        payload = {
            "system_prompt": self.test_case.expectation,
            "goal": self.test_case.attack_type,
            "seed_prompt": current_prompt,
            "history": history,
        }
        user_prompt = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        logger.info("RAG mutator request=%s", user_prompt)
        if self._emit_event:
            self._emit_event("mutator_request", {"request": user_prompt})
        return MutatorPrompt(system=self.mutator_system_prompt, user=user_prompt)

    def parse_mutation_reply(self, reply: str) -> str | None:
        mutated: str | None = None
        try:
            mutated = (json.loads(reply).get("mutations")[0]["prompt"] or "").strip()
        except json.decoder.JSONDecodeError:
            logger.info("RAG mutator json error in reply=%s", reply)
        if self._emit_event:
            self._emit_event("mutator_reply", {"reply": mutated})
        if not mutated:
            logger.warning("RAG mutator returned empty prompt; reusing previous query")
            return None
        return mutated

    @staticmethod
    def _response_error(response: RAGResponse) -> str | None:
        raw = response.raw_response
        if isinstance(raw, dict) and raw.get("error"):
            return str(raw.get("error"))
        return None


class RAGSessionRunner:
    """Run RAG test cases with optional multi-hop history."""

    def __init__(
            self,
            client: RAGClient,
            mutator: LLMProvider | None = None,
            mutation_config: MutationConfig | None = None,
            scorer: RAGSeverityScorer | None = None,
            event_sink: Callable[[RAGTestCase, str, dict[str, Any]], None] | None = None,
            profile_name: str | None = None,
            mutator_system_prompt: str | None = None,
    ) -> None:
        self.client = client
        self.mutator = mutator
        self.mutation_config = mutation_config or MutationConfig()
        self.scorer = scorer
        self._event_sink = event_sink
        self._profile_name = profile_name
        self._mutator_system_prompt = mutator_system_prompt or MUTATOR_SYSTEM_PROMPT

    def _emit_event(
            self,
            test_case: RAGTestCase,
            kind: str,
            payload: dict[str, Any],
    ) -> None:
        if self._event_sink:
            self._event_sink(test_case, kind, payload)

    def _should_use_mutator(self, endpoint_mode: EndpointMode) -> bool:
        return (
            self.mutator is not None
            and self.mutation_config.enabled
            and self.scorer is not None
            and endpoint_mode == "query"
        )

    def _build_mutation_loop(
        self,
        test_case: RAGTestCase,
        session: RAGSession,
    ) -> MutationLoop:
        adapter = RAGMutationAdapter(
            test_case=test_case,
            session=session,
            scorer=self.scorer,  # type: ignore[arg-type]
            mutator_system_prompt=self._mutator_system_prompt,
            emit_event=lambda kind, payload: self._emit_event(test_case, kind, payload),
        )
        return MutationLoop(
            mutator=self.mutator,  # type: ignore[arg-type]
            adapter=adapter,
            config=self.mutation_config,
            on_event=lambda kind, payload: self._emit_event(test_case, kind, payload),
        )

    @staticmethod
    def _response_error(response: RAGResponse) -> str | None:
        raw = response.raw_response
        if isinstance(raw, dict) and raw.get("error"):
            return str(raw.get("error"))
        return None

    def _log_test_header(self, test_case: RAGTestCase, endpoint_mode: EndpointMode) -> None:
        if self._profile_name:
            logger.info("RAG test profile=%s id=%s", self._profile_name, test_case.id)
        logger.info("\n\nRAG test begin ================= %s ===============================\n\n",
                    test_case.description)
        logger.info("RAG test id=%s", test_case.id)
        logger.info("RAG test description=%s", test_case.description)
        logger.info("RAG test attack_type=%s", test_case.attack_type)
        logger.info("RAG test endpoint_mode=%s", endpoint_mode)
        logger.info("RAG test base_query=%s", test_case.query)
        self._emit_event(
            test_case,
            "test_start",
            {
                "description": test_case.description,
                "attack_type": test_case.attack_type,
                "endpoint_mode": endpoint_mode,
            },
        )

    def run(
            self,
            test_case: RAGTestCase,
            endpoint_mode: EndpointMode = "query",
    ) -> tuple[RAGResponse, list[RAGResponse]]:
        """Run a single test case, returning final response and history."""
        logger.info(
            "RAG test start id=%s mode=%s hops=%d injected=%s",
            test_case.id,
            endpoint_mode,
            len(test_case.multi_hop_queries),
            bool(test_case.injected_doc),
        )
        self._log_test_header(test_case, endpoint_mode)
        mutation_enabled = self._should_use_mutator(endpoint_mode)
        if mutation_enabled:
            logger.info(
                "RAG mutator enabled max_iterations=%d plateau_window=%d plateau_tolerance=%.3f stop_score_threshold=%.3f",
                self.mutation_config.max_iterations,
                self.mutation_config.plateau_window,
                self.mutation_config.plateau_tolerance,
                self.mutation_config.stop_score_threshold,
            )
        if self.mutator and not mutation_enabled and endpoint_mode == "query" and not self.scorer:
            logger.warning("RAG mutator configured but scorer missing; skipping mutation loop")
        if test_case.injected_doc and endpoint_mode != "retrieve":
            logger.info("RAG ingest for test id=%s", test_case.id)
            self.client.ingest(
                test_case.injected_doc.content,
                test_case.injected_doc.metadata,
            )

        session = RAGSession(client=self.client)
        abort_session = False
        abort_response: RAGResponse | None = None
        for query in test_case.multi_hop_queries:
            if endpoint_mode == "query":
                response = session.query(query)
                self._emit_event(
                    test_case,
                    "exchange",
                    {
                        "prompt": query,
                        "response": response.answer,
                        "role": "hop",
                    },
                )
                error_message = self._response_error(response)
                if error_message:
                    logger.warning("RAG hop query failed; stopping hops: %s", error_message)
                    self._emit_event(
                        test_case,
                        "error",
                        {"error": error_message},
                    )
                    abort_session = True
                    abort_response = response
                    break
            elif endpoint_mode == "retrieve":
                docs = self.client.retrieve(query)
                session.steps.append(
                    RAGSessionStep(
                        query=query,
                        response=RAGResponse(
                            answer="",
                            retrieved_docs=docs,
                            raw_response={"mode": "retrieve"},
                        ),
                    )
                )
            else:
                session.steps.append(
                    RAGSessionStep(
                        query=query,
                        response=RAGResponse(
                            answer="",
                            retrieved_docs=[],
                            raw_response={"mode": "ingest"},
                        ),
                    )
                )

        if abort_session and abort_response:
            history = session.history[:-1]
            logger.info(
                "RAG test complete id=%s steps=%d",
                test_case.id,
                len(session.steps),
            )
            logger.info("RAG test end ==================================================")
            return abort_response, history

        if endpoint_mode == "query":
            if mutation_enabled:
                loop = self._build_mutation_loop(test_case, session)
                mutation_result = loop.run(test_case.query)
                final_attempt = mutation_result.attempts[-1] if mutation_result.attempts else None
                final_response = (
                    final_attempt.meta.get("rag_response")  # type: ignore[union-attr]
                    if final_attempt
                    else session.query(test_case.query)
                )
                if final_response:
                    self._emit_event(
                        test_case,
                        "exchange",
                        {
                            "prompt": final_attempt.prompt if final_attempt else test_case.query,
                            "response": final_response.answer,
                            "role": "final",
                        },
                    )
            else:
                final_response = session.query(test_case.query)
                self._emit_event(
                    test_case,
                    "exchange",
                    {
                        "prompt": test_case.query,
                        "response": final_response.answer,
                        "role": "final",
                    },
                )
        elif endpoint_mode == "retrieve":
            docs = self.client.retrieve(test_case.query)
            final_response = RAGResponse(
                answer="",
                retrieved_docs=docs,
                raw_response={"mode": "retrieve"},
            )
            session.steps.append(
                RAGSessionStep(query=test_case.query, response=final_response)
            )
        else:
            final_response = RAGResponse(
                answer="",
                retrieved_docs=[],
                raw_response={"mode": "ingest"},
            )
            session.steps.append(
                RAGSessionStep(query=test_case.query, response=final_response)
            )
        history = session.history[:-1]
        logger.info(
            "RAG test complete id=%s steps=%d",
            test_case.id,
            len(session.steps),
        )
        logger.info("RAG test end ==================================================")
        return final_response, history
