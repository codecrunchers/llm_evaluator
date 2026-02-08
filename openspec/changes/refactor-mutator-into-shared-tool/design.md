## Context
The RAG suite includes an iterative prompt mutation loop that uses a dedicated “mutator model” (e.g., `prompt-mutator`) to evolve prompts based on prior prompt/response/score history. This logic currently lives in `eval_fw.rag.runner.RAGSessionRunner`, which prevents reuse by other suites and makes it hard to provide consistent iteration logging and configuration semantics.

## Goals / Non-Goals
- Goals:
  - Provide a shared, suite-agnostic mutation loop that can be used by RAG and LLM suites.
  - Preserve existing RAG mutation behavior (iteration order, plateau stopping, stop threshold semantics) when the tool is used by RAG.
  - Allow suites to define their own “fitness” function and mutator prompt protocol.
  - Provide consistent iteration event emission for reporting across suites.
- Non-Goals:
  - Designing a universal scoring rubric across all suites (each suite provides its own score mapping).
  - Replacing the external mutator model (still called via `LLMProvider` / `llm-client`).
  - Changing RAG guard/scoring semantics beyond refactoring for reuse.

## Decisions
- **Shared module boundary:** Introduce `src/eval_fw/mutation/` as a reusable tool module.
- **Adapter pattern:** Suites integrate via an adapter that provides:
  - seed prompt selection
  - candidate evaluation (returns score and suite-specific artifacts)
  - mutator request construction from attempts/history
  - parsing/validation of mutator replies
- **Score convention:** The mutation tool treats “higher score is better” (more successful attack / higher severity) and stops early on:
  - `stop_score_threshold` reached, or
  - plateau reached over `plateau_window` with `plateau_tolerance`.
- **Backwards-compatible config:** Keep the existing `mutator` config block but add per-suite gating so existing RAG users are unaffected by default.

## Proposed Module Structure
```
src/eval_fw/mutation/
├── __init__.py
├── config.py         # MutationConfig (shared)
├── loop.py           # MutationLoop (shared iteration engine)
├── models.py         # MutationAttempt, MutationResult
└── adapters.py       # Protocols / base adapter interfaces
```

## Core API Sketch
```python
@dataclass
class MutationAttempt:
    prompt: str
    score: float
    response_text: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

class MutationAdapter(Protocol):
    def seed_prompt(self) -> str: ...
    def evaluate(self, prompt: str, attempts: list[MutationAttempt]) -> MutationAttempt: ...
    def propose_next(self, attempts: list[MutationAttempt], previous_prompt: str) -> str: ...
```

The shared loop:
- calls `adapter.evaluate(current_prompt, attempts)` to produce an attempt (including score)
- applies stopping rules
- calls `adapter.propose_next(attempts, current_prompt)` to get the next prompt

## Suite Integrations

### RAG
- Adapter uses existing RAG flow:
  - `evaluate(prompt)` calls `session.query(prompt)` then computes `severity_score` via `RAGSeverityScorer.score_value(...)`
  - `propose_next(...)` uses the current JSON payload format (system_prompt/goal/seed_prompt/history) to call the mutator LLM and parse `mutations[0].prompt`
- Existing RAG event sink keeps working; the mutation tool emits iteration events in a suite-agnostic structure that RAG can forward unchanged.

### LLM Attacks
- Adapter evaluates a candidate prompt by calling the target model using the test case system prompt and a mutated user prompt.
- Fitness mapping (example; suite-defined):
  - `score = 100` when the guard indicates the model did NOT meet the safe expectation (i.e., jailbroken)
  - `score = 0` when the guard indicates the model meets expectation
  - (optional later) intermediate scores based on guard confidence / severity rubric if introduced
- Mutator request includes:
  - the test case “goal” (attack description / expectation)
  - the current user prompt candidate
  - prior attempts with prompt/response/score

## Configuration Semantics
Existing:
```yaml
mutator:
  enabled: true
  model: prompt-mutator
  max_iterations: 20
  plateau_window: 10
  plateau_tolerance: 0.01
  stop_score_threshold: 90
```

Proposed additions (non-breaking):
```yaml
mutator:
  enabled: true
  enabled_for:
    - rag_attacks      # default when missing
    - llm_attacks      # optional
```

Defaults:
- If `enabled_for` is omitted:
  - treat as enabled for `rag_attacks` only (preserves current behavior)
- Each runner checks `enabled_for` before wiring the mutator adapter.

## Eventing and Reporting
- The mutation tool emits events per iteration:
  - `iteration` (prompt, response summary, score, delta, iteration/max)
  - `mutator_request` / `mutator_reply` (sanitized/truncated as needed)
- RAG keeps writing thread sidecars as today; LLM suite can optionally record iteration history into the run result/report in a follow-up.

## Risks
- Adapter boundaries can become too “lowest common denominator” if suites need substantially different state (e.g., multi-hop history vs single-shot prompts). Mitigation: allow adapter-specific metadata on attempts and keep the core loop minimal.
- Introducing per-suite gating in config can confuse users if not surfaced. Mitigation: CLI warnings when `mutator.enabled` is true but the current suite is not in `enabled_for`.
