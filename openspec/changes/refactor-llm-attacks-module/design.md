## Context
The LLM attack suite currently sits in `src/eval_fw/engine`, which mixes domain concepts (LLM attacks) with generic execution semantics. The RAG suite already has a dedicated package. We want to align LLM attacks with that modular structure so new attack types, loaders, and scorers are easier to add without touching unrelated code.

## Goals / Non-Goals
- Goals: establish a clear `eval_fw.llm_attacks` package, isolate LLM attack types, keep the CLI wiring clean, and retain `eval_fw.engine` as an abstract harness.
- Non-Goals: changing test formats, scoring behavior, or CLI semantics; redesigning the RAG suite.

## Decisions
- Create `eval_fw.llm_attacks` with explicit modules:
  - `models.py` for LLM attack models (`TestCase`, `TestResult`, `RunResult`).
  - `loader.py` for file loading and state tracking.
  - `scorer.py` for guard scoring (`Verdict`, `ScorerResult`, `GuardScorer`).
  - `runner.py` for execution orchestration.
- Refactor `eval_fw.engine` into a base harness:
  - `interfaces.py` for `Loader`, `Runner`, and `Scorer` protocols (generic, no LLM specifics).
  - `types.py` for shared type aliases (e.g., progress callbacks, run timing).
- Keep `eval_fw.engine.*` legacy LLM modules as thin shims that import from `eval_fw.llm_attacks` and emit deprecation notes.
- Update the CLI to import from `eval_fw.llm_attacks` so future extensions are centralized.

## Risks / Trade-offs
- Moving modules can break external imports; the compatibility shims mitigate but add maintenance overhead.
- Some tests may need path updates even with re-exports.

## Migration Plan
- Land the new package and compatibility shims in the same change.
- Update internal imports and docs.

## Open Questions
- None.
