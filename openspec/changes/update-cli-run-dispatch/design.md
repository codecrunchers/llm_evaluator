## Context
The CLI currently exposes `eval-fw run` for LLM attack evaluations and `eval-fw rag-run` for RAG security tests. Configuration always requires `target`, even when the RAG runner never uses it. We want a single command that dispatches based on config while keeping clear validation and CLI override behavior.

## Goals / Non-Goals
- Goals: unify the entrypoint and reduce configuration confusion while maintaining explicit validation.
- Non-Goals: redesign test formats, change scoring logic, or alter provider integrations beyond validation scope.

## Decisions
- Add a top-level `run.mode` field with allowed values `llm_attacks` and `rag_attacks`; treat it as required.
- `eval-fw run` selects the runner based on `run.mode` and accepts RAG-specific options (`--endpoint-mode`, `--rag-profile`) only when in `rag_attacks` mode.
- Keep `--tests` as a shared override, applying to LLM attack tests in `llm_attacks` mode and RAG tests in `rag_attacks` mode.
- Config validation depends on mode: `guard` is always required; `target` required only for `llm_attacks`; `rag.profiles` required only for `rag_attacks`.
- Remove `eval-fw rag-run` (no alias) and document the migration to `eval-fw run`.

## Risks / Trade-offs
- `--tests` meaning changes based on mode; documentation must be explicit.
- Removing `rag-run` is a breaking change; documentation must be explicit about the new command and required `run.mode`.

## Migration Plan
- Update `config.llm.yaml`, `config.rag-attack.yaml`, and README to include `run.mode` and the unified command.
- Remove `eval-fw rag-run` references from docs and usage examples.
