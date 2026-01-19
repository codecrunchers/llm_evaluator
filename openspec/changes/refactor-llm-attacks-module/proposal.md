## Why
LLM attack logic lives under `src/eval_fw/engine`, which is a historical artifact and makes the suite feel monolithic and less consistent with the RAG package. We want a clearer, modular package boundary for LLM attacks while keeping `eval_fw.engine` as an abstract harness for shared execution concepts.

## What Changes
- Introduce a dedicated `eval_fw.llm_attacks` package and migrate LLM-specific components (test models, loader, guard scorer, runner) into it.
- Refactor `eval_fw.engine` into an abstract harness (interfaces/protocols and shared execution types).
- Update internal imports (CLI/reporting/tests) to use the new package.
- Provide compatibility shims for legacy `eval_fw.engine.*` LLM modules with deprecation notes.
- Document the LLM attacks package structure and extension points.

## Impact
- Affected specs: core
- Affected code: `src/eval_fw/engine/*`, `src/eval_fw/cli/main.py`, reporting modules, tests, documentation
