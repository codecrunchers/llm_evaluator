## Why
The CLI currently splits LLM attack runs and RAG attack runs into `eval-fw run` and `eval-fw rag-run`, while the configuration always requires a `target` provider even for RAG-only execution. This makes RAG setups noisy and confusing. A single entrypoint that dispatches based on config removes the mismatch between commands and configuration.

## What Changes
- **BREAKING**: Replace the dedicated `eval-fw rag-run` command with a unified `eval-fw run` flow that selects LLM vs RAG attack execution from config (no alias).
- Introduce a required `run.mode` configuration field (`llm_attacks` or `rag_attacks`) to control which runner executes.
- Make provider validation conditional on `run.mode` (target required for `llm_attacks`, optional for `rag_attacks`).
- Update CLI help text, documentation, and config examples to reflect the unified command.

## Impact
- Affected specs: core
- Affected code: `src/eval_fw/cli/main.py`, `src/eval_fw/config/settings.py`, `config.llm.yaml`, `config.rag-attack.yaml`, `README.md`, tests for CLI/config validation
