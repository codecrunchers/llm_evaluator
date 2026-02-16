## 1. Specification
- [x] 1.1 Add new `mutation` capability spec covering shared loop, adapter interface, and eventing
- [x] 1.2 Update `rag-security` spec to require RAG mutation via shared mutation tool (behavior-preserving)
- [x] 1.3 Update `core` spec to define per-suite mutator enablement semantics

## 2. Implementation
- [x] 2.1 Create `src/eval_fw/mutation/` module (config, loop, models, adapter interfaces)
- [x] 2.2 Refactor `src/eval_fw/rag/runner.py` to use mutation tool via a RAG adapter
- [x] 2.3 Add optional `llm_attacks` integration (adapter + runner wiring), gated by config
- [x] 2.4 Update config parsing (`src/eval_fw/config/settings.py`) to support `mutator.enabled_for` with backward-compatible defaults
- [x] 2.5 Update CLI wiring and warnings (`src/eval_fw/cli/main.py`)
- [x] 2.6 Update example configs (`config.llm.yaml`, `config.rag-attack.yaml`) and docs (`README.md`)

## 3. Tests
- [x] 3.1 Unit tests for mutation loop stopping logic (threshold + plateau)
- [x] 3.2 Unit tests for RAG adapter integration (uses scorer score_value; preserves stop behavior)
- [x] 3.3 Unit tests for LLM adapter integration (score mapping; gating via enabled_for)

## 4. Validation
- [x] 4.1 Run `python -m compileall -q src`
- [x] 4.2 Run targeted pytest for suites touched (`tests/test_rag.py`, `tests/test_llm_attacks.py` if added)
- [x] 4.3 Run `openspec validate refactor-mutator-into-shared-tool --strict`
