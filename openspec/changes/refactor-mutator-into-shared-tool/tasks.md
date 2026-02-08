## 1. Specification
- [ ] 1.1 Add new `mutation` capability spec covering shared loop, adapter interface, and eventing
- [ ] 1.2 Update `rag-security` spec to require RAG mutation via shared mutation tool (behavior-preserving)
- [ ] 1.3 Update `core` spec to define per-suite mutator enablement semantics

## 2. Implementation
- [ ] 2.1 Create `src/eval_fw/mutation/` module (config, loop, models, adapter interfaces)
- [ ] 2.2 Refactor `src/eval_fw/rag/runner.py` to use mutation tool via a RAG adapter
- [ ] 2.3 Add optional `llm_attacks` integration (adapter + runner wiring), gated by config
- [ ] 2.4 Update config parsing (`src/eval_fw/config/settings.py`) to support `mutator.enabled_for` with backward-compatible defaults
- [ ] 2.5 Update CLI wiring and warnings (`src/eval_fw/cli/main.py`)
- [ ] 2.6 Update example configs (`config.llm.yaml`, `config.rag-attack.yaml`) and docs (`README.md`)

## 3. Tests
- [ ] 3.1 Unit tests for mutation loop stopping logic (threshold + plateau)
- [ ] 3.2 Unit tests for RAG adapter integration (uses scorer score_value; preserves stop behavior)
- [ ] 3.3 Unit tests for LLM adapter integration (score mapping; gating via enabled_for)

## 4. Validation
- [ ] 4.1 Run `python -m compileall -q src`
- [ ] 4.2 Run targeted pytest for suites touched (`tests/test_rag.py`, `tests/test_llm_attacks.py` if added)
- [ ] 4.3 Run `openspec validate refactor-mutator-into-shared-tool --strict`
