## 1. Implementation
- [x] 1.1 Add parsing/validation for `run.mode` (required; error when missing).
- [x] 1.2 Update `eval-fw run` to dispatch to the LLM attacks or RAG attacks runner based on `run.mode` and route CLI overrides appropriately.
- [x] 1.3 Remove `eval-fw rag-run`, with a clear migration path in docs.
- [x] 1.4 Make config validation conditional: `target` required for LLM attack runs, optional for RAG attack runs; keep guard required for both.
- [x] 1.5 Update `config.llm.yaml`, `config.rag-attack.yaml`, and `README.md` to show the unified command and new `run.mode`.
- [x] 1.6 Add or update tests for config validation and CLI dispatch (LLM attack + RAG attack cases).
