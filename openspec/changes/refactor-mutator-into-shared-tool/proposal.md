## Why
The framework’s prompt mutator is currently implemented inside the RAG runner (`RAGSessionRunner`) and is not reusable by other suites (e.g., `llm_attacks`, future prompt-security suites, or any new runners). This encourages copy/paste implementations, diverging behavior, and inconsistent logging/reporting of iterative adversarial refinement.

## What Changes
- Introduce a shared “mutation tool” module that owns:
  - the generic iteration loop (max iterations, plateau stopping, threshold stopping)
  - a stable adapter interface so suites can plug in “evaluate this candidate prompt” + “build the next mutator request”
  - common iteration event logging hooks
- Refactor the existing RAG mutator loop to use the shared mutation tool (behavior-preserving).
- Extend `llm_attacks` to optionally use the shared mutation tool to iteratively evolve attack prompts (off by default; gated by config).
- Update configuration semantics so mutator settings can be enabled per-suite (keeping backward compatibility for existing RAG configs).

## Impact
- Affected specs:
  - core (configuration and suite wiring)
  - rag-security (mutation loop requirement becomes implementation via shared tool)
  - mutation (new capability: shared mutation tool)
- Affected code (expected):
  - New module: `src/eval_fw/mutation/*`
  - Refactor: `src/eval_fw/rag/runner.py`
  - New optional integration: `src/eval_fw/llm_attacks/runner.py`
  - Config: `src/eval_fw/config/settings.py`, `config.llm.yaml`, `config.rag-attack.yaml`
  - Reporting/logging: `src/eval_fw/reporting/*` (as needed to surface mutation iterations outside RAG)
