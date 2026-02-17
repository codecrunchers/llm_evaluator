## Why
Mutator requests currently include the full attempt history. As iterations grow, this creates oversized payloads that increase token usage, latency, and noise in the mutator context.

Each attempt already has a numeric score, so we can keep strong signal while reducing payload size by sending only the top-scoring attempts.

## What Changes
- Limit mutator request history to at most 3 prior attempts.
- Select history entries by highest score from available attempts.
- Keep the existing mutator payload schema (`prompt`, `response`, `score`) unchanged.
- Apply the cap consistently in suites that build mutator payload history via the shared mutation flow.

## Impact
- Affected specs: `mutation`
- Affected code:
  - `src/eval_fw/rag/runner.py`
  - `src/eval_fw/llm_attacks/runner.py`
  - `tests/test_rag.py`
  - `tests/test_llm_mutation.py`
