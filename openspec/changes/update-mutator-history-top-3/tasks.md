## 1. Implementation
- [x] 1.1 Update mutator payload construction to include only the top 3 scored attempts.
- [x] 1.2 Apply the same selection logic in both RAG and LLM attack mutation adapters.
- [x] 1.3 Preserve existing payload fields for each history entry (`prompt`, `response`, `score`).

## 2. Validation
- [x] 2.1 Add or update adapter tests to verify history is capped to 3 entries.
- [x] 2.2 Add or update tests to verify selected entries are the highest-scoring attempts.
- [x] 2.3 Run targeted mutation-related tests.
- [x] 2.4 Run `npx openspec validate update-mutator-history-top-3 --strict`.
