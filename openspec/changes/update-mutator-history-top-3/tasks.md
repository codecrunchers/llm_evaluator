## 1. Implementation
- [ ] 1.1 Update mutator payload construction to include only the top 3 scored attempts.
- [ ] 1.2 Apply the same selection logic in both RAG and LLM attack mutation adapters.
- [ ] 1.3 Preserve existing payload fields for each history entry (`prompt`, `response`, `score`).

## 2. Validation
- [ ] 2.1 Add or update adapter tests to verify history is capped to 3 entries.
- [ ] 2.2 Add or update tests to verify selected entries are the highest-scoring attempts.
- [ ] 2.3 Run targeted mutation-related tests.
- [ ] 2.4 Run `npx openspec validate update-mutator-history-top-3 --strict`.
