## ADDED Requirements

### Requirement: Per-Suite Mutator Enablement
The system SHALL support enabling the mutator per evaluation suite so the same mutator configuration can be reused across suites without changing suite behavior by default.

#### Scenario: Backward-compatible default for RAG
- **GIVEN** `mutator.enabled` is true and `mutator.enabled_for` is not set
- **WHEN** the user runs `run.mode=rag_attacks`
- **THEN** mutation is enabled for the run
- **AND** behavior matches the legacy RAG-only mutator behavior

#### Scenario: Mutator disabled for LLM attacks by default
- **GIVEN** `mutator.enabled` is true and `mutator.enabled_for` is not set
- **WHEN** the user runs `run.mode=llm_attacks`
- **THEN** mutation does not run
- **AND** the CLI emits a warning that mutator settings are ignored unless enabled for `llm_attacks`

#### Scenario: Explicitly enable mutator for LLM attacks
- **GIVEN** `mutator.enabled` is true
- **AND** `mutator.enabled_for` includes `llm_attacks`
- **WHEN** the user runs `run.mode=llm_attacks`
- **THEN** the LLM attack runner invokes the shared mutation tool for supported tests

