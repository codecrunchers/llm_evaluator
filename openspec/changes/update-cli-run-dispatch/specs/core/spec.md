## MODIFIED Requirements

### Requirement: CLI Interface
The system SHALL provide a command-line interface for running security evaluations via a single `eval-fw run` entrypoint.

#### Scenario: Run LLM attacks evaluation from config
- **WHEN** user executes `eval-fw run --config config.yaml` with `run.mode` set to `llm_attacks`
- **THEN** the system executes the LLM attack test suite defined by `tests_path` (or CLI override)
- **AND** displays progress to stdout
- **AND** generates reports on completion

#### Scenario: Run RAG evaluation from config
- **WHEN** user executes `eval-fw run --config config.yaml` with `run.mode` set to `rag_attacks`
- **THEN** the system executes the RAG test suite defined by `tests_path` (or CLI override)
- **AND** generates RAG reports on completion

## ADDED Requirements

### Requirement: Run mode configuration
The system SHALL accept a top-level `run.mode` configuration value to select `llm_attacks` or `rag_attacks`, and SHALL reject configurations that omit it.

#### Scenario: Missing run mode fails validation
- **WHEN** `run.mode` is absent in the configuration
- **THEN** the system fails validation with a clear error message

### Requirement: Mode-specific provider validation
The system SHALL validate providers based on `run.mode`: `guard` is always required, `target` required only for `llm_attacks`, and `rag` configuration required only for `rag_attacks`.

#### Scenario: RAG run without target
- **WHEN** `run.mode` is `rag_attacks` and the configuration omits `target`
- **THEN** the configuration validation succeeds if `guard` and `rag` settings are present

#### Scenario: LLM attacks run requires target
- **WHEN** `run.mode` is `llm_attacks` and the configuration omits `target`
- **THEN** the configuration validation fails with a clear error message
