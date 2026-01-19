## MODIFIED Requirements

### Requirement: CLI Interface
The system SHALL expose the LLM attack suite implementation through a dedicated module boundary while preserving existing CLI behavior.

#### Scenario: CLI runs LLM attacks via new module
- **WHEN** user executes `eval-fw run --config config.yaml` with `run.mode` set to `llm_attacks`
- **THEN** the system runs the LLM attack suite via `eval_fw.llm_attacks`
- **AND** produces the same results and reports as before

## ADDED Requirements

### Requirement: LLM attacks module boundary
The system SHALL provide LLM attack components under `eval_fw.llm_attacks` with stable imports for loaders, runners, and scorers.

#### Scenario: Import LLM attack runner
- **WHEN** a developer imports `eval_fw.llm_attacks.runner.TestRunner`
- **THEN** the import succeeds and exposes the LLM attack runner

### Requirement: Engine base harness
The system SHALL expose abstract execution interfaces under `eval_fw.engine` for shared runner/scorer/loader behavior.

#### Scenario: Import engine interfaces
- **WHEN** a developer imports `eval_fw.engine.interfaces.Runner`
- **THEN** the import succeeds and provides an abstract runner interface

### Requirement: Legacy engine shims
The system SHALL provide deprecated `eval_fw.engine.*` shims for LLM attack modules that resolve to `eval_fw.llm_attacks` to avoid breaking existing imports.

#### Scenario: Legacy runner import continues to work
- **WHEN** a developer imports `eval_fw.engine.runner.TestRunner`
- **THEN** the import succeeds and resolves to the LLM attack runner implementation
