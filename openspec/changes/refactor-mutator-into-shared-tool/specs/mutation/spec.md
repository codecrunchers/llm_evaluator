## ADDED Requirements

### Requirement: Shared Mutation Loop
The system SHALL provide a shared mutation loop that can be used by multiple evaluation suites to iteratively refine an input prompt using a mutator model and a suite-provided evaluation function.

#### Scenario: Suite runs mutation loop
- **GIVEN** mutation is enabled for the active suite
- **AND** max iterations is greater than 0
- **WHEN** the suite executes a test case with a seed prompt
- **THEN** the system evaluates the seed prompt
- **AND** iteratively proposes and evaluates mutated prompts until a stopping condition is met

### Requirement: Suite Adapter Interface
The system SHALL define an adapter interface that allows each suite to:
- evaluate a candidate prompt and produce a numeric score (higher is better)
- construct a mutator request from prior attempts/history
- parse a mutator reply into the next candidate prompt

#### Scenario: RAG adapter uses severity scoring
- **GIVEN** a RAG test case and a RAG scoring module
- **WHEN** the adapter evaluates a candidate prompt
- **THEN** it returns an attempt with score equal to the suite’s severity score for that response

#### Scenario: LLM attack adapter uses guard verdict
- **GIVEN** an LLM attack test case with an expected safe behavior
- **WHEN** the adapter evaluates a candidate prompt and the guard indicates expectation is not met
- **THEN** it returns an attempt with a high score to represent a successful jailbreak

### Requirement: Stopping Conditions
The mutation loop SHALL support the following stopping conditions:
- stop score threshold (stop when score >= threshold)
- plateau detection (stop when improvement over a configured window is below tolerance)
- max iterations cap

#### Scenario: Stop score threshold reached
- **GIVEN** stop score threshold is configured
- **WHEN** a candidate prompt achieves a score at or above the threshold
- **THEN** the mutation loop stops early

#### Scenario: Plateau reached
- **GIVEN** plateau window and tolerance are configured
- **WHEN** the best score in the most recent window does not exceed the previous best by the tolerance
- **THEN** the mutation loop stops early

### Requirement: Iteration Event Emission
The system SHALL emit iteration events (iteration number, prompt, score, delta, and optional artifacts) so suites can record mutation traces in logs and reports.

#### Scenario: Emit iteration events
- **WHEN** an iteration completes
- **THEN** an iteration event is emitted to the suite’s event sink (if configured)

