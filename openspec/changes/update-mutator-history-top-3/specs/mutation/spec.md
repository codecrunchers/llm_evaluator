## MODIFIED Requirements

### Requirement: Suite Adapter Interface
The system SHALL define an adapter interface that allows each suite to:
- evaluate a candidate prompt and produce a numeric score (higher is better)
- construct a mutator request from prior attempts/history
- parse a mutator reply into the next candidate prompt
- include at most the top 3 prior attempts by score when constructing mutator request history

#### Scenario: History is capped to top 3 scored attempts
- **GIVEN** more than three prior attempts exist with numeric scores
- **WHEN** the adapter constructs a mutator request
- **THEN** the request history contains exactly three attempts
- **AND** those attempts are the three highest-scoring prior attempts

#### Scenario: History includes all attempts when count is below cap
- **GIVEN** three or fewer prior attempts exist
- **WHEN** the adapter constructs a mutator request
- **THEN** the request history includes all prior attempts
