## MODIFIED Requirements

### Requirement: LLM Provider Abstraction
The system SHALL support LLM invocation through a unified provider interface, and SHALL delegate the actual LLM network/tool execution to the external `llm-client` binary.

#### Scenario: Configure `llm-client` provider
- **WHEN** user configures `target.type: llm_client` (or `ollama` alias) in `config.yaml`
- **THEN** the system invokes `llm-client` for each `chat`/`achat` request
- **AND** passes `system_prompt` and `user_prompt` to `llm-client`
- **AND** records the structured JSON stdout as the model reply metadata

#### Scenario: Configure legacy OpenAI provider type (aliased)
- **WHEN** user configures `target.type: openai` in `config.yaml`
- **THEN** the system treats it as an alias of `llm_client`
- **AND** invokes `llm-client` (no OpenAI SDK usage)

#### Scenario: Configure legacy Anthropic provider type (aliased)
- **WHEN** user configures `target.type: anthropic` in `config.yaml`
- **THEN** the system treats it as an alias of `llm_client`
- **AND** invokes `llm-client` (no Anthropic SDK usage)

#### Scenario: Tools disabled by default
- **WHEN** user does not configure `tools_json` for the provider
- **THEN** the system SHALL NOT enable any `llm-client` tools

#### Scenario: Tools enabled explicitly
- **WHEN** user configures `target.extra.tools_json` (or equivalent) with a valid JSON tool list
- **THEN** the system enables those tools for `llm-client` by passing `TOOLS_JSON`
- **AND** the run proceeds with tool calling subject to `llm-client` guardrails

## REMOVED Requirements

### Requirement: In-process cloud-provider SDK invocation (OpenAI/Anthropic)
**Reason**: LLM invocation is delegated to `llm-client`, and this project no longer embeds OpenAI/Anthropic SDKs.
**Migration**: Keep existing `type: openai` / `type: anthropic` configs, but they are treated as aliases that route through `llm-client`.

#### Scenario: Legacy cloud provider types do not use SDKs
- **WHEN** user configures `type: openai` or `type: anthropic`
- **THEN** the system invokes `llm-client` and does not call any vendor SDKs

## ADDED Requirements

### Requirement: `llm-client` discovery and explicit override
The system SHALL locate `llm-client` on PATH by default, and SHALL support an explicit override via provider configuration.

#### Scenario: `llm-client` missing fails fast
- **WHEN** the configured `llm-client` binary is not found or not executable
- **THEN** the system fails the run with a clear error message before executing test cases

### Requirement: Provider config to `llm-client` mapping
The system SHALL map evaluator provider configuration to `llm-client` configuration using environment variables and/or supported CLI flags.

#### Scenario: Base URL mapping to `OLLAMA_HOST`
- **WHEN** provider `base_url` is set to an Ollama chat endpoint URL (e.g., ending in `/api/chat`)
- **THEN** the system strips the path and sets `OLLAMA_HOST` to the host root for `llm-client`

#### Scenario: Timeout mapping
- **WHEN** provider `timeout` is configured
- **THEN** the system sets `OLLAMA_TIMEOUT_SECS` accordingly for `llm-client`

### Requirement: Structured JSON output from `llm-client`
The system SHALL invoke `llm-client` in JSON output mode and SHALL parse stdout as JSON to populate response metadata.

#### Scenario: Tool outputs are preserved in raw metadata
- **WHEN** tools are enabled for a provider
- **THEN** the system records any tool outputs/traces emitted by `llm-client` into `LLMResponse.raw`
