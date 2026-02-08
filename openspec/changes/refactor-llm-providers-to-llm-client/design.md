## Context
`eval-fw` currently calls LLMs directly via:
- `openai` Python SDK
- `anthropic` Python SDK
- direct HTTP POSTs to Ollama `/api/chat` via `httpx`

This makes provider behavior inconsistent, increases dependency and credential handling complexity, and complicates adding controlled “tool calling” (web search / URL fetch) in a safe, opt-in way.

`llm-client` already implements:
- Ollama `/api/chat` invocation
- optional, opt-in tool calling (`web_search`, `surf`) with guardrails
- bounded tool loops and evidence-pack synthesis

This change makes `llm-client` the single implementation of “how to talk to an LLM” and turns `eval-fw` into a pure evaluation orchestrator.

## Goals / Non-Goals
- Goals:
  - Remove direct LLM network calling and vendor SDKs from `eval-fw`
  - Keep the existing evaluation engine API stable (`LLMProvider.chat/achat`)
  - Make `llm-client` discoverable via PATH by default, with an explicit config override
  - Keep tool usage safe-by-default (disabled unless explicitly configured)
  - Preserve async concurrency behavior by using async subprocess execution
  - Assume a structured JSON output mode from `llm-client` (e.g., `--output json`) that includes tool outputs and usage, so reports can retain rich metadata.
- Non-Goals:
  - Implementing or validating cloud-provider APIs in `eval-fw` (the evaluator treats model identifiers as opaque strings and passes them through)
  - Adding new evaluator-level tools; tool calling remains inside `llm-client`
  - Redesigning attack/scoring logic

## Decisions
### Decision: Integrate via CLI subprocess (not Rust library)
This repo is Python; calling the `llm-client` binary via subprocess avoids:
- adding a Rust extension / FFI surface
- embedding tool/network behavior directly into the Python process

Future option (out of scope): provide a small Python wrapper package or gRPC sidecar if process-spawn overhead becomes a bottleneck.

### Decision: Provider mapping and compatibility
- Introduce provider type `llm_client`.
- Treat provider type `ollama` as an alias of `llm_client` for a migration window (so existing configs keep working).
- Treat legacy provider types `openai` and `anthropic` as aliases of `llm_client` (config compatibility), without using vendor SDKs.
  - `api_key` fields (if present) are ignored by the evaluator transport layer in this flow.

### Decision: Model identifiers
The evaluator will pass the configured `model` string through to `llm-client` (via `OLLAMA_MODEL`) and will not attempt to validate it.
This assumes any provided model identifier (including OpenAI-style names) will work with the configured endpoint.

### Decision: Configuration mapping
We keep the existing provider schema shape and use `extra` for `llm-client`-specific options to minimize config churn.

Mapping:
- `ProviderConfig.model` -> `OLLAMA_MODEL` (or CLI `--ollama-model` if supported)
- `ProviderConfig.base_url`:
  - if unset: do not set `OLLAMA_HOST` (allow `llm-client` default)
  - if set to `http(s)://host:port/api/chat`: strip `/api/chat` and set `OLLAMA_HOST=http(s)://host:port`
  - if set to `http(s)://host:port`: set `OLLAMA_HOST` as-is
- `ProviderConfig.temperature` -> `OLLAMA_TEMPERATURE`
- `ProviderConfig.top_p` -> `OLLAMA_TOP_P`
- `ProviderConfig.timeout` (seconds) -> `OLLAMA_TIMEOUT_SECS`
- `ProviderConfig.extra` keys (new conventions):
  - `llm_client_bin`: explicit path/name of the `llm-client` binary (default `llm-client`)
  - `tools_json`: passed as `TOOLS_JSON` (string; valid JSON)
  - `planner_model`: passed as `OLLAMA_PLANNER_MODEL`
  - `top_k`: passed as `OLLAMA_TOP_K`
  - `searxng_base_url`: passed as `SEARXNG_BASE_URL`
  - `searxng_allowed_engines`: passed as `SEARXNG_ALLOWED_ENGINES`
  - `surf_mode`: passed as `SURF_MODE`
  - `allow_private_urls`: if truthy, set `ALLOW_PRIVATE_URLS=1`

Tool usage is disabled unless `tools_json` is provided (aligns with `llm-client` safe-by-default model).

### Decision: Response shape
Assume `llm-client` is invoked in JSON output mode (e.g., `--output json`) and prints a single JSON object on stdout. The evaluator will:
- populate `LLMResponse.content` from the JSON `content` (or equivalent) field
- populate `LLMResponse.model` from the JSON `model` field (or configured model as fallback)
- populate `LLMResponse.usage` from the JSON `usage` object
- populate `LLMResponse.raw` with the full parsed JSON, including any tool outputs/traces included by `llm-client`

If JSON output is requested but stdout is not valid JSON, the provider call fails (so consumers do not silently treat structured output as plain text).

### Decision: Mutator JSON behavior
The current Ollama adapter has special-casing that attempts to parse JSON user prompts and re-wrap them.
When switching to `llm-client`, we will send prompts verbatim (system prompt + user prompt), and any JSON prompt is treated as plain text unless the model chooses to interpret it.

This is a behavior change; it is acceptable because:
- it removes surprising prompt rewriting
- it avoids dropping fields (current code discards `seed_prompt`)

If a specific mutator model requires the prior wrapping behavior, we can re-introduce it at the mutator prompt construction layer (not inside the transport/provider).

## Risks / Trade-offs
- Performance: spawning a subprocess per LLM call is slower than in-process SDK calls; concurrency limits and async execution mitigate this for the evaluator use case.
- Debuggability: without structured metadata, token usage and model-reported fields are not available in reports.

## Migration Plan
1. Land `llm_client` provider and make `ollama` an alias.
2. Update example configs and docs to use `type: llm_client` and `extra.tools_json` when needed.
3. Remove `openai`/`anthropic` providers and dependencies, update tests.


