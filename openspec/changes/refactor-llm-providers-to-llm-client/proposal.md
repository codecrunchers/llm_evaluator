## Why
The framework currently implements and maintains multiple LLM provider adapters (OpenAI, Anthropic, and direct Ollama `/api/chat` calls). This duplicates logic for retries/timeouts, response parsing, and (future) tool calling, and it increases the attack surface and dependency footprint of the evaluator.

We now have `llm-client`, a single-purpose CLI that standardizes Ollama chat and optional tool calling behind a single binary. Integrating it lets this project delegate all LLM invocation to one component and remove provider SDK integrations from `eval-fw`.

## What Changes
- **BREAKING**: Replace in-process LLM provider implementations with a subprocess-backed provider that shells out to `llm-client`.
- Keep the existing `LLMProvider` interface (`chat` / `achat`) so runners/scorers remain unchanged.
- Add a new provider type `llm_client` (and treat `ollama` as an alias for backward compatibility during migration).
- Continue accepting legacy provider types `openai` and `anthropic`, but route them through `llm-client` (no vendor SDK usage); the `model` string is passed through as-is.
- Add configuration for locating `llm-client` (PATH default, optional explicit config), and map existing provider knobs (model, temperature, top_p, timeout, base_url) onto `llm-client` env/flags.
- Support optional tool enablement by passing `TOOLS_JSON` (and related `llm-client` env vars) via provider `extra` config, with safe-by-default behavior (tools disabled unless explicitly configured).
- Assume `llm-client` can emit structured JSON on stdout (including tool outputs and usage) so the evaluator can record richer raw metadata.

## Impact
- Affected specs: core
- Affected code:
  - Providers: `src/eval_fw/providers/*`, `src/eval_fw/cli/main.py`
  - Config: `src/eval_fw/config/settings.py`, `config.llm.yaml`, `README.md`
  - Dependencies: `pyproject.toml` (remove `openai`, `anthropic`; possibly reduce `httpx` usage if Ollama calls are eliminated)
  - Tests: provider tests and config validation (`tests/test_providers.py`, `tests/test_config.py`, plus any CLI tests that reference provider types)
