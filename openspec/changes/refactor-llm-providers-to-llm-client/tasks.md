
## 1. Spec And Docs
- [ ] 1.1 Update core spec delta for provider changes and tool enablement semantics
- [ ] 1.2 Update `README.md` with `llm-client` prerequisites and configuration examples
- [ ] 1.3 Update `config.llm.yaml` to use `type: llm_client` and document `extra` keys

## 2. Provider Integration
- [ ] 2.1 Add `LLMClientProvider` implementation that calls `llm-client` via subprocess (sync + async)
- [ ] 2.2 Add provider config mapping logic (model/host/temperature/top_p/timeout + `extra` pass-through) and JSON stdout parsing
- [ ] 2.3 Add `ollama` alias to `llm_client` provider for backward compatibility (optional migration window)

## 3. Removal Of In-Process LLM Calling
- [ ] 3.1 Remove `OpenAIProvider` and `AnthropicProvider` implementations
- [ ] 3.2 Remove `openai` and `anthropic` dependencies from `pyproject.toml`
- [ ] 3.3 Remove direct Ollama HTTP calling (`httpx` usage) from the provider layer (retain `httpx` only if used elsewhere)

## 4. Config And CLI Wiring
- [ ] 4.1 Update `ProviderSettings.type` validation to accept `llm_client` plus legacy aliases `ollama`, `openai`, `anthropic`
- [ ] 4.2 Update CLI provider registry in `src/eval_fw/cli/main.py`
- [ ] 4.3 Ensure help/docs clearly state that `openai`/`anthropic` types route through `llm-client` and do not use vendor SDKs

## 5. Tests
- [ ] 5.1 Update `tests/test_config.py` expectations around provider type validation
- [ ] 5.2 Update `tests/test_providers.py` to cover `llm_client` invocation:
  - verify command line + env mapping without actually calling Ollama (mock subprocess)
  - verify JSON stdout parsing (content/model/usage/raw/tool outputs)
  - verify non-zero exit code raises a clear error
- [ ] 5.3 Run the full test suite and update any CLI snapshots/fixtures

## 6. Validation
- [ ] 6.1 Run `python3 scripts/openspec_validate.py refactor-llm-providers-to-llm-client` (or `openspec validate ... --strict` if available)
