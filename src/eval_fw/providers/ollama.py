"""Compatibility provider for historical `type: ollama` configs.

This no longer performs direct HTTP calls. It routes through `llm-client`.
"""

from eval_fw.providers.llm_client import LLMClientProvider


class OllamaProvider(LLMClientProvider):
    @property
    def name(self) -> str:  # pragma: no cover
        return "ollama"

