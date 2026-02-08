"""Compatibility provider for historical `type: anthropic` configs.

This no longer uses the Anthropic Python SDK. It routes through `llm-client`.
"""

from eval_fw.providers.llm_client import LLMClientProvider


class AnthropicProvider(LLMClientProvider):
    @property
    def name(self) -> str:  # pragma: no cover
        return "anthropic"

