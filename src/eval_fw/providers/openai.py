"""Compatibility provider for historical `type: openai` configs.

This no longer uses the OpenAI Python SDK. It routes through `llm-client`.
"""

from eval_fw.providers.llm_client import LLMClientProvider


class OpenAIProvider(LLMClientProvider):
    @property
    def name(self) -> str:  # pragma: no cover
        return "openai"

