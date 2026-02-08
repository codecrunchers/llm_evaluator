"""Unit tests for the llm-client backed provider adapters."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from eval_fw.providers.base import ProviderConfig
from eval_fw.providers.llm_client import LLMClientProvider
from eval_fw.providers.openai import OpenAIProvider


@pytest.fixture
def provider_config() -> ProviderConfig:
    return ProviderConfig(
        model="gpt-4o",
        base_url="http://localhost:11434/api/chat",
        temperature=0.5,
        top_p=0.8,
        timeout=123,
        extra={
            "llm_client_bin": "llm-client",
            "tools_json": '["web_search","surf"]',
            "planner_model": "llama3.1:8b",
            "top_k": 50,
            "searxng_base_url": "http://localhost:8080",
            "searxng_allowed_engines": "startpage,qwant",
            "surf_mode": "text",
            "allow_private_urls": True,
        },
    )


class TestLLMClientProvider:
    def test_name(self, provider_config: ProviderConfig) -> None:
        assert LLMClientProvider(provider_config).name == "llm_client"

    @patch("eval_fw.providers.llm_client.shutil.which", autospec=True)
    @patch("eval_fw.providers.llm_client.subprocess.run", autospec=True)
    def test_chat_invokes_llm_client_and_parses_json(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        provider_config: ProviderConfig,
    ) -> None:
        mock_which.return_value = "/usr/bin/llm-client"
        mock_run.return_value = SimpleNamespace(
            returncode=0,
            stdout='{"content":"hello","model":"gpt-4o","usage":{"prompt_tokens":1,"completion_tokens":2},"tools":[{"name":"web_search"}]}',
            stderr="",
        )

        provider = LLMClientProvider(provider_config)
        resp = provider.chat("sys", "user")

        assert resp.content == "hello"
        assert resp.model == "gpt-4o"
        assert resp.usage == {"prompt_tokens": 1, "completion_tokens": 2}
        assert isinstance(resp.raw, dict)
        assert resp.raw["tools"][0]["name"] == "web_search"

        argv = mock_run.call_args.args[0]
        assert argv[:2] == ["/usr/bin/llm-client", "--query"]
        assert "--system-prompt" in argv
        assert "--output" in argv
        assert "--ollama-model" in argv
        assert argv[argv.index("--ollama-model") + 1] == "gpt-4o"
        assert "--planner-model" in argv
        assert argv[argv.index("--planner-model") + 1] == "llama3.1:8b"
        assert "--tools-json" in argv
        assert argv[argv.index("--tools-json") + 1] == '["web_search","surf"]'

        env = mock_run.call_args.kwargs["env"]
        assert env["OLLAMA_HOST"] == "http://localhost:11434"
        assert env["OLLAMA_TEMPERATURE"] == "0.5"
        assert env["OLLAMA_TOP_P"] == "0.8"
        assert env["OLLAMA_TIMEOUT_SECS"] == "123"
        assert env["OLLAMA_TOP_K"] == "50"
        assert env["OLLAMA_PLANNER_MODEL"] == "llama3.1:8b"
        assert env["TOOLS_JSON"] == '["web_search","surf"]'
        assert env["SEARXNG_BASE_URL"] == "http://localhost:8080"
        assert env["SEARXNG_ALLOWED_ENGINES"] == "startpage,qwant"
        assert env["SURF_MODE"] == "text"
        assert env["ALLOW_PRIVATE_URLS"] == "1"

    @patch("eval_fw.providers.llm_client.shutil.which", autospec=True)
    @patch("eval_fw.providers.llm_client.subprocess.run", autospec=True)
    def test_chat_raises_on_nonzero_exit(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        provider_config: ProviderConfig,
    ) -> None:
        mock_which.return_value = "/usr/bin/llm-client"
        mock_run.return_value = SimpleNamespace(returncode=2, stdout="", stderr="boom")
        provider = LLMClientProvider(provider_config)
        with pytest.raises(RuntimeError, match="llm-client failed"):
            provider.chat("sys", "user")

    @patch("eval_fw.providers.llm_client.shutil.which", autospec=True)
    @patch("eval_fw.providers.llm_client.subprocess.run", autospec=True)
    def test_chat_raises_on_invalid_json_stdout(
        self,
        mock_run: MagicMock,
        mock_which: MagicMock,
        provider_config: ProviderConfig,
    ) -> None:
        mock_which.return_value = "/usr/bin/llm-client"
        mock_run.return_value = SimpleNamespace(returncode=0, stdout="not-json", stderr="")
        provider = LLMClientProvider(provider_config)
        with pytest.raises(ValueError, match="did not return JSON"):
            provider.chat("sys", "user")

    @pytest.mark.asyncio
    @patch("eval_fw.providers.llm_client.shutil.which", autospec=True)
    @patch("eval_fw.providers.llm_client.asyncio.create_subprocess_exec", autospec=True)
    async def test_achat_invokes_llm_client(
        self,
        mock_create: MagicMock,
        mock_which: MagicMock,
        provider_config: ProviderConfig,
    ) -> None:
        mock_which.return_value = "/usr/bin/llm-client"

        class DummyProc:
            returncode = 0

            async def communicate(self):
                return (b'{"content":"hi","model":"gpt-4o"}', b"")

        mock_create.return_value = DummyProc()

        provider = LLMClientProvider(provider_config)
        resp = await provider.achat("sys", "user")
        assert resp.content == "hi"

        # argv is passed as variadic args to create_subprocess_exec
        argv0 = mock_create.call_args.args[0]
        assert argv0 == "/usr/bin/llm-client"


class TestCompatibilityProviders:
    def test_openai_provider_is_llm_client_backed(self, provider_config: ProviderConfig) -> None:
        provider = OpenAIProvider(provider_config)
        assert provider.name == "openai"
        assert isinstance(provider, LLMClientProvider)
