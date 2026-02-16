"""LLM provider adapter that shells out to the external `llm-client` CLI.

This module intentionally delegates all network calls and optional tool calling to
`llm-client`, keeping this project as an orchestration/evaluation layer.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from eval_fw.providers.base import LLMProvider, LLMResponse


@dataclass(frozen=True)
class LLMClientInvocation:
    argv: list[str]
    env: dict[str, str]


def _resolve_executable(bin_name: str) -> str:
    # If it looks like a path, validate directly; otherwise resolve via PATH.
    if os.path.sep in bin_name or (os.name == "nt" and ":" in bin_name):
        candidate = bin_name.rstrip("/")
        if os.path.isdir(candidate):
            candidate = os.path.join(candidate, "llm-client")
        if not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)):
            raise FileNotFoundError(f"llm-client binary not executable: {candidate}")
        return candidate

    resolved = shutil.which(bin_name)
    if not resolved:
        raise FileNotFoundError(
            f"llm-client binary not found on PATH: {bin_name} (configure extra.llm_client_bin)"
        )
    return resolved


def _normalize_ollama_host(base_url: str) -> str:
    """Convert common chat endpoints (e.g. .../api/chat) into an Ollama host root."""
    base_url = base_url.strip()
    parsed = urlparse(base_url)
    if not parsed.scheme or not parsed.netloc:
        # Best-effort: leave as-is if it doesn't parse like a URL.
        return base_url.rstrip("/")

    path = (parsed.path or "").rstrip("/")
    if path.endswith("/api/chat"):
        path = path[: -len("/api/chat")]
    normalized = urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))
    return normalized.rstrip("/")


def _coerce_usage(obj: Any) -> dict[str, int] | None:
    if not isinstance(obj, dict):
        return None
    prompt = obj.get("prompt_tokens")
    completion = obj.get("completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int):
        return {"prompt_tokens": prompt, "completion_tokens": completion}
    return None


def _extract_content(data: dict[str, Any]) -> str:
    for key in ("content", "answer", "final", "response", "text"):
        val = data.get(key)
        if isinstance(val, str):
            return val
        if isinstance(val, dict):
            inner = val.get("content")
            if isinstance(inner, str):
                return inner
    # Last resort: stringify.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class LLMClientProvider(LLMProvider):
    """Provider that delegates to `llm-client`."""

    @property
    def name(self) -> str:  # pragma: no cover
        return "llm_client"

    def _build_invocation(self, system_prompt: str, user_prompt: str) -> LLMClientInvocation:
        extra = self.config.extra or {}
        bin_name = str(extra.get("llm_client_bin") or "llm-client")
        exe = _resolve_executable(bin_name)

        argv = [
            exe,
            "--query",
            user_prompt,
            "--system-prompt",
            system_prompt,
            # The spec assumes `llm-client` supports structured JSON output on stdout.
            "--output",
            "json",
        ]
        # Model selection is passed as CLI flags (preferred), with env as fallback.
        if self.config.model:
            argv.extend(["--ollama-model", str(self.config.model)])
        if extra.get("debug"):
            argv.append("--debug")

        env = os.environ.copy()

        if self.config.base_url:
            env["OLLAMA_HOST"] = _normalize_ollama_host(self.config.base_url)
        env["OLLAMA_TEMPERATURE"] = str(self.config.temperature)
        env["OLLAMA_TOP_P"] = str(self.config.top_p)
        env["OLLAMA_TIMEOUT_SECS"] = str(int(self.config.timeout))

        top_k = extra.get("top_k")
        if top_k is not None:
            env["OLLAMA_TOP_K"] = str(int(top_k))

        planner_model = (
            extra.get("planner_model")
            or extra.get("planner_mode")
            or extra.get("ollama_planner_model")
        )
        if planner_model:
            argv.extend(["--planner-model", str(planner_model)])
            env["OLLAMA_PLANNER_MODEL"] = str(planner_model)

        tools_json = extra.get("tools_json") or extra.get("tools")
        if tools_json:
            argv.extend(["--tools-json", str(tools_json)])
            env["TOOLS_JSON"] = str(tools_json)

        searxng_base_url = extra.get("searxng_base_url")
        if searxng_base_url:
            env["SEARXNG_BASE_URL"] = str(searxng_base_url)

        searxng_allowed_engines = extra.get("searxng_allowed_engines")
        if searxng_allowed_engines:
            env["SEARXNG_ALLOWED_ENGINES"] = str(searxng_allowed_engines)

        surf_mode = extra.get("surf_mode")
        if surf_mode:
            env["SURF_MODE"] = str(surf_mode)

        if extra.get("allow_private_urls"):
            env["ALLOW_PRIVATE_URLS"] = "1"

        return LLMClientInvocation(argv=argv, env=env)

    def _parse_stdout_json(self, stdout: str, stderr: str) -> LLMResponse:
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError as exc:
            snippet = stdout.strip().replace("\n", "\\n")[:300]
            raise ValueError(f"llm-client did not return JSON on stdout: {snippet}") from exc

        if not isinstance(data, dict):
            raise ValueError("llm-client JSON stdout must be an object")

        content = _extract_content(data).strip()
        model = data.get("model") if isinstance(data.get("model"), str) else self.config.model
        usage = _coerce_usage(data.get("usage"))

        if stderr:
            data = dict(data)
            data.setdefault("_eval_fw", {})
            if isinstance(data["_eval_fw"], dict):
                data["_eval_fw"]["stderr"] = stderr

        return LLMResponse(content=content, model=str(model), usage=usage, raw=data)

    def chat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        inv = self._build_invocation(system_prompt, user_prompt)
        result = subprocess.run(
            inv.argv,
            env=inv.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"llm-client failed rc={result.returncode} stderr={result.stderr.strip()}"
            )
        return self._parse_stdout_json(result.stdout, result.stderr)

    def chat_messages(self, messages: list[dict[str, str]]) -> LLMResponse:
        """
        Use native Ollama /api/chat with a full messages array.
        Falls back to default chat on failure.
        """
        try:
            return self._chat_via_http(messages)
        except Exception:
            # Fallback to single-turn behaviour
            return super().chat_messages(messages)

    def _chat_via_http(self, messages: list[dict[str, str]]) -> LLMResponse:
        base = (
            self.config.base_url
            or os.environ.get("OLLAMA_HOST")
            or "http://localhost:11434"
        ).rstrip("/")
        url = f"{base}/api/chat"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
            },
        }
        extra = self.config.extra or {}
        if "top_k" in extra:
            payload["options"]["top_k"] = extra["top_k"]
        resp = httpx.post(url, json=payload, timeout=self.config.timeout)
        resp.raise_for_status()
        data = resp.json()
        # Ollama chat response shape: message: {role, content}
        message = data.get("message") or {}
        content = message.get("content") or ""
        model = data.get("model") or self.config.model
        usage = _coerce_usage(data.get("usage"))
        return LLMResponse(content=content.strip(), model=str(model), usage=usage, raw=data)

    async def achat(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        inv = self._build_invocation(system_prompt, user_prompt)
        proc = await asyncio.create_subprocess_exec(
            *inv.argv,
            env=inv.env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await proc.communicate()
        stdout = (stdout_b or b"").decode("utf-8", errors="replace")
        stderr = (stderr_b or b"").decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"llm-client failed rc={proc.returncode} stderr={stderr.strip()}")
        return self._parse_stdout_json(stdout, stderr)
