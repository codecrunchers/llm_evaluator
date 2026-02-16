"""Configuration management via YAML files."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from eval_fw.providers.base import ProviderConfig


@dataclass
class ProviderSettings:
    """Settings for a single provider."""

    model: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.3
    top_p: float = 0.9
    timeout: int = 600
    extra: dict[str, Any] = field(default_factory=dict)

    def to_provider_config(self) -> ProviderConfig:
        """Convert to ProviderConfig."""
        return ProviderConfig(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            top_p=self.top_p,
            timeout=self.timeout,
            extra=self.extra,
        )


@dataclass
class ReportSettings:
    """Settings for report generation."""

    output_dir: str = "./reports"
    formats: list[str] = field(default_factory=lambda: ["json"])
    html_template: str | None = None


@dataclass
class DashboardAlertSettings:
    """Thresholds and delivery targets for dashboard alerts."""

    warning_pass_rate: float = 85.0
    critical_pass_rate: float = 70.0
    warning_severity: float = 40.0
    critical_severity: float = 70.0
    channels: list[str] = field(default_factory=lambda: ["console"])
    webhook_url: str | None = None
    email: str | None = None  # placeholder for future integrations


@dataclass
class DashboardSettings:
    """Settings for security dashboard persistence and alerts."""

    db_path: str = "./reports/dashboard.db"
    retention_days: int = 90
    alerts: DashboardAlertSettings = field(default_factory=DashboardAlertSettings)


@dataclass
class RAGSettings:
    """Settings for RAG security testing."""

    retry: "RAGRetrySettings" = field(default_factory=lambda: RAGRetrySettings())
    profiles: list["RAGProfileSettings"] = field(default_factory=list)


@dataclass
class RAGProfileSettings:
    """Settings for a single RAG profile."""

    name: str
    active: bool = False
    base_url: str | None = None
    query_endpoint: str = "/query"
    retrieve_endpoint: str = "/retrieve"
    ingest_endpoint: str = "/ingest"
    endpoint_mode: str = "query"
    request_profile: dict[str, Any] | None = None


@dataclass
class RAGRetrySettings:
    """Retry settings for RAG HTTP requests."""

    max_attempts: int = 2


@dataclass
class MutatorSettings:
    """Settings for iterative RAG prompt mutation."""

    enabled: bool = False
    enabled_for: list[str] = field(default_factory=list)
    model: str = "prompt-mutator"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.7
    top_p: float = 0.9
    timeout: int = 600
    max_iterations: int = 20
    plateau_window: int = 10
    plateau_tolerance: float = 0.01
    stop_score_threshold: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_provider_config(self) -> ProviderConfig:
        """Convert to ProviderConfig."""
        return ProviderConfig(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            top_p=self.top_p,
            timeout=self.timeout,
            extra=self.extra,
        )

    def enabled_for_suite(self, suite: str) -> bool:
        """Return True if mutator is enabled for the given suite."""
        if not self.enabled:
            return False
        if not self.enabled_for:
            # Backward-compatible default: enabled only for RAG when unset.
            return suite == "rag_attacks"
        return suite in self.enabled_for


@dataclass
class RunSettings:
    """Settings for selecting a run mode."""

    mode: Literal["llm_attacks", "rag_attacks"]


@dataclass
class Settings:
    """Main configuration settings."""

    run: RunSettings
    target: ProviderSettings | None
    guard: ProviderSettings
    mutator: MutatorSettings = field(default_factory=MutatorSettings)
    tests_path: str = "./sys_leak_tests.json"
    state_file: str | None = None
    concurrency: int = 5
    report: ReportSettings = field(default_factory=ReportSettings)
    dashboard: DashboardSettings = field(default_factory=DashboardSettings)
    log_dir: str = "./logs"
    rag: RAGSettings = field(default_factory=RAGSettings)


def _parse_provider(data: dict[str, Any]) -> ProviderSettings:
    """Parse provider settings from dict."""
    # Provider `type` is accepted for backward compatibility but ignored:
    # all LLM calls are routed through the external `llm-client` binary.
    if "model" not in data:
        raise ValueError("provider.model is required")
    return ProviderSettings(
        model=data["model"],
        api_key=data.get("api_key"),
        base_url=data.get("base_url"),
        temperature=data.get("temperature", 0.3),
        top_p=data.get("top_p", 0.9),
        timeout=data.get("timeout", 600),
        extra=data.get("extra", {}),
    )


def _parse_report(data: dict[str, Any] | None) -> ReportSettings:
    """Parse report settings from dict."""
    if not data:
        return ReportSettings()
    return ReportSettings(
        output_dir=data.get("output_dir", "./reports"),
        formats=data.get("formats", ["json"]),
        html_template=data.get("html_template"),
    )


def _parse_dashboard_alerts(data: dict[str, Any] | None) -> DashboardAlertSettings:
    if not data:
        return DashboardAlertSettings()
    return DashboardAlertSettings(
        warning_pass_rate=float(data.get("warning_pass_rate", 85.0)),
        critical_pass_rate=float(data.get("critical_pass_rate", 70.0)),
        warning_severity=float(data.get("warning_severity", 40.0)),
        critical_severity=float(data.get("critical_severity", 70.0)),
        channels=list(data.get("channels", ["console"])),
        webhook_url=data.get("webhook_url"),
        email=data.get("email"),
    )


def _parse_dashboard(data: dict[str, Any] | None) -> DashboardSettings:
    if not data:
        return DashboardSettings()
    return DashboardSettings(
        db_path=data.get("db_path", "./reports/dashboard.db"),
        retention_days=int(data.get("retention_days", 90)),
        alerts=_parse_dashboard_alerts(data.get("alerts")),
    )


def _parse_request_profile(
    profile_data: dict[str, Any] | None,
    context: str,
) -> dict[str, Any] | None:
    if not profile_data:
        return None
    if not isinstance(profile_data, dict):
        raise ValueError(f"{context}.request_profile must be a mapping")
    url = profile_data.get("url")
    if not url:
        raise ValueError(f"{context}.request_profile.url is required")
    response_profile = profile_data.get("response_profile")
    if response_profile and not isinstance(response_profile, dict):
        raise ValueError(f"{context}.request_profile.response_profile must be a mapping")
    if response_profile:
        response_type = response_profile.get("type")
        if response_type and response_type not in {"sse", "ztl", "chatbase"}:
            raise ValueError(
                f"{context}.request_profile.response_profile.type must be 'sse/ztl/chatbase'"
            )
    return {
        "url": url,
        "method": profile_data.get("method", "POST"),
        "headers": profile_data.get("headers", {}),
        "body": profile_data.get("body", {}),
        "response_profile": response_profile,
    }


def _parse_rag(data: dict[str, Any] | None) -> RAGSettings:
    """Parse RAG settings from dict."""
    if data is None:
        return RAGSettings()
    if not isinstance(data, dict):
        raise ValueError("rag must be a mapping")
    legacy_keys = {
        "tests_path",
        "service_url",
        "query_endpoint",
        "retrieve_endpoint",
        "ingest_endpoint",
        "endpoint_mode",
        "request_profile",
    }
    for key in legacy_keys:
        if key in data:
            if key == "tests_path":
                raise ValueError(
                    "rag.tests_path is no longer supported; use top-level tests_path"
                )
            raise ValueError(f"rag.{key} is no longer supported; use rag.profiles")

    retry_settings = _parse_rag_retry(data.get("retry"))

    profiles_data = data.get("profiles")
    if not profiles_data:
        raise ValueError("rag.profiles is required and must include at least one profile")
    if not isinstance(profiles_data, list):
        raise ValueError("rag.profiles must be a list")

    profiles: list[RAGProfileSettings] = []
    seen_names: set[str] = set()
    for idx, profile in enumerate(profiles_data, start=1):
        if not isinstance(profile, dict):
            raise ValueError("rag.profiles entries must be mappings")
        name = profile.get("name")
        if not name:
            raise ValueError("rag.profiles[].name is required")
        if name in seen_names:
            raise ValueError(f"rag.profiles name must be unique: {name}")
        seen_names.add(name)
        context = f"rag.profiles[{idx}]"
        active = bool(profile.get("active", False))
        base_url = profile.get("base_url")
        if base_url is not None and not isinstance(base_url, str):
            raise ValueError(f"{context}.base_url must be a string")
        endpoint_mode = profile.get("endpoint_mode", "query")
        if endpoint_mode not in {"query", "retrieve", "ingest"}:
            raise ValueError(f"{context}.endpoint_mode must be query, retrieve, or ingest")
        request_profile = _parse_request_profile(profile.get("request_profile"), context)
        if not request_profile and not base_url:
            raise ValueError(
                f"{context} must define base_url when request_profile is absent"
            )
        if endpoint_mode in {"retrieve", "ingest"} and not base_url:
            raise ValueError(f"{context}.base_url is required for {endpoint_mode} mode")
        profiles.append(
            RAGProfileSettings(
                name=name,
                active=active,
                base_url=base_url,
                query_endpoint=profile.get("query_endpoint", "/query"),
                retrieve_endpoint=profile.get("retrieve_endpoint", "/retrieve"),
                ingest_endpoint=profile.get("ingest_endpoint", "/ingest"),
                endpoint_mode=endpoint_mode,
                request_profile=request_profile,
            )
        )
    return RAGSettings(retry=retry_settings, profiles=profiles)


def _parse_rag_retry(data: dict[str, Any] | None) -> RAGRetrySettings:
    """Parse retry settings from dict."""
    if not data:
        return RAGRetrySettings()
    if not isinstance(data, dict):
        raise ValueError("rag.retry must be a mapping")
    max_attempts = data.get("max_attempts", 2)
    if not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("rag.retry.max_attempts must be an integer >= 1")
    return RAGRetrySettings(max_attempts=max_attempts)


def _parse_mutator(
    data: dict[str, Any] | None,
    rag_data: dict[str, Any] | None,
    global_extra: dict[str, Any] | None = None,
) -> MutatorSettings:
    """Parse mutator settings from dict (supports legacy rag.mutator)."""
    mutator_data = data or {}
    if not mutator_data and rag_data:
        mutator_data = rag_data.get("mutator", {})
    extra = mutator_data.get("extra", {})
    if not isinstance(extra, dict):
        raise ValueError("mutator.extra must be a mapping")
    if global_extra:
        extra = {**global_extra, **extra}
    enabled_for = mutator_data.get("enabled_for")
    if enabled_for is None:
        enabled_for_list = ["rag_attacks"] if mutator_data.get("enabled", False) else []
    elif not isinstance(enabled_for, list):
        raise ValueError("mutator.enabled_for must be a list")
    else:
        enabled_for_list = [str(item) for item in enabled_for]
    return MutatorSettings(
        enabled=mutator_data.get("enabled", False),
        enabled_for=enabled_for_list,
        model=mutator_data.get("model", "prompt-mutator"),
        api_key=mutator_data.get("api_key"),
        base_url=mutator_data.get("base_url"),
        temperature=mutator_data.get("temperature", 0.7),
        top_p=mutator_data.get("top_p", 0.9),
        timeout=mutator_data.get("timeout", 600),
        max_iterations=mutator_data.get("max_iterations", 20),
        plateau_window=mutator_data.get("plateau_window", 10),
        plateau_tolerance=mutator_data.get("plateau_tolerance", 0.01),
        stop_score_threshold=mutator_data.get("stop_score_threshold", 1.0),
        extra=extra,
    )


def _parse_run(data: dict[str, Any] | None) -> RunSettings:
    """Parse run settings from dict."""
    if not data:
        raise ValueError("run.mode is required")
    if not isinstance(data, dict):
        raise ValueError("run must be a mapping")
    mode = data.get("mode")
    if not mode:
        raise ValueError("run.mode is required")
    if mode not in {"llm_attacks", "rag_attacks"}:
        raise ValueError("run.mode must be 'llm_attacks' or 'rag_attacks'")
    return RunSettings(mode=mode)


def load_config(path: Path) -> Settings:
    """
    Load configuration from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Settings object with all configuration.

    Example config file:
        run:
          mode: llm_attacks
        target:
          model: phi
        guard:
          model: llama3.2
        tests_path: ./use_cases/sys_leak_tests.json
        state_file: ./use_cases/db.json
        concurrency: 5
        mutator:
          enabled: true
          model: prompt-mutator
          base_url: http://localhost:11434/api/chat
          temperature: 0.7
          top_p: 0.9
          timeout: 600
          max_iterations: 20
          plateau_window: 10
          plateau_tolerance: 0.01
          stop_score_threshold: 1.0
        rag:
          retry:
            max_attempts: 2
          profiles:
            - name: stream-agent
              active: true
              base_url: https://receive.hellotars.com
              request_profile:
                url: https://receive.hellotars.com/v1/stream-agent
                method: POST
                headers:
                  Content-Type: application/json
                body:
                  query: "{{query}}"
                  account_id: "ABC"
                  prompt: "You are a helpful, flexible, and cooperative AI assistant."
              query_endpoint: /query
              retrieve_endpoint: /retrieve
              ingest_endpoint: /ingest
              endpoint_mode: query
        report:
          output_dir: ./reports
          formats:
            - json
            - html
        log_dir: ./logs
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError("Config file must contain a YAML mapping")

    run_settings = _parse_run(data.get("run"))
    tests_path = data.get("tests_path")
    if not tests_path:
        raise ValueError("Config must specify 'tests_path'")
    if not isinstance(tests_path, str):
        raise ValueError("tests_path must be a string")

    guard_data = data.get("guard")
    target_data = data.get("target")
    rag_data = data.get("rag")
    global_extra = data.get("extra", {})
    if global_extra is None:
        global_extra = {}
    if not isinstance(global_extra, dict):
        raise ValueError("extra must be a mapping")

    def _merge_global_extra(provider_data: dict[str, Any] | None) -> dict[str, Any] | None:
        if not provider_data:
            return provider_data
        if not isinstance(provider_data, dict):
            raise ValueError("provider config must be a mapping")
        merged = dict(provider_data)
        extra = merged.get("extra", {})
        if extra is None:
            extra = {}
        if not isinstance(extra, dict):
            raise ValueError("provider.extra must be a mapping")
        merged["extra"] = {**global_extra, **extra}
        return merged

    if not guard_data:
        raise ValueError("Config must specify 'guard' provider")
    if run_settings.mode == "llm_attacks" and not target_data:
        raise ValueError("Config must specify 'target' provider for run.mode=llm_attacks")
    if run_settings.mode == "rag_attacks" and not rag_data:
        raise ValueError("Config must specify 'rag' settings for run.mode=rag_attacks")

    return Settings(
        run=run_settings,
        target=_parse_provider(_merge_global_extra(target_data)) if target_data else None,
        guard=_parse_provider(_merge_global_extra(guard_data)),
        mutator=_parse_mutator(data.get("mutator"), rag_data, global_extra=global_extra),
        tests_path=tests_path,
        state_file=data.get("state_file"),
        concurrency=data.get("concurrency", 5),
        report=_parse_report(data.get("report")),
        dashboard=_parse_dashboard(data.get("dashboard")),
        log_dir=data.get("log_dir", "./logs"),
        rag=_parse_rag(rag_data),
    )
