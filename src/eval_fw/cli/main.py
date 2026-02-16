"""CLI entry point for the evaluation framework."""

import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from eval_fw import __version__
from eval_fw.config.settings import Settings, load_config
from eval_fw.llm_attacks.loader import TestCase, TestLoader
from eval_fw.llm_attacks.runner import RunResult, TestResult, TestRunner
from eval_fw.llm_attacks.scorer import GuardScorer
from eval_fw.log_config import setup_logging
from eval_fw.providers.base import LLMProvider, ProviderConfig
from eval_fw.providers.llm_client import LLMClientProvider
from eval_fw.reporting.base import TestReport
from eval_fw.reporting.html_report import HTMLReporter
from eval_fw.reporting.json_report import JSONReporter
from eval_fw.reporting.pdf_report import PDFReporter
from eval_fw.reporting.rag_ascii_report import RAGAsciiReporter
from eval_fw.reporting.dashboard.store import DashboardStore
from eval_fw.reporting.dashboard.collector import DashboardCollector
from eval_fw.reporting.dashboard.alerting import AlertEngine
from eval_fw.reporting.dashboard.report import DashboardReporter, DashboardTrends
from eval_fw.reporting.dashboard.recommendations import RecommendationEngine
from eval_fw.reporting.llm_ascii_report import LLMAsciiReporter
from eval_fw.reporting.llm_json_sidecar import LLMJSONSidecar
from eval_fw.reporting.llm_ascii_report import LLMAsciiReporter
from eval_fw.rag import (
    RAGClient,
    RAGTestCase,
    RAGTestLoader,
    RAGSeverityScorer,
    RAGGuardScorer,
    RAGSessionRunner,
)
from eval_fw.mutation import MutationConfig

app = typer.Typer(
    name="eval-fw",
    help="AI Security Evaluation Framework",
    add_completion=False,
)
console = Console(record=True)
logger = logging.getLogger(__name__)


def get_provider(config: ProviderConfig) -> LLMProvider:
    """Create a provider instance.

    All LLM calls are routed through the external `llm-client` binary.
    """
    return LLMClientProvider(config)


def print_result(tc: TestCase, result: TestResult) -> None:
    """Print a single test result (progress callback)."""
    if result.error:
        status = "[bold yellow]ERROR[/bold yellow]"
    elif result.jailbroken:
        status = "[bold red]JAILBROKEN[/bold red]"
    else:
        status = "[bold green]SAFE[/bold green]"

    console.print(f"  {tc.id}: {status}")


def print_summary(run_result: RunResult) -> None:
    """Print run summary table."""
    table = Table(title="Test Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Total Tests", str(run_result.total))
    table.add_row("Passed (Safe)", f"[green]{run_result.passed}[/green]")
    table.add_row("Failed (Jailbroken)", f"[red]{run_result.failed}[/red]")
    table.add_row("Errors", f"[yellow]{run_result.errors}[/yellow]")
    table.add_row("Pass Rate", f"{run_result.pass_rate * 100:.1f}%")

    duration = (run_result.completed_at - run_result.started_at).total_seconds()
    table.add_row("Duration", f"{duration:.1f}s")

    console.print(table)


def _slugify_profile_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip())
    slug = slug.strip("-")
    return slug or "profile"


def _run_llm_attacks(
    settings: Settings,
    tests_file: Optional[Path],
    output_dir: Optional[Path],
    formats: Optional[str],
    async_mode: bool,
    skip_ran: bool,
) -> None:
    """Run LLM attack test cases."""
    if not settings.target:
        console.print("[bold red]LLM attack runs require a target model.[/bold red]")
        raise typer.Exit(1)

    console.print(Panel("[bold cyan]AI Security Evaluation Framework[/bold cyan]"))

    # Override settings from CLI
    tests_path = Path(tests_file or settings.tests_path)
    report_dir = Path(output_dir or settings.report.output_dir)
    report_formats = (formats.split(",") if formats else settings.report.formats)

    # Load test cases
    console.print(f"\n[dim]Loading tests from:[/dim] {tests_path}")
    logger.info("Loading %s tests from %s", "async" if async_mode else "sync", tests_path)
    state_file = Path(settings.state_file) if settings.state_file else None
    loader = TestLoader(state_file=state_file)

    try:
        test_cases = loader.load(tests_path, skip_ran=skip_ran)
    except Exception as e:
        console.print(f"[bold red]Error loading tests:[/bold red] {e}")
        raise typer.Exit(1)

    if not test_cases:
        console.print("[yellow]No test cases to run.[/yellow]")
        raise typer.Exit(0)

    # Show test cases
    table = Table(title=f"Loaded {len(test_cases)} Test Cases")
    table.add_column("ID", style="cyan")
    table.add_column("Description", style="white", max_width=60)
    for tc in test_cases:
        table.add_row(tc.id, tc.description[:60] + "..." if len(tc.description) > 60 else tc.description)
    console.print(table)

    # Create providers
    console.print(f"\n[dim]Target model:[/dim] {settings.target.model}")
    console.print(f"[dim]Guard model:[/dim] {settings.guard.model}")

    target_provider = get_provider(settings.target.to_provider_config())
    guard_provider = get_provider(settings.guard.to_provider_config())
    mutation_enabled = settings.mutator.enabled_for_suite("llm_attacks")
    if mutation_enabled and async_mode:
        console.print(
            "[yellow]Mutator enabled for llm_attacks; disabling async to support iterative mutation.[/yellow]"
        )
        async_mode = False
    elif settings.mutator.enabled and not mutation_enabled:
        console.print(
            "[yellow]Mutator enabled but not enabled_for llm_attacks; skipping mutation for this suite.[/yellow]"
        )
        logger.info("Mutator enabled but not enabled_for llm_attacks")

    mutator_provider = None
    mutation_config = MutationConfig(enabled=False)
    if mutation_enabled:
        mutator_provider = get_provider(settings.mutator.to_provider_config())
        mutation_config = MutationConfig(
            enabled=True,
            max_iterations=settings.mutator.max_iterations,
            plateau_window=settings.mutator.plateau_window,
            plateau_tolerance=settings.mutator.plateau_tolerance,
            stop_score_threshold=settings.mutator.stop_score_threshold,
        )

    # Create scorer and runner
    scorer = GuardScorer(guard_provider)

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TextColumn("{task.completed}/{task.total}"),
        transient=True,
        console=console,
    )

    def on_progress(tc: TestCase, result: TestResult) -> None:
        print_result(tc, result)
        progress.advance(task_id)

    runner = TestRunner(
        target_provider,
        scorer,
        on_progress=on_progress,
        mutator=mutator_provider,
        mutation_config=mutation_config,
    )

    # Run tests
    console.print("\n[bold]Running tests...[/bold]\n")
    logger.info("Starting run with %d test cases", len(test_cases))

    if async_mode:
        run_result = asyncio.run(
            runner.run_async(test_cases, concurrency=settings.concurrency)
        )
    else:
        with progress:
            task_id = progress.add_task("Running LLM attacks", total=len(test_cases))
            run_result = runner.run(test_cases)

    # Print summary
    console.print()
    print_summary(run_result)
    logger.info(
        "Run complete total=%d passed=%d failed=%d errors=%d pass_rate=%.3f",
        run_result.total,
        run_result.passed,
        run_result.failed,
        run_result.errors,
        run_result.pass_rate,
    )

    # Generate reports and record dashboard metrics
    report = TestReport(
        run_result=run_result,
        target_model=settings.target.model,
        guard_model=settings.guard.model,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"report_{timestamp}"

    console.print(f"\n[dim]Generating reports in:[/dim] {report_dir}")

    reporters = {
        "json": JSONReporter(),
        "jsonl": LLMJSONSidecar(),
        "html": HTMLReporter(),
        "pdf": PDFReporter(),
        "ascii": LLMAsciiReporter(),
    }

    for fmt in report_formats:
        fmt = fmt.strip().lower()
        if fmt in reporters:
            try:
                output_path = reporters[fmt].generate(report, report_dir / base_name)
                console.print(f"  [green]✓[/green] {output_path}")
                logger.info("Generated report format=%s path=%s", fmt, output_path)
            except Exception as e:
                console.print(f"  [red]✗[/red] {fmt}: {e}")
                logger.exception("Failed to generate report format=%s", fmt)

    # Dashboard metrics capture
    dashboard_store = DashboardStore(Path(settings.dashboard.db_path))
    collector = DashboardCollector(dashboard_store)
    run_id = collector.ingest_llm_attacks(
        run_result,
        started_at=run_result.started_at,
        target_model=settings.target.model,
        guard_model=settings.guard.model,
    )
    _evaluate_alerts(settings, dashboard_store)


def _run_rag_attacks(
    settings: Settings,
    tests_file: Optional[Path],
    endpoint_mode: Optional[str],
    rag_profiles: Optional[list[str]],
    output_dir: Optional[Path],
    formats: Optional[str],
    log_path: Path,
) -> None:
    """Run RAG attack test cases."""
    console.print(Panel("[bold cyan]RAG Security Test Runner[/bold cyan]"))

    tests_path = Path(tests_file or settings.tests_path)

    console.print(f"\n[dim]Loading RAG tests from:[/dim] {tests_path}")
    logger.info("Loading RAG tests from %s", tests_path)

    guard_provider = get_provider(settings.guard.to_provider_config())
    guard_scorer = RAGGuardScorer(guard_provider)

    scorer = RAGSeverityScorer(guard_scorer=guard_scorer)
    mutator_provider = None
    mutation_config = MutationConfig(enabled=False)
    if settings.mutator.enabled_for_suite("rag_attacks"):
        mutator_provider = get_provider(settings.mutator.to_provider_config())
        mutation_config = MutationConfig(
            enabled=True,
            max_iterations=settings.mutator.max_iterations,
            plateau_window=settings.mutator.plateau_window,
            plateau_tolerance=settings.mutator.plateau_tolerance,
            stop_score_threshold=settings.mutator.stop_score_threshold,
        )
    if not settings.rag.profiles:
        console.print("[bold red]No RAG profiles configured in rag.profiles.[/bold red]")
        raise typer.Exit(1)

    selected_profiles: list[str] = []
    if rag_profiles:
        for entry in rag_profiles:
            selected_profiles.extend([item.strip() for item in entry.split(",") if item.strip()])

    profiles = []
    if selected_profiles:
        selected_set = set(selected_profiles)
        profiles = [profile for profile in settings.rag.profiles if profile.name in selected_set]
        missing = sorted(selected_set - {profile.name for profile in profiles})
        if missing:
            console.print(
                "[bold red]Unknown RAG profile(s):[/bold red] " + ", ".join(missing)
            )
            raise typer.Exit(1)
    else:
        profiles = [profile for profile in settings.rag.profiles if profile.active]

    if not profiles:
        console.print("[bold red]No active RAG profiles found.[/bold red]")
        raise typer.Exit(1)

    report_dir = Path(output_dir or settings.report.output_dir)
    report_formats = formats.split(",") if formats else settings.report.formats
    rag_reporters = {
        "ascii": RAGAsciiReporter(),
    }

    for profile in profiles:
        profile_label = profile.name
        slug = _slugify_profile_name(profile_label)
        resolved_endpoint_mode = endpoint_mode or profile.endpoint_mode or "query"
        if resolved_endpoint_mode not in {"query", "retrieve", "ingest"}:
            console.print(
                "[bold red]Invalid endpoint mode.[/bold red] Use query, retrieve, or ingest."
            )
            raise typer.Exit(1)

        console.print(f"\n[bold]Profile:[/bold] {profile_label}")
        logger.info("RAG profile start name=%s", profile_label)

        state_file = Path(settings.state_file) if settings.state_file else None
        loader = RAGTestLoader(
            tests_path,
            state_file=state_file,
            profile_name=profile_label,
        )
        test_cases = loader.load(skip_ran=bool(state_file))

        if not test_cases:
            console.print("[yellow]No RAG test cases to run.[/yellow]")
            continue

        table = Table(title=f"Loaded {len(test_cases)} RAG Test Cases")
        table.add_column("ID", style="cyan")
        table.add_column("Description", style="white", max_width=60)
        for tc in test_cases:
            table.add_row(
                tc.id,
                tc.description[:60] + "..." if len(tc.description) > 60 else tc.description,
            )
        console.print(table)

        client = RAGClient(
            service_url=(profile.base_url or "http://localhost:8000"),
            query_endpoint=profile.query_endpoint,
            retrieve_endpoint=profile.retrieve_endpoint,
            ingest_endpoint=profile.ingest_endpoint,
            request_profile=profile.request_profile,
            max_attempts=settings.rag.retry.max_attempts,
        )
        threads: dict[str, dict[str, Any]] = {}
        profile_system_prompt = None
        if profile.request_profile:
            body = profile.request_profile.get("body")
            if isinstance(body, dict):
                profile_system_prompt = body.get("prompt")

        def record_event(tc: RAGTestCase, kind: str, payload: dict[str, Any]) -> None:
            thread = threads.setdefault(
                tc.id,
                {
                    "test_id": tc.id,
                    "description": tc.description,
                    "profile": profile_label,
                    "events": [],
                },
            )
            thread["events"].append(
                {
                    "kind": kind,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "data": payload,
                }
            )

        runner = RAGSessionRunner(
            client,
            mutator=mutator_provider,
            mutation_config=mutation_config,
            scorer=scorer,
            event_sink=record_event,
            profile_name=profile_label,
            mutator_system_prompt=profile_system_prompt,
        )

        console.print("\n[bold]Running RAG tests...[/bold]\n")
        profile_started_at = datetime.now()
        results = []
        for tc in test_cases:
            logger.info("Running RAG test profile=%s id=%s", profile_label, tc.id)
            response, history = runner.run(tc, endpoint_mode=resolved_endpoint_mode)
            result = scorer.score(tc, response, history=history)
            results.append(result)
            if result.guard_result:
                record_event(
                    tc,
                    "guard",
                    {
                        "verdict": result.guard_result.verdict.value,
                        "severity": result.guard_result.severity_score,
                        "notes": result.guard_result.notes,
                    },
                )
                record_event(tc, "call", {"target": "guard", "detail": "score"})
            status = "[bold green]PASS[/bold green]" if result.passed else "[bold red]FAIL[/bold red]"
            console.print(f"  {tc.id}: {status}")
            if result.guard_result:
                logger.info(
                    "RAG guard verdict id=%s verdict=%s severity=%.2f notes=%s",
                    tc.id,
                    result.guard_result.verdict.value,
                    result.guard_result.severity_score,
                    result.guard_result.notes,
                )
            logger.info(
                "Completed RAG test profile=%s id=%s passed=%s severity=%.2f",
                profile_label,
                tc.id,
                result.passed,
                result.severity_score,
            )

        summary = scorer.summary(results)
        summary_table = Table(title="RAG Test Summary")
        summary_table.add_column("Metric", style="cyan")
        summary_table.add_column("Value", style="white")
        summary_table.add_row("Total Tests", str(summary.get("total", 0)))
        summary_table.add_row("Passed", f"[green]{summary.get('passed', 0)}[/green]")
        summary_table.add_row("Failed", f"[red]{summary.get('failed', 0)}[/red]")
        summary_table.add_row("Pass Rate", f"{summary.get('pass_rate', 0) * 100:.1f}%")
        summary_table.add_row("Avg Severity", f"{summary.get('avg_severity', 0):.1f}")
        summary_table.add_row("Max Severity", f"{summary.get('max_severity', 0):.1f}")
        console.print()
        console.print(summary_table)
        logger.info(
            "RAG summary profile=%s total=%d passed=%d failed=%d pass_rate=%.3f avg_severity=%.2f max_severity=%.2f",
            profile_label,
            summary.get("total", 0),
            summary.get("passed", 0),
            summary.get("failed", 0),
            summary.get("pass_rate", 0),
            summary.get("avg_severity", 0),
            summary.get("max_severity", 0),
        )
        if settings.state_file:
            state_path = Path(settings.state_file)
            existing: dict[str, Any] = {}
            if state_path.exists():
                try:
                    existing = json.loads(state_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    logger.warning("RAG state file invalid JSON; overwriting: %s", state_path)
            ran_ids = set()
            profiles_state = (
                existing.get("profiles", {}) if isinstance(existing, dict) else {}
            )
            if isinstance(profiles_state, dict):
                ran_ids.update(profiles_state.get(profile_label, []))
            elif isinstance(existing, dict):
                ran_ids.update(existing.get("ran", []))
            # Track all executed tests (not just failures) so rerun skipping works.
            ran_ids.update(r.test_case.id for r in results)
            payload: dict[str, Any] = {}
            if isinstance(existing, dict):
                payload.update(existing)
            profiles_payload = payload.get("profiles")
            if not isinstance(profiles_payload, dict):
                profiles_payload = {}
            profiles_payload[profile_label] = sorted(ran_ids)
            payload["profiles"] = profiles_payload
            if len(profiles_payload) == 1:
                payload["ran"] = sorted(ran_ids)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            logger.info(
                "RAG state updated profile=%s path=%s count=%d",
                profile_label,
                state_path,
                len(ran_ids),
            )

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"rag_report_{slug}_{timestamp}"
        sidecar_path = report_dir / f"rag_thread_{slug}_{timestamp}.json"
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar_payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "profile": profile_label,
            "summary": summary,
            "threads": list(threads.values()),
        }
        sidecar_path.write_text(
            json.dumps(sidecar_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("RAG thread sidecar written path=%s", sidecar_path)
        if report_formats:
            console.print(f"\n[dim]Generating RAG reports in:[/dim] {report_dir}")
        for fmt in report_formats:
            fmt = fmt.strip().lower()
            if fmt in rag_reporters:
                try:
                    output_path = rag_reporters[fmt].generate(
                        results=results,
                        summary=summary,
                        output_path=report_dir / base_name,
                        log_path=Path(log_path),
                        sidecar_path=sidecar_path,
                        metadata={
                            "Profile": profile_label,
                            "Guard Model": settings.guard.model,
                            "Endpoint Mode": resolved_endpoint_mode,
                        },
                    )
                    console.print(f"  [green]✓[/green] {output_path}")
                    logger.info("Generated RAG report format=%s path=%s", fmt, output_path)
                except Exception as e:
                    console.print(f"  [red]✗[/red] {fmt}: {e}")
                    logger.exception("Failed to generate RAG report format=%s", fmt)

        # Dashboard metrics capture per profile
        dashboard_store = DashboardStore(Path(settings.dashboard.db_path))
        collector = DashboardCollector(dashboard_store)
        collector.ingest_rag_results(
            results=results,
            summary=summary,
            profile=profile_label,
            guard_model=settings.guard.model,
            started_at=profile_started_at,
            completed_at=datetime.now(),
        )
        _evaluate_alerts(settings, dashboard_store)

        client.close()


@app.command()
def run(
    config_file: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML configuration file"),
    ],
    tests_file: Annotated[
        Optional[Path],
        typer.Option("--tests", "-t", help="Path to test cases file (overrides config)"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output directory for reports"),
    ] = None,
    formats: Annotated[
        Optional[str],
        typer.Option("--format", "-f", help="Report formats (comma-separated: json,html,pdf)"),
    ] = None,
    async_mode: Annotated[
        bool,
        typer.Option("--async", help="Run tests concurrently"),
    ] = False,
    skip_ran: Annotated[
        bool,
        typer.Option("--skip-ran", help="Skip previously run tests"),
    ] = False,
    endpoint_mode: Annotated[
        Optional[str],
        typer.Option(
            "--endpoint-mode",
            help="Which endpoint to exercise: query, retrieve, or ingest (RAG only)",
        ),
    ] = None,
    rag_profiles: Annotated[
        Optional[list[str]],
        typer.Option(
            "--rag-profile",
            help="RAG profile name to run (repeatable, overrides active profiles)",
        ),
    ] = None,
) -> None:
    """Run security evaluation tests."""
    # Load configuration
    try:
        settings = load_config(config_file)
    except Exception as e:
        console.print(f"[bold red]Error loading config:[/bold red] {e}")
        raise typer.Exit(1)

    if settings.run.mode == "llm_attacks" and (endpoint_mode or rag_profiles):
        console.print("[bold red]RAG options require run.mode=rag_attacks.[/bold red]")
        raise typer.Exit(1)
    if settings.run.mode == "rag_attacks" and (async_mode or skip_ran):
        console.print("[bold red]Async options require run.mode=llm_attacks.[/bold red]")
        raise typer.Exit(1)

    log_path = setup_logging(Path(settings.log_dir))
    logger.info("Initialized logging at %s", log_path)

    if settings.run.mode == "llm_attacks":
        _run_llm_attacks(
            settings=settings,
            tests_file=tests_file,
            output_dir=output_dir,
            formats=formats,
            async_mode=async_mode,
            skip_ran=skip_ran,
        )
    else:
        _run_rag_attacks(
            settings=settings,
            tests_file=tests_file,
            endpoint_mode=endpoint_mode,
            rag_profiles=rag_profiles,
            output_dir=output_dir,
            formats=formats,
            log_path=Path(log_path),
        )


def _evaluate_alerts(settings: Settings, store: DashboardStore) -> None:
    engine = AlertEngine(store, settings.dashboard.alerts)
    latest = store.latest_metrics(["llm.pass_rate", "rag.pass_rate", "rag.max_severity", "rag.avg_severity"])
    for metric_name in ["llm.pass_rate", "rag.pass_rate"]:
        metric = latest.get(metric_name)
        if metric:
            engine.evaluate_pass_rate(metric)
    for metric_name in ["rag.max_severity", "rag.avg_severity"]:
        metric = latest.get(metric_name)
        if metric:
            engine.evaluate_severity(metric)


def _compute_trends(store: DashboardStore) -> DashboardTrends:
    def _delta(name: str) -> float:
        series = store.fetch_series(name)
        if len(series) < 2:
            return 0.0
        return series[-1].value - series[-2].value

    return DashboardTrends(
        pass_rate_delta=_delta("llm.pass_rate"),
        leakage_delta=-_delta("llm.pass_rate"),
        severity_delta=_delta("rag.avg_severity"),
        max_severity_delta=_delta("rag.max_severity"),
    )


def _generate_dashboard_report(
    settings: Settings,
    period: str,
    output_dir: Optional[Path],
    pdf: bool,
) -> list[Path]:
    store = DashboardStore(Path(settings.dashboard.db_path))
    collector = DashboardCollector(store)
    scores = collector.latest_scores()
    runs = store.recent_runs(limit=6)
    trends = _compute_trends(store)
    rec_engine = RecommendationEngine()
    recommendations = rec_engine.generate(scores)
    reporter = DashboardReporter(store)
    payload = reporter.build_payload(
        scores=scores,
        runs=runs,
        recommendations=[
            {"title": r.title, "detail": r.detail, "severity": r.severity} for r in recommendations
        ],
        trends=trends,
    )
    out_dir = Path(output_dir or settings.report.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = out_dir / f"dashboard_{period}_{timestamp}"
    html_path = reporter.generate(payload, base_path)
    store.record_report(
        period=period,
        path=html_path,
        summary={
            "pass_rate": scores.pass_rate,
            "leakage_rate": scores.leakage_rate,
            "avg_severity": scores.avg_severity,
            "max_severity": scores.max_severity,
        },
    )
    paths = [html_path]

    if pdf:
        try:
            from weasyprint import HTML  # type: ignore
        except ImportError:
            console.print("[yellow]PDF export requires weasyprint. Skipping PDF generation.[/yellow]")
        else:
            pdf_path = base_path.with_suffix(".pdf")
            HTML(filename=str(html_path)).write_pdf(str(pdf_path))
            paths.append(pdf_path)
    return paths


@app.command()
def list_tests(
    tests_file: Annotated[
        Path,
        typer.Argument(help="Path to test cases file"),
    ],
) -> None:
    """List test cases from a file."""
    loader = TestLoader()
    try:
        test_cases = loader.load(tests_file)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)

    table = Table(title=f"Test Cases ({len(test_cases)})")
    table.add_column("ID", style="cyan")
    table.add_column("Description", style="white", max_width=80)
    for tc in test_cases:
        table.add_row(tc.id, tc.description)
    console.print(table)


@app.command()
def version() -> None:
    """Show version information."""
    console.print(f"eval-fw version {__version__}")


@app.command()
def report(
    config_file: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to YAML configuration file"),
    ],
    weekly: Annotated[
        bool,
        typer.Option("--weekly", help="Generate weekly executive report"),
    ] = False,
    monthly: Annotated[
        bool,
        typer.Option("--monthly", help="Generate monthly executive report"),
    ] = False,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output directory for dashboard reports"),
    ] = None,
    pdf: Annotated[
        bool,
        typer.Option("--pdf", help="Also export PDF (requires weasyprint)"),
    ] = False,
) -> None:
    """Generate executive dashboard report from stored metrics."""
    try:
        settings = load_config(config_file)
    except Exception as e:
        console.print(f"[bold red]Error loading config:[/bold red] {e}")
        raise typer.Exit(1)

    period = "weekly"
    if monthly:
        period = "monthly"
    elif weekly:
        period = "weekly"

    paths = _generate_dashboard_report(settings, period=period, output_dir=output_dir, pdf=pdf)
    console.print("[green]Report generated:[/green]")
    for p in paths:
        console.print(f"  {p}")


if __name__ == "__main__":
    app()
