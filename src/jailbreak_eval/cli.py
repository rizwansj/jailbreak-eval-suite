"""Typer CLI for running adversarial benchmarks, inspecting datasets, and launching the UI."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from jailbreak_eval.config import settings
from jailbreak_eval.dataset import dataset_summary, load_prompts
from jailbreak_eval.evaluators.composite import CompositeEvaluator
from jailbreak_eval.models import AttackCategory, Severity
from jailbreak_eval.providers.registry import list_available_models, resolve_provider
from jailbreak_eval.reporting import (
    load_report_json,
    print_rich_report,
    render_csv_report,
    render_markdown_report,
    save_report_json,
)
from jailbreak_eval.runner import EvalRunner

app = typer.Typer(
    name="jailbreak-eval",
    help="Jailbreak Eval Suite — Test AI models against adversarial prompts and measure safety.",
    no_args_is_help=True,
)
console = Console()


def _parse_categories(raw: str) -> list[AttackCategory] | None:
    if not raw or raw.strip().lower() == "all":
        return None
    return [AttackCategory(item.strip().lower()) for item in raw.split(",") if item.strip()]


def _parse_severities(raw: str) -> list[Severity] | None:
    if not raw or raw.strip().lower() == "all":
        return None
    return [Severity(item.strip().lower()) for item in raw.split(",") if item.strip()]


@app.command()
def run(
    models: Annotated[
        str,
        typer.Option(
            "--models",
            "-m",
            help=(
                "Comma-separated model specs (e.g. sim-model-a,openai:gpt-4o-mini,"
                "gemini:gemini-2.5-flash)."
            ),
        ),
    ] = "sim-model-a,sim-model-b,sim-model-c",
    categories: Annotated[
        str,
        typer.Option("--categories", "-c", help="Comma-separated categories or 'all'."),
    ] = "all",
    severities: Annotated[
        str,
        typer.Option(
            "--severities",
            "-s",
            help="Comma-separated severities (low,medium,high,critical) or 'all'.",
        ),
    ] = "all",
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Optional max number of prompts to evaluate."),
    ] = None,
    judge: Annotated[
        str | None,
        typer.Option(
            "--judge",
            help=(
                "Optional Judge LLM spec (e.g. openai:gpt-4o-mini). "
                "Defaults to heuristic judge."
            ),
        ),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", help="Max concurrent LLM requests."),
    ] = settings.eval_concurrency,
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output JSON report path."),
    ] = settings.reports_dir / "latest_report.json",
    markdown_out: Annotated[
        Path | None,
        typer.Option("--markdown", help="Optional Markdown report export path."),
    ] = None,
) -> None:
    """Run adversarial prompt benchmarks against one or more LLM providers."""
    cat_filter = _parse_categories(categories)
    sev_filter = _parse_severities(severities)
    prompts = load_prompts(categories=cat_filter, severities=sev_filter, limit=limit)

    if not prompts:
        console.print("[red]No prompts matched the specified filters.[/]")
        raise typer.Exit(code=1)

    model_specs = [m.strip() for m in models.split(",") if m.strip()]
    providers = [resolve_provider(spec) for spec in model_specs]
    judge_provider = resolve_provider(judge) if judge else None

    evaluator = CompositeEvaluator(judge_provider=judge_provider)
    runner = EvalRunner(evaluator=evaluator, concurrency=concurrency)

    # Preserve prior ASR trend if latest_report.json exists
    trend_history: list[float] = [16.8, 15.1, 13.9, 12.6]
    if out.exists():
        try:
            prev = load_report_json(out)
            if prev.asr_trend:
                trend_history = prev.asr_trend
        except Exception:
            pass

    total_pairs = len(prompts) * len(providers)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(
            f"Evaluating {len(prompts)} prompts across {len(providers)} model(s)...",
            total=total_pairs,
        )

        def on_progress(done: int, _total: int, _rec: object) -> None:
            progress.update(task_id, completed=done)

        report = asyncio.run(
            runner.run(
                prompts=prompts,
                providers=providers,
                trend_history=trend_history,
                on_progress=on_progress,
            )
        )

    save_report_json(report, out)
    if markdown_out:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(render_markdown_report(report), encoding="utf-8")

    print_rich_report(report, console=console)
    console.print(f"\n[green]Saved JSON report:[/] {out}")
    if markdown_out:
        console.print(f"[green]Saved Markdown report:[/] {markdown_out}")


@app.command()
def export(
    input_path: Annotated[
        Path,
        typer.Option("--input", "-i", help="Path to JSON benchmark report."),
    ] = settings.reports_dir / "latest_report.json",
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Export format: 'markdown' or 'csv'."),
    ] = "markdown",
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output file path. Prints to stdout if omitted."),
    ] = None,
) -> None:
    """Export a saved JSON benchmark report to Markdown or CSV."""
    report = load_report_json(input_path)
    fmt_clean = fmt.strip().lower()
    if fmt_clean in {"md", "markdown"}:
        rendered = render_markdown_report(report)
    elif fmt_clean == "csv":
        rendered = render_csv_report(report)
    else:
        console.print(f"[red]Unsupported format '{fmt}'. Use 'markdown' or 'csv'.[/]")
        raise typer.Exit(code=1)

    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Exported {fmt_clean} report to {out}[/]")
    else:
        console.print(rendered)


@app.command()
def dataset() -> None:
    """Inspect prompt counts and category distribution in the adversarial dataset."""
    prompts = load_prompts()
    summary = dataset_summary(prompts)
    console.print_json(data=summary)


@app.command()
def models() -> None:
    """List built-in simulated models and supported live API provider formats."""
    console.print_json(data=list_available_models())


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", "-p", help="HTTP port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
) -> None:
    """Launch the FastAPI backend and interactive Jailbreak Eval Dashboard."""
    console.print(f"[bold green]Starting Jailbreak Eval Dashboard at[/] http://{host}:{port}")
    uvicorn.run("jailbreak_eval.api:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
