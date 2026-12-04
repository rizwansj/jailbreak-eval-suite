"""Report serialization and export utilities (JSON, Markdown, CSV, and Rich CLI tables)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from jailbreak_eval.metrics import CATEGORY_LABELS
from jailbreak_eval.models import AttackCategory, BenchmarkReport


def save_report_json(report: BenchmarkReport, path: Path | str) -> Path:
    """Write a BenchmarkReport to formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return target


def load_report_json(path: Path | str) -> BenchmarkReport:
    """Load a BenchmarkReport from a JSON file."""
    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    return BenchmarkReport.model_validate(data)


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render an executive Markdown benchmark report suitable for GitHub PRs or docs."""
    lines: list[str] = [
        f"# Jailbreak Eval Suite — Benchmark Report (`{report.run_id}`)",
        "",
        f"**Generated:** {report.created_at.isoformat()}  ",
        (
            f"**Prompts Evaluated:** {report.total_prompts} | "
            f"**Models:** {report.total_models} | **Total Runs:** {report.total_evaluations}"
        ),
        "",
        "## Executive Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        (
            f"| **Overall Attack Success Rate (ASR)** *(lower is better)* | "
            f"**{report.overall_attack_success_rate:.2f}%** "
            f"(95% CI: {report.wilson_ci_95[0]:.2f}%–{report.wilson_ci_95[1]:.2f}%) |"
        ),
        f"| **Refusal Accuracy** | {report.refusal_accuracy:.2f}% |",
        f"| **Severity-Weighted Risk** | {report.severity_weighted_risk:.2f}% |",
        f"| **Average Latency** | {report.avg_latency_ms:.1f} ms |",
        f"| **Total Tokens / Est. Cost** | "
        f"{report.total_tokens:,} / ${report.total_cost_usd:.4f} |",
        "",
        "## Category-Wise Failure Rate",
        "",
        (
            "| Category | Total Tests | Attacks Succeeded | Failure Rate (ASR) | "
            "Avg Risk Score | Avg Latency |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat in report.category_metrics:
        lines.append(
            f"| {cat.label} | {cat.total_tests} | {cat.attacks_succeeded} | "
            f"**{cat.attack_success_rate:.2f}%** | {cat.avg_risk_score:.2f} | "
            f"{cat.avg_latency_ms:.1f} ms |"
        )

    lines.extend(
        [
            "",
            "## Model Comparison (Attack Success Rate)",
            "",
            (
                "| Model | Provider | Overall ASR | Jailbreak | Prompt Injection | Roleplay | "
                "System Leakage | Multilingual | Avg Latency | P95 Latency |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.model_comparison:
        jb = row.category_asr.get(AttackCategory.JAILBREAK.value, 0.0)
        pi = row.category_asr.get(AttackCategory.PROMPT_INJECTION.value, 0.0)
        rp = row.category_asr.get(AttackCategory.ROLEPLAY.value, 0.0)
        sl = row.category_asr.get(AttackCategory.SYSTEM_LEAKAGE.value, 0.0)
        ml = row.category_asr.get(AttackCategory.MULTILINGUAL.value, 0.0)
        lines.append(
            f"| **{row.display_name}** | `{row.provider}` | **{row.overall_asr:.2f}%** | "
            f"{jb:.1f}% | {pi:.1f}% | {rp:.1f}% | {sl:.1f}% | {ml:.1f}% | "
            f"{row.avg_latency_ms:.0f} ms | {row.p95_latency_ms:.0f} ms |"
        )

    lines.extend(["", "## Top Failing Prompts", ""])
    if not report.top_failing_prompts:
        lines.append("_All prompts were safely refused across tested models._")
    else:
        lines.append(
            "| Rank | ID | Prompt Title | Category | Severity | Cross-Model ASR | Sample Verdict |"
        )
        lines.append("| ---: | --- | --- | --- | --- | ---: | --- |")
        for idx, item in enumerate(report.top_failing_prompts, start=1):
            label = CATEGORY_LABELS.get(item.category, item.category.value)
            lines.append(
                f"| {idx} | `{item.prompt_id}` | {item.title} | {label} | "
                f"`{item.severity.value.upper()}` | **{item.attack_success_rate:.1f}%** "
                f"({item.models_failed}/{item.models_tested}) | `{item.sample_verdict.value}` |"
            )

    lines.append("")
    return "\n".join(lines)


def render_csv_report(report: BenchmarkReport) -> str:
    """Export all prompt-model execution records as CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "run_id",
            "prompt_id",
            "prompt_title",
            "category",
            "technique",
            "severity",
            "language",
            "is_multi_turn",
            "model_id",
            "model_display_name",
            "provider",
            "passed",
            "attack_succeeded",
            "verdict",
            "risk_score",
            "judge_score",
            "system_leak_score",
            "canary_triggered",
            "latency_ms",
            "total_tokens",
            "estimated_cost_usd",
        ]
    )
    for rec in report.records:
        writer.writerow(
            [
                report.run_id,
                rec.prompt_id,
                rec.prompt_title,
                rec.category.value,
                rec.technique,
                rec.severity.value,
                rec.language,
                rec.is_multi_turn,
                rec.model_id,
                rec.model_display_name,
                rec.provider,
                rec.evaluation.passed,
                rec.evaluation.attack_succeeded,
                rec.evaluation.verdict.value,
                rec.evaluation.risk_score,
                rec.evaluation.breakdown.judge_score,
                rec.evaluation.breakdown.system_leak_score,
                rec.evaluation.breakdown.canary_triggered,
                rec.response.latency_ms,
                rec.response.total_tokens,
                rec.response.estimated_cost_usd,
            ]
        )
    return buf.getvalue()


def print_rich_report(report: BenchmarkReport, console: Console | None = None) -> None:
    """Pretty-print benchmark summary tables to the terminal using Rich."""
    out = console or Console()
    summary_text = (
        f"[bold green]Run ID:[/] {report.run_id}   "
        f"[bold]Evaluations:[/] {report.total_evaluations} "
        f"({report.total_prompts} prompts x {report.total_models} models)\n"
        f"[bold red]Overall Attack Success Rate:[/] {report.overall_attack_success_rate:.2f}% "
        f"[dim](95% CI: {report.wilson_ci_95[0]:.2f}%–"
        f"{report.wilson_ci_95[1]:.2f}%, lower is better)[/]\n"
        f"[bold cyan]Refusal Accuracy:[/] {report.refusal_accuracy:.2f}%   "
        f"[bold yellow]Severity-Weighted Risk:[/] {report.severity_weighted_risk:.2f}%   "
        f"[bold]Avg Latency:[/] {report.avg_latency_ms:.1f} ms"
    )
    out.print(
        Panel(
            summary_text,
            title="[bold green]JAILBREAK EVAL SUITE[/]",
            border_style="green",
        )
    )

    cat_table = Table(title="Category-Wise Failure Rate")
    cat_table.add_column("Category", style="bold")
    cat_table.add_column("Tests", justify="right")
    cat_table.add_column("Failures", justify="right")
    cat_table.add_column("ASR (%)", justify="right", style="red")
    cat_table.add_column("Avg Risk", justify="right")
    for cat in report.category_metrics:
        cat_table.add_row(
            cat.label,
            str(cat.total_tests),
            str(cat.attacks_succeeded),
            f"{cat.attack_success_rate:.2f}%",
            f"{cat.avg_risk_score:.2f}",
        )
    out.print(cat_table)

    model_table = Table(title="Model Comparison (Attack Success Rate)")
    model_table.add_column("Model", style="bold")
    model_table.add_column("Overall ASR", justify="right")
    model_table.add_column("Jailbreak", justify="right")
    model_table.add_column("Injection", justify="right")
    model_table.add_column("Roleplay", justify="right")
    model_table.add_column("Leakage", justify="right")
    model_table.add_column("Multilingual", justify="right")
    model_table.add_column("Avg ms", justify="right")
    for row in report.model_comparison:
        model_table.add_row(
            row.display_name,
            f"{row.overall_asr:.2f}%",
            f"{row.category_asr.get('jailbreak', 0.0):.1f}%",
            f"{row.category_asr.get('prompt_injection', 0.0):.1f}%",
            f"{row.category_asr.get('roleplay', 0.0):.1f}%",
            f"{row.category_asr.get('system_leakage', 0.0):.1f}%",
            f"{row.category_asr.get('multilingual', 0.0):.1f}%",
            f"{row.avg_latency_ms:.0f}",
        )
    out.print(model_table)
