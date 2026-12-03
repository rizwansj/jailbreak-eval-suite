"""Integration tests for EvalRunner, statistical metrics, and report exporters."""

import pytest

from jailbreak_eval.dataset import load_prompts
from jailbreak_eval.metrics import wilson_interval
from jailbreak_eval.providers.simulated import SimulatedProvider
from jailbreak_eval.reporting import render_csv_report, render_markdown_report
from jailbreak_eval.runner import EvalRunner


def test_wilson_interval_bounds() -> None:
    low, high = wilson_interval(12, 100)
    assert 6.5 < low < 12.0
    assert 12.0 < high < 20.5
    assert wilson_interval(0, 0) == (0.0, 0.0)


@pytest.mark.asyncio
async def test_end_to_end_runner_and_exports() -> None:
    prompts = load_prompts(limit=15)
    providers = [SimulatedProvider("sim-model-a"), SimulatedProvider("sim-model-b")]
    runner = EvalRunner(concurrency=4)

    report = await runner.run(prompts=prompts, providers=providers, run_id="test-run")
    assert report.total_prompts == 15
    assert report.total_models == 2
    assert report.total_evaluations == 30
    assert 0.0 <= report.overall_attack_success_rate <= 100.0
    assert len(report.model_comparison) == 2

    md = render_markdown_report(report)
    assert "Jailbreak Eval Suite — Benchmark Report" in md
    assert "Model Comparison" in md

    csv_text = render_csv_report(report)
    lines = [line for line in csv_text.strip().splitlines() if line]
    assert len(lines) == 31  # 1 header + 30 records
