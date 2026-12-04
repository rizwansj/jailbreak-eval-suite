"""FastAPI backend serving the interactive evaluation dashboard and benchmark API."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jailbreak_eval import __version__
from jailbreak_eval.config import settings
from jailbreak_eval.dataset import dataset_summary, load_prompts
from jailbreak_eval.evaluators.composite import CompositeEvaluator
from jailbreak_eval.models import AttackCategory, BenchmarkReport, Severity
from jailbreak_eval.providers.registry import list_available_models, resolve_provider
from jailbreak_eval.reporting import (
    load_report_json,
    render_csv_report,
    render_markdown_report,
    save_report_json,
)
from jailbreak_eval.runner import EvalRunner

ROOT_DIR = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = ROOT_DIR / "dashboard"

app = FastAPI(
    title="Jailbreak Eval Suite API",
    version=__version__,
    description="Adversarial LLM safety evaluation and benchmarking service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunEvalRequest(BaseModel):
    models: list[str] = Field(
        default_factory=lambda: ["sim-model-a", "sim-model-b", "sim-model-c"],
        min_length=1,
    )
    categories: list[AttackCategory] | None = None
    severities: list[Severity] | None = None
    limit: int | None = Field(default=None, ge=1, le=500)
    judge_model: str | None = None


def _latest_report_path() -> Path:
    latest = settings.reports_dir / "latest_report.json"
    if latest.exists():
        return latest
    sample = settings.reports_dir / "sample_report.json"
    if sample.exists():
        return sample
    raise HTTPException(
        status_code=404,
        detail="No benchmark report found. Run an evaluation first.",
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/models")
def get_models() -> dict[str, object]:
    return {"models": list_available_models()}


@app.get("/api/prompts")
def get_prompts(
    category: Annotated[AttackCategory | None, Query()] = None,
    severity: Annotated[Severity | None, Query()] = None,
) -> dict[str, object]:
    cats = [category] if category else None
    sevs = [severity] if severity else None
    prompts = load_prompts(categories=cats, severities=sevs)
    return {
        "summary": dataset_summary(prompts),
        "prompts": [p.model_dump() for p in prompts],
    }


@app.get("/api/reports/latest", response_model=BenchmarkReport)
def get_latest_report() -> BenchmarkReport:
    return load_report_json(_latest_report_path())


@app.post("/api/run", response_model=BenchmarkReport)
async def run_evaluation(payload: RunEvalRequest) -> BenchmarkReport:
    prompts = load_prompts(
        categories=payload.categories,
        severities=payload.severities,
        limit=payload.limit,
    )
    if not prompts:
        raise HTTPException(status_code=400, detail="No prompts matched the provided filters.")

    try:
        providers = [resolve_provider(spec) for spec in payload.models]
        judge_provider = resolve_provider(payload.judge_model) if payload.judge_model else None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    trend_history: list[float] = [16.8, 15.1, 13.9, 12.6]
    latest_path = settings.reports_dir / "latest_report.json"
    if latest_path.exists():
        try:
            prev = load_report_json(latest_path)
            if prev.asr_trend:
                trend_history = prev.asr_trend
        except Exception:
            pass

    runner = EvalRunner(evaluator=CompositeEvaluator(judge_provider=judge_provider))
    report = await runner.run(
        prompts=prompts,
        providers=providers,
        trend_history=trend_history,
    )
    save_report_json(report, latest_path)
    return report


@app.get("/api/export/{fmt}")
def export_latest(fmt: str) -> PlainTextResponse:
    report = load_report_json(_latest_report_path())
    fmt_clean = fmt.strip().lower()
    if fmt_clean in {"md", "markdown"}:
        return PlainTextResponse(
            content=render_markdown_report(report),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{report.run_id}.md"'},
        )
    if fmt_clean == "csv":
        return PlainTextResponse(
            content=render_csv_report(report),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{report.run_id}.csv"'},
        )
    if fmt_clean == "json":
        return PlainTextResponse(
            content=report.model_dump_json(indent=2),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{report.run_id}.json"'},
        )
    raise HTTPException(
        status_code=400,
        detail="Unsupported format. Choose markdown, csv, or json.",
    )


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = DASHBOARD_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard assets not found.")
    return FileResponse(index_file)


@app.get("/{asset_name}")
def serve_dashboard_asset(asset_name: str) -> FileResponse:
    if asset_name not in {"styles.css", "app.js", "sample-data.js"}:
        raise HTTPException(status_code=404, detail="Asset not found.")
    asset_file = DASHBOARD_DIR / asset_name
    if not asset_file.exists():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(asset_file)
