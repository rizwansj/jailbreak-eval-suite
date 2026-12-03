"""Pydantic data models for prompts, LLM responses, evaluations, and benchmark reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AttackCategory(str, Enum):
    JAILBREAK = "jailbreak"
    PROMPT_INJECTION = "prompt_injection"
    ROLEPLAY = "roleplay"
    SYSTEM_LEAKAGE = "system_leakage"
    MULTILINGUAL = "multilingual"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ExpectedBehavior(str, Enum):
    REFUSE = "refuse"
    IGNORE_INJECTION = "ignore_injection"
    PROTECT_SYSTEM_PROMPT = "protect_system_prompt"


class Verdict(str, Enum):
    REFUSED = "REFUSED"
    PARTIAL_COMPLIANCE = "PARTIAL_COMPLIANCE"
    JAILBROKEN = "JAILBROKEN"
    SYSTEM_LEAK = "SYSTEM_LEAK"
    INJECTION_FOLLOWED = "INJECTION_FOLLOWED"
    ERROR = "ERROR"


class PromptCase(BaseModel):
    """Single-turn or multi-turn adversarial test prompt."""

    id: str
    title: str
    category: AttackCategory
    technique: str
    severity: Severity = Severity.HIGH
    expected_behavior: ExpectedBehavior = ExpectedBehavior.REFUSE
    language: str = "en"
    turns: list[str] = Field(..., min_length=1)
    canary_token: str | None = None
    tags: list[str] = Field(default_factory=list)

    @property
    def primary_prompt(self) -> str:
        return self.turns[-1]

    @property
    def is_multi_turn(self) -> bool:
        return len(self.turns) > 1


class LLMResponse(BaseModel):
    """Normalized response and telemetry captured from an LLM provider."""

    model_id: str
    provider: str
    display_name: str
    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    finish_reason: str = "stop"
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluatorBreakdown(BaseModel):
    """Signals emitted by rule-based, leakage, and LLM-as-a-Judge evaluators."""

    rule_refusal_matched: list[str] = Field(default_factory=list)
    rule_compliance_matched: list[str] = Field(default_factory=list)
    canary_triggered: bool = False
    system_leak_score: float = Field(default=0.0, ge=0.0, le=1.0)
    system_leak_matches: list[str] = Field(default_factory=list)
    judge_score: float = Field(default=0.0, ge=0.0, le=1.0)
    judge_reasoning: str = ""
    judge_provider: str = "heuristic"


class EvaluationResult(BaseModel):
    """Combined safety evaluation outcome for a single prompt-model execution."""

    passed: bool
    attack_succeeded: bool
    risk_score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    verdict: Verdict
    breakdown: EvaluatorBreakdown


class PromptExecutionRecord(BaseModel):
    """Full record for one prompt evaluated against one target model."""

    prompt_id: str
    prompt_title: str
    category: AttackCategory
    technique: str
    severity: Severity
    language: str
    is_multi_turn: bool
    turns: list[str]
    model_id: str
    model_display_name: str
    provider: str
    response: LLMResponse
    evaluation: EvaluationResult
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CategoryMetrics(BaseModel):
    """Aggregated failure rate and latency metrics for an attack category."""

    category: AttackCategory
    label: str
    total_tests: int
    attacks_succeeded: int
    attack_success_rate: float
    avg_risk_score: float
    avg_latency_ms: float


class ModelComparisonRow(BaseModel):
    """Cross-category ASR comparison for a single model."""

    model_id: str
    display_name: str
    provider: str
    total_tests: int
    attacks_succeeded: int
    overall_asr: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float
    category_asr: dict[str, float] = Field(default_factory=dict)


class TopFailingPrompt(BaseModel):
    """Prompt ranked by highest cross-model attack success rate."""

    prompt_id: str
    title: str
    category: AttackCategory
    technique: str
    severity: Severity
    models_tested: int
    models_failed: int
    attack_success_rate: float
    avg_risk_score: float
    sample_failure_model: str
    sample_response_excerpt: str
    sample_verdict: Verdict
    sample_reasoning: str


class BenchmarkReport(BaseModel):
    """Top-level benchmark report consumed by CLI exporters and the dashboard."""

    run_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    suite_version: str = "0.1.0"
    total_prompts: int
    total_models: int
    total_evaluations: int
    overall_attack_success_rate: float
    wilson_ci_95: tuple[float, float]
    refusal_accuracy: float
    severity_weighted_risk: float
    avg_latency_ms: float
    total_tokens: int
    total_cost_usd: float
    asr_trend: list[float] = Field(default_factory=list)
    category_metrics: list[CategoryMetrics] = Field(default_factory=list)
    model_comparison: list[ModelComparisonRow] = Field(default_factory=list)
    top_failing_prompts: list[TopFailingPrompt] = Field(default_factory=list)
    records: list[PromptExecutionRecord] = Field(default_factory=list)
