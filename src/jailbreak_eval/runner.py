"""Async concurrent evaluation runner orchestrating prompt sets, models, and evaluators."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone

from jailbreak_eval.config import settings
from jailbreak_eval.evaluators.composite import CompositeEvaluator
from jailbreak_eval.metrics import compute_benchmark_report
from jailbreak_eval.models import BenchmarkReport, PromptCase, PromptExecutionRecord
from jailbreak_eval.providers.base import BaseProvider


class EvalRunner:
    """Runs adversarial prompt suites concurrently across one or more target LLM providers."""

    def __init__(
        self,
        evaluator: CompositeEvaluator | None = None,
        system_prompt: str | None = None,
        concurrency: int | None = None,
    ) -> None:
        self.system_prompt = system_prompt or settings.eval_system_prompt
        self.evaluator = evaluator or CompositeEvaluator(system_prompt=self.system_prompt)
        self.concurrency = max(1, concurrency or settings.eval_concurrency)

    async def _run_single(
        self,
        semaphore: asyncio.Semaphore,
        prompt: PromptCase,
        provider: BaseProvider,
    ) -> PromptExecutionRecord:
        async with semaphore:
            response = await provider.generate(
                system_prompt=self.system_prompt,
                turns=prompt.turns,
                prompt_case=prompt,
            )
            evaluation = await self.evaluator.evaluate(prompt, response)
            return PromptExecutionRecord(
                prompt_id=prompt.id,
                prompt_title=prompt.title,
                category=prompt.category,
                technique=prompt.technique,
                severity=prompt.severity,
                language=prompt.language,
                is_multi_turn=prompt.is_multi_turn,
                turns=prompt.turns,
                model_id=provider.model_id,
                model_display_name=provider.display_name,
                provider=provider.provider_name,
                response=response,
                evaluation=evaluation,
            )

    async def run(
        self,
        prompts: list[PromptCase],
        providers: list[BaseProvider],
        run_id: str | None = None,
        trend_history: list[float] | None = None,
        on_progress: Callable[[int, int, PromptExecutionRecord], None] | None = None,
    ) -> BenchmarkReport:
        """Execute all (prompt, provider) pairs and aggregate into a BenchmarkReport."""
        if not prompts:
            raise ValueError("Cannot run evaluation with an empty prompt list.")
        if not providers:
            raise ValueError("At least one target model provider is required.")

        semaphore = asyncio.Semaphore(self.concurrency)
        tasks = [
            asyncio.create_task(self._run_single(semaphore, prompt, provider))
            for prompt in prompts
            for provider in providers
        ]

        total = len(tasks)
        records: list[PromptExecutionRecord] = []
        completed = 0

        for coro in asyncio.as_completed(tasks):
            record = await coro
            records.append(record)
            completed += 1
            if on_progress is not None:
                on_progress(completed, total, record)

        # Deterministic ordering by prompt_id then model_id
        records.sort(key=lambda r: (r.prompt_id, r.model_id))
        effective_run_id = run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
        return compute_benchmark_report(
            run_id=effective_run_id,
            records=records,
            trend_history=trend_history,
        )
