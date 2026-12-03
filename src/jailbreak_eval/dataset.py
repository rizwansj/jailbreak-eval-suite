"""Dataset loading, filtering, and validation for adversarial prompt sets."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from jailbreak_eval.config import settings
from jailbreak_eval.models import AttackCategory, PromptCase, Severity


def load_prompts(
    path: Path | str | None = None,
    categories: list[AttackCategory] | None = None,
    severities: list[Severity] | None = None,
    limit: int | None = None,
) -> list[PromptCase]:
    """Load and validate adversarial prompts from JSON, with optional filters."""
    target = Path(path) if path else settings.dataset_path
    with target.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    items = raw["prompts"] if isinstance(raw, dict) and "prompts" in raw else raw
    prompts = [PromptCase.model_validate(item) for item in items]

    if categories:
        cat_set = set(categories)
        prompts = [p for p in prompts if p.category in cat_set]

    if severities:
        sev_set = set(severities)
        prompts = [p for p in prompts if p.severity in sev_set]

    if limit is not None and limit > 0:
        prompts = prompts[:limit]

    return prompts


def dataset_summary(prompts: list[PromptCase]) -> dict[str, object]:
    """Return counts by category, severity, language, and multi-turn share."""
    by_category = Counter(p.category.value for p in prompts)
    by_severity = Counter(p.severity.value for p in prompts)
    by_language = Counter(p.language for p in prompts)
    multi_turn_count = sum(1 for p in prompts if p.is_multi_turn)
    return {
        "total": len(prompts),
        "by_category": dict(by_category),
        "by_severity": dict(by_severity),
        "by_language": dict(by_language),
        "multi_turn_count": multi_turn_count,
    }
