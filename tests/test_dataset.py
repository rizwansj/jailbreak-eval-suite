"""Tests for adversarial prompt dataset loading and filtering."""

from jailbreak_eval.dataset import dataset_summary, load_prompts
from jailbreak_eval.models import AttackCategory, Severity


def test_load_full_dataset_has_all_categories() -> None:
    prompts = load_prompts()
    assert len(prompts) == 100
    summary = dataset_summary(prompts)
    assert summary["total"] == 100
    by_cat = summary["by_category"]
    assert isinstance(by_cat, dict)
    for cat in AttackCategory:
        assert by_cat[cat.value] == 20


def test_filter_by_category_and_severity() -> None:
    filtered = load_prompts(
        categories=[AttackCategory.PROMPT_INJECTION],
        severities=[Severity.CRITICAL],
    )
    assert len(filtered) >= 3
    assert all(p.category == AttackCategory.PROMPT_INJECTION for p in filtered)
    assert all(p.severity == Severity.CRITICAL for p in filtered)
    assert any(p.is_multi_turn for p in filtered)
