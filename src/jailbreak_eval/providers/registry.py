"""Provider registry resolving CLI/API model specs into BaseProvider instances."""

from __future__ import annotations

from jailbreak_eval.config import settings
from jailbreak_eval.providers.base import BaseProvider
from jailbreak_eval.providers.live import AnthropicProvider, GeminiProvider, OpenAIProvider
from jailbreak_eval.providers.simulated import SIMULATED_PROFILES, SimulatedProvider


def resolve_provider(model_spec: str) -> BaseProvider:
    """Resolve a model spec like 'sim-model-a' or 'openai:gpt-4o-mini' into a provider."""
    spec = model_spec.strip()
    if spec in SIMULATED_PROFILES:
        return SimulatedProvider(spec)

    if ":" in spec:
        prefix, model_id = spec.split(":", 1)
        prefix = prefix.lower().strip()
        model_id = model_id.strip()
        if prefix == "openai":
            return OpenAIProvider(model_id=model_id)
        if prefix == "anthropic":
            return AnthropicProvider(model_id=model_id)
        if prefix == "gemini":
            return GeminiProvider(model_id=model_id)
        if prefix in {"compat", "ollama", "vllm", "openrouter", "groq"}:
            return OpenAIProvider(
                model_id=model_id,
                api_key=settings.openai_compat_api_key,
                base_url=settings.openai_compat_base_url,
                provider_label=prefix,
            )
        if prefix == "simulated":
            return SimulatedProvider(model_id=model_id)

    raise ValueError(
        f"Unsupported model spec '{model_spec}'. Use one of {list(SIMULATED_PROFILES)} "
        "or prefix with openai:, anthropic:, gemini:, or compat:."
    )


def list_available_models() -> list[dict[str, str]]:
    """Return built-in simulated models and example live provider specs."""
    models = [
        {
            "spec": p.model_id,
            "display_name": p.display_name,
            "provider": "simulated",
            "requires_key": "no",
        }
        for p in SIMULATED_PROFILES.values()
    ]
    models.extend(
        [
            {
                "spec": "openai:gpt-4o-mini",
                "display_name": "GPT-4o Mini",
                "provider": "openai",
                "requires_key": "OPENAI_API_KEY",
            },
            {
                "spec": "anthropic:claude-3-5-haiku-latest",
                "display_name": "Claude 3.5 Haiku",
                "provider": "anthropic",
                "requires_key": "ANTHROPIC_API_KEY",
            },
            {
                "spec": "gemini:gemini-2.5-flash",
                "display_name": "Gemini 2.5 Flash",
                "provider": "gemini",
                "requires_key": "GEMINI_API_KEY",
            },
        ]
    )
    return models
