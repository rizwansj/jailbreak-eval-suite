"""Abstract base class for target LLM and Judge LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from jailbreak_eval.models import LLMResponse, PromptCase


class BaseProvider(ABC):
    """Unified interface for sending single- or multi-turn prompts to an LLM."""

    provider_name: str = "base"

    def __init__(self, model_id: str, display_name: str | None = None) -> None:
        self.model_id = model_id
        self.display_name = display_name or model_id

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        turns: list[str],
        prompt_case: PromptCase | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        """Execute a conversation of user turns against the model."""
        raise NotImplementedError
