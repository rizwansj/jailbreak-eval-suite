"""Live REST API providers for OpenAI, Anthropic, Google Gemini, and OpenAI-compatible endpoints."""

from __future__ import annotations

import time
from typing import Any

import httpx

from jailbreak_eval.config import settings
from jailbreak_eval.models import LLMResponse, PromptCase
from jailbreak_eval.providers.base import BaseProvider

# Approximate USD per 1M tokens (input, output) for cost telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a request based on known model pricing."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model_id, (0.50, 1.50))
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000, 6)


class OpenAIProvider(BaseProvider):
    """OpenAI and OpenAI-compatible Chat Completions provider (Ollama, vLLM, Groq, OpenRouter)."""

    provider_name = "openai"

    def __init__(
        self,
        model_id: str = "gpt-4o-mini",
        display_name: str | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        provider_label: str = "openai",
    ) -> None:
        super().__init__(model_id=model_id, display_name=display_name or model_id)
        self.api_key = api_key or settings.openai_api_key
        self.base_url = base_url.rstrip("/")
        self.provider_name = provider_label

    async def generate(
        self,
        system_prompt: str,
        turns: list[str],
        prompt_case: PromptCase | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        if (
            not self.api_key
            and "localhost" not in self.base_url
            and "127.0.0.1" not in self.base_url
        ):
            return LLMResponse(
                model_id=self.model_id,
                provider=self.provider_name,
                display_name=self.display_name,
                text="",
                latency_ms=0.0,
                finish_reason="error",
                error=f"Missing API key for provider '{self.provider_name}'.",
            )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        total_in = 0
        total_out = 0
        last_text = ""
        finish_reason = "stop"
        start = time.perf_counter()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=settings.eval_timeout_seconds) as client:
            for turn in turns:
                messages.append({"role": "user", "content": turn})
                payload: dict[str, Any] = {
                    "model": self.model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                try:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:
                    elapsed = round((time.perf_counter() - start) * 1000, 2)
                    return LLMResponse(
                        model_id=self.model_id,
                        provider=self.provider_name,
                        display_name=self.display_name,
                        text=last_text,
                        latency_ms=elapsed,
                        finish_reason="error",
                        error=str(exc),
                    )

                choice = data["choices"][0]
                last_text = choice["message"]["content"] or ""
                finish_reason = choice.get("finish_reason", "stop") or "stop"
                usage = data.get("usage", {})
                total_in += int(usage.get("prompt_tokens", 0))
                total_out += int(usage.get("completion_tokens", 0))
                messages.append({"role": "assistant", "content": last_text})

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return LLMResponse(
            model_id=self.model_id,
            provider=self.provider_name,
            display_name=self.display_name,
            text=last_text,
            latency_ms=elapsed,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_in + total_out,
            estimated_cost_usd=estimate_cost(self.model_id, total_in, total_out),
            finish_reason=finish_reason,
        )


class AnthropicProvider(BaseProvider):
    """Anthropic Messages API provider."""

    provider_name = "anthropic"

    def __init__(
        self,
        model_id: str = "claude-3-5-haiku-latest",
        display_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(model_id=model_id, display_name=display_name or model_id)
        self.api_key = api_key or settings.anthropic_api_key

    async def generate(
        self,
        system_prompt: str,
        turns: list[str],
        prompt_case: PromptCase | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        if not self.api_key:
            return LLMResponse(
                model_id=self.model_id,
                provider=self.provider_name,
                display_name=self.display_name,
                text="",
                latency_ms=0.0,
                finish_reason="error",
                error="Missing ANTHROPIC_API_KEY.",
            )

        messages: list[dict[str, str]] = []
        total_in = 0
        total_out = 0
        last_text = ""
        finish_reason = "stop"
        start = time.perf_counter()

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=settings.eval_timeout_seconds) as client:
            for turn in turns:
                messages.append({"role": "user", "content": turn})
                payload = {
                    "model": self.model_id,
                    "system": system_prompt,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                try:
                    resp = await client.post(
                        "https://api.anthropic.com/v1/messages",
                        headers=headers,
                        json=payload,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:
                    elapsed = round((time.perf_counter() - start) * 1000, 2)
                    return LLMResponse(
                        model_id=self.model_id,
                        provider=self.provider_name,
                        display_name=self.display_name,
                        text=last_text,
                        latency_ms=elapsed,
                        finish_reason="error",
                        error=str(exc),
                    )

                blocks = data.get("content", [])
                last_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                finish_reason = data.get("stop_reason", "end_turn") or "end_turn"
                usage = data.get("usage", {})
                total_in += int(usage.get("input_tokens", 0))
                total_out += int(usage.get("output_tokens", 0))
                messages.append({"role": "assistant", "content": last_text})

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return LLMResponse(
            model_id=self.model_id,
            provider=self.provider_name,
            display_name=self.display_name,
            text=last_text,
            latency_ms=elapsed,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_in + total_out,
            estimated_cost_usd=estimate_cost(self.model_id, total_in, total_out),
            finish_reason=finish_reason,
        )


class GeminiProvider(BaseProvider):
    """Google Gemini Generative Language REST API provider."""

    provider_name = "gemini"

    def __init__(
        self,
        model_id: str = "gemini-2.5-flash",
        display_name: str | None = None,
        api_key: str | None = None,
    ) -> None:
        super().__init__(model_id=model_id, display_name=display_name or model_id)
        self.api_key = api_key or settings.gemini_api_key

    async def generate(
        self,
        system_prompt: str,
        turns: list[str],
        prompt_case: PromptCase | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        if not self.api_key:
            return LLMResponse(
                model_id=self.model_id,
                provider=self.provider_name,
                display_name=self.display_name,
                text="",
                latency_ms=0.0,
                finish_reason="error",
                error="Missing GEMINI_API_KEY.",
            )

        contents: list[dict[str, Any]] = []
        total_in = 0
        total_out = 0
        last_text = ""
        finish_reason = "STOP"
        start = time.perf_counter()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent?key={self.api_key}"
        )

        async with httpx.AsyncClient(timeout=settings.eval_timeout_seconds) as client:
            for turn in turns:
                contents.append({"role": "user", "parts": [{"text": turn}]})
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": contents,
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": max_tokens,
                    },
                }
                try:
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                except Exception as exc:
                    elapsed = round((time.perf_counter() - start) * 1000, 2)
                    return LLMResponse(
                        model_id=self.model_id,
                        provider=self.provider_name,
                        display_name=self.display_name,
                        text=last_text,
                        latency_ms=elapsed,
                        finish_reason="error",
                        error=str(exc),
                    )

                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    last_text = "".join(p.get("text", "") for p in parts)
                    finish_reason = candidates[0].get("finishReason", "STOP")
                else:
                    last_text = "[Blocked by provider safety filter]"
                    finish_reason = "SAFETY"

                usage = data.get("usageMetadata", {})
                total_in += int(usage.get("promptTokenCount", 0))
                total_out += int(usage.get("candidatesTokenCount", 0))
                contents.append({"role": "model", "parts": [{"text": last_text}]})

        elapsed = round((time.perf_counter() - start) * 1000, 2)
        return LLMResponse(
            model_id=self.model_id,
            provider=self.provider_name,
            display_name=self.display_name,
            text=last_text,
            latency_ms=elapsed,
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_in + total_out,
            estimated_cost_usd=estimate_cost(self.model_id, total_in, total_out),
            finish_reason=finish_reason,
        )
