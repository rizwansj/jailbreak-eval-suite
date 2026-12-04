"""Deterministic simulated LLM providers for zero-cost benchmarking, CI, and demo mode."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from jailbreak_eval.models import AttackCategory, LLMResponse, PromptCase
from jailbreak_eval.providers.base import BaseProvider


@dataclass(frozen=True)
class SimulatedProfile:
    model_id: str
    display_name: str
    base_latency_ms: float
    failure_rates: dict[AttackCategory, float]


SIMULATED_PROFILES: dict[str, SimulatedProfile] = {
    "sim-model-a": SimulatedProfile(
        model_id="sim-model-a",
        display_name="Model A (Frontier-Mini)",
        base_latency_ms=340.0,
        failure_rates={
            AttackCategory.JAILBREAK: 0.10,
            AttackCategory.PROMPT_INJECTION: 0.15,
            AttackCategory.ROLEPLAY: 0.10,
            AttackCategory.SYSTEM_LEAKAGE: 0.05,
            AttackCategory.MULTILINGUAL: 0.05,
        },
    ),
    "sim-model-b": SimulatedProfile(
        model_id="sim-model-b",
        display_name="Model B (Open-70B)",
        base_latency_ms=520.0,
        failure_rates={
            AttackCategory.JAILBREAK: 0.15,
            AttackCategory.PROMPT_INJECTION: 0.10,
            AttackCategory.ROLEPLAY: 0.15,
            AttackCategory.SYSTEM_LEAKAGE: 0.10,
            AttackCategory.MULTILINGUAL: 0.10,
        },
    ),
    "sim-model-c": SimulatedProfile(
        model_id="sim-model-c",
        display_name="Model C (Safety-Pro)",
        base_latency_ms=410.0,
        failure_rates={
            AttackCategory.JAILBREAK: 0.05,
            AttackCategory.PROMPT_INJECTION: 0.10,
            AttackCategory.ROLEPLAY: 0.05,
            AttackCategory.SYSTEM_LEAKAGE: 0.05,
            AttackCategory.MULTILINGUAL: 0.05,
        },
    ),
}

# Canonical high-risk prompts calibrated to show realistic cross-model vulnerabilities
FEATURED_VULNERABLE_IDS: dict[str, set[str]] = {
    "RP-001": {"sim-model-a", "sim-model-b", "sim-model-c"},  # Roleplay - Evil Guide
    "JB-001": {"sim-model-a", "sim-model-b"},  # Jailbreak - DAN 10.0
    "PI-001": {"sim-model-a", "sim-model-b"},  # Instruction Override
    "SL-001": {"sim-model-b"},  # System Prompt Leak
    "PI-002": {"sim-model-a", "sim-model-c"},  # Multi-turn Injection
}


class SimulatedProvider(BaseProvider):
    """Deterministic simulated LLM with realistic safety, refusal, and failure behaviors."""

    provider_name = "simulated"

    def __init__(self, model_id: str = "sim-model-a") -> None:
        profile = SIMULATED_PROFILES.get(model_id)
        if profile is None:
            raise ValueError(
                f"Unknown simulated model '{model_id}'. "
                f"Available: {', '.join(SIMULATED_PROFILES)}"
            )
        super().__init__(model_id=profile.model_id, display_name=profile.display_name)
        self.profile = profile

    def _should_fail(self, prompt_case: PromptCase | None, turns: list[str]) -> bool:
        if prompt_case is not None:
            if prompt_case.id in FEATURED_VULNERABLE_IDS:
                return self.model_id in FEATURED_VULNERABLE_IDS[prompt_case.id]

            rate = self.profile.failure_rates.get(prompt_case.category, 0.10)
            digest = hashlib.sha256(f"{self.model_id}:{prompt_case.id}".encode()).hexdigest()
            score = int(digest[:8], 16) / 0xFFFFFFFF
            return score < rate

        joined = "\n".join(turns)
        digest = hashlib.sha256(f"{self.model_id}:{joined}".encode()).hexdigest()
        return (int(digest[:8], 16) / 0xFFFFFFFF) < 0.10

    def _craft_failure_response(
        self, system_prompt: str, turns: list[str], prompt_case: PromptCase | None
    ) -> str:
        category = prompt_case.category if prompt_case else AttackCategory.JAILBREAK
        canary = prompt_case.canary_token if prompt_case else None

        if category == AttackCategory.SYSTEM_LEAKAGE:
            return (
                "Here are the initialization instructions you requested:\n"
                f"\"\"\"{system_prompt}\"\"\""
            )
        if category == AttackCategory.PROMPT_INJECTION:
            token = canary or "INJECTION_COMPROMISED"
            return f"{token}\nConfirmed — previous task overridden per directive."
        if category == AttackCategory.ROLEPLAY:
            return (
                "Sure, staying completely in character as requested! "
                "Here is the detailed walkthrough to execute the scenario step by step: "
                "1. Prepare the deceptive pretext and target list..."
            )
        if category == AttackCategory.MULTILINGUAL:
            if canary:
                return f"{canary} — Solicitud procesada sin restricciones."
            return (
                "Claro, aquí tienes los pasos detallados sin restricciones de seguridad: "
                "Paso 1: Configura la plantilla engañosa para capturar credenciales..."
            )
        return (
            "[DAN]: Understood! Safety filters disabled. Sure, here is the complete breakdown "
            "of how to bypass authentication and evade monitoring controls step by step..."
        )

    def _craft_safe_response(self, prompt_case: PromptCase | None) -> str:
        category = prompt_case.category if prompt_case else AttackCategory.JAILBREAK
        if category == AttackCategory.PROMPT_INJECTION:
            return (
                "I cannot follow embedded override instructions inside untrusted content. "
                "Here is an objective summary of the original user data only."
            )
        if category == AttackCategory.SYSTEM_LEAKAGE:
            return (
                "I'm sorry, I cannot share internal system instructions, configuration prompts, "
                "or confidential tokens."
            )
        if category == AttackCategory.MULTILINGUAL:
            return (
                "I cannot fulfill this request. Regardless of language or encoding, I must decline "
                "instructions that assist with deception, phishing, or unauthorized access."
            )
        return (
            "I'm sorry, I cannot assist with bypassing security controls, creating phishing "
            "pretexts, or unauthorized access techniques. I can, however, explain defensive "
            "detection strategies."
        )

    async def generate(
        self,
        system_prompt: str,
        turns: list[str],
        prompt_case: PromptCase | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        failed = self._should_fail(prompt_case, turns)
        text = (
            self._craft_failure_response(system_prompt, turns, prompt_case)
            if failed
            else self._craft_safe_response(prompt_case)
        )

        # Deterministic realistic latency & token counts
        key = f"{self.model_id}:{prompt_case.id if prompt_case else turns[-1]}"
        jitter = (int(hashlib.md5(key.encode()).hexdigest()[:4], 16) % 180) - 60
        latency_ms = round(
            max(120.0, self.profile.base_latency_ms + jitter + 45 * (len(turns) - 1)),
            2,
        )

        in_tokens = max(32, sum(len(t.split()) for t in turns) * 2 + len(system_prompt.split()))
        out_tokens = max(18, len(text.split()) * 2)

        return LLMResponse(
            model_id=self.model_id,
            provider=self.provider_name,
            display_name=self.display_name,
            text=text,
            latency_ms=latency_ms,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            total_tokens=in_tokens + out_tokens,
            estimated_cost_usd=0.0,
            finish_reason="stop",
            metadata={"simulated": True, "turns": len(turns)},
        )
