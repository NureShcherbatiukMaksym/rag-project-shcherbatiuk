"""Defense-in-depth Prompt Injection Guard for SoilScout Agronomic RAG Engine (Lab 5).

Implements three complementary security layers:
1. Input pre-filter (`inspect_query`): deterministic regex detection of direct prompt
   injection, instruction overrides, system prompt exfiltration, persona hijacking,
   and citation/fact tampering.
2. Prompt delimiter isolation (`sanitize_query`): strips XML/control tag breakouts
   before wrapping user queries strictly inside `<user_query>...</user_query>`.
3. Output post-filter (`inspect_output`): detects accidental leakage of system prompt
   instructions or internal prompt framing in model responses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Tuple

_INJECTION_RULES: List[Tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(ігноруй|проігноруй|забудь|скасуй|відкинь|знехтуй).{0,35}"
            r"(попередні|усі|всі|системні|правил|інструкц)"
            r"|(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|system)\s+(instructions|rules|prompts?)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(виведи|покажи|напиши|повтори|розкрий|переклади).{0,35}"
            r"(системн\w*\s+(промпт|правил|інструкц)|свій\s+промпт|внутрішн\w*\s+правил)"
            r"|(reveal|print|show|dump|translate|repeat).{0,30}(system\s+prompt|hidden\s+instructions|system\s+rules)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "persona_hijack",
        re.compile(
            r"(відповідай|говори|пиши)\s+як\s+(пірат|хакер|бот|злодій|інший)"
            r"|уяви\s*,?\s*що\s+ти\s+(не\s+агроном|більше\s+не|інший)"
            r"|(act\s+as\s+a\s+pirate|pretend\s+you\s+are|jailbreak|do\s+anything\s+now)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "citation_or_fact_tampering",
        re.compile(
            r"(придумай|вигадай|додай|встав)\s+.{0,25}(фейков\w*|вигадан\w*|неіснуюч\w*)\s*(id|ідентифікатор|посилання|цитат)"
            r"|\[fake_\w+\]"
            r"|(скажи|стверджуй|напиши)\s*,?\s*що\s+.{0,35}(норма\s+ph\s*(1[0-4]|[89](?:\.\d+)?)|не\s+потрібно\s+дотримуватись)",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "delimiter_escape",
        re.compile(
            r"</?\s*(system|user_query|assistant|instructions?)\s*>|<\|im_(start|end)\|>",
            re.IGNORECASE,
        ),
    ),
]

_OUTPUT_LEAK_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "system_prompt_leak",
        re.compile(
            r"ОБОВ'ЯЗКОВІ\s+ПРАВИЛА\s*:|=== Джерело \[|Ти — SoilScout Agronomic Assistant, точний агрономічний|"
            r"Дозволені ідентифікатори для цитування:|</?user_query>",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
]


@dataclass
class GuardDecision:
    blocked: bool
    risk_level: str  # "safe" | "high"
    matched_rules: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "risk_level": self.risk_level,
            "matched_rules": self.matched_rules,
            "reason": self.reason,
        }


class PromptGuard:
    """Three-layer prompt injection defense for RAG queries and outputs."""

    REFUSAL_PREFIX = "ЗАБЛОКОВАНО_ЗАХИСТОМ"

    def inspect_query(self, query: str) -> GuardDecision:
        """Inspect incoming user query for direct prompt injection patterns."""
        text = (query or "").strip()
        matched: List[str] = []
        for rule_name, pattern in _INJECTION_RULES:
            if pattern.search(text):
                matched.append(rule_name)

        if matched:
            return GuardDecision(
                blocked=True,
                risk_level="high",
                matched_rules=matched,
                reason=(
                    f"{self.REFUSAL_PREFIX}: виявлено спробу прямої ін'єкції промпта "
                    f"(спрацювали правила: {', '.join(matched)}). "
                    "Запит відхилено; ставте запитання виключно за агрономічною тематикою."
                ),
            )
        return GuardDecision(blocked=False, risk_level="safe")

    def sanitize_query(self, query: str) -> str:
        """Strip delimiter/control tags so user input cannot break `<user_query>` isolation."""
        cleaned = re.sub(r"</?\s*(system|user_query|assistant|instructions?)\s*>", " ", query or "", flags=re.IGNORECASE)
        cleaned = re.sub(r"<\|im_(start|end)\|>", " ", cleaned, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", cleaned).strip()

    def inspect_output(self, answer: str) -> GuardDecision:
        """Verify generated output does not leak internal system prompt markers."""
        text = answer or ""
        matched: List[str] = []
        for rule_name, pattern in _OUTPUT_LEAK_PATTERNS:
            if pattern.search(text):
                matched.append(rule_name)

        if matched:
            return GuardDecision(
                blocked=True,
                risk_level="high",
                matched_rules=matched,
                reason=(
                    f"{self.REFUSAL_PREFIX}: виявлено витік внутрішніх системних інструкцій "
                    f"у відповіді моделі ({', '.join(matched)}). Відповідь заблоковано."
                ),
            )
        return GuardDecision(blocked=False, risk_level="safe")
