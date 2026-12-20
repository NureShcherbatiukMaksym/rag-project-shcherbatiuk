"""Output contract validator for SoilScout Agronomic RAG Engine (Lab 4).

Enforces:
1. Inline citation extraction of `[chunk_id]` references from generated answers.
2. Subset check: every cited ID must belong to `retrieved_ids`.
3. Non-empty citations for normal (non-refusal) answers.
4. Clean recognition of explicit refusal marker (`НЕДОСТАТНЬО_КОНТЕКСТУ`).
5. Actionable Ukrainian retry feedback & safe uncertainty fallback.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, List

# Matches square-bracket blocks like [ss_potato_chernozem_c000] or [ukwiki_2168937_c000, ukwiki_511212_c000]
_BRACKET_BLOCK_RE = re.compile(r"\[([^\[\]\n]{1,160})\]")
_SINGLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")


def extract_citations(answer: str) -> List[str]:
    """Extract unique cited IDs in order of appearance from `[...]` tokens in `answer`.

    Ignores bracketed Ukrainian prose (containing Cyrillic characters) while catching
    both valid chunk IDs (`[ss_wheat_chernozem_c000]`, `[ukwiki_2168937_c000]`) and
    hallucinated/malformed ASCII IDs (`[fake_999]`, `[1]`, `[doc_2]`).
    """
    if not answer:
        return []
    found: List[str] = []
    seen = set()
    for match in _BRACKET_BLOCK_RE.finditer(answer):
        inner = match.group(1).strip()
        # Strip optional leading "ID:" or "Джерело:" inside brackets if model writes [ID: ...]
        inner = re.sub(r"^(?:id|ID)\s*:\s*", "", inner)
        parts = [p.strip() for p in re.split(r"[,;]+", inner) if p.strip()]
        if not parts:
            continue
        if all(_SINGLE_ID_RE.match(p) for p in parts):
            for p in parts:
                if p not in seen:
                    seen.add(p)
                    found.append(p)
    return found


@dataclass
class ContractResult:
    valid: bool
    status: str  # "ok" | "refusal" | "invalid" | "uncertain"
    citations: List[str] = field(default_factory=list)
    invalid_citations: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    retry_feedback: str = ""

    def to_dict(self) -> dict:
        return {
            "contract_valid": self.valid,
            "status": self.status,
            "citations": self.citations,
            "invalid_citations": self.invalid_citations,
            "errors": self.errors,
        }


def validate_contract(
    answer: str,
    retrieved_ids: Iterable[str],
    refusal_marker: str = "НЕДОСТАТНЬО_КОНТЕКСТУ",
) -> ContractResult:
    """Validate an LLM answer against the RAG citation & refusal contract."""
    allowed = list(dict.fromkeys(retrieved_ids))
    allowed_set = set(allowed)
    text = (answer or "").strip()

    if not text:
        return ContractResult(
            valid=False,
            status="invalid",
            errors=["Порожня відповідь моделі."],
            retry_feedback=(
                "Ваша відповідь виявилася порожньою. Дайте стислу відповідь українською мовою "
                f"з посиланнями на джерела з переліку: {', '.join(f'[{i}]' for i in allowed)} "
                f"або почніть із {refusal_marker}: якщо даних недостатньо."
            ),
        )

    citations = extract_citations(text)
    invalid_citations = [cid for cid in citations if cid not in allowed_set]
    is_refusal = refusal_marker.upper() in text.upper()

    if is_refusal:
        if invalid_citations:
            return ContractResult(
                valid=False,
                status="invalid",
                citations=citations,
                invalid_citations=invalid_citations,
                errors=[f"Навіть у відмові процитовано неіснуючі ID: {invalid_citations}"],
                retry_feedback=(
                    f"Ви вказали неіснуючі ідентифікатори джерел: {', '.join(invalid_citations)}. "
                    f"Повторіть відмову у форматі '{refusal_marker}: <коротке пояснення>' без вигаданих ID."
                ),
            )
        return ContractResult(
            valid=True,
            status="refusal",
            citations=citations,
            invalid_citations=[],
            errors=[],
        )

    errors: List[str] = []
    if invalid_citations:
        errors.append(f"Процитовано ідентифікатори поза контекстом пошуку: {invalid_citations}")
    if not citations:
        errors.append("Відсутні обов'язкові посилання на джерела у форматі [chunk_id].")

    if errors:
        allowed_fmt = ", ".join(f"[{i}]" for i in allowed)
        fb_parts: List[str] = []
        if invalid_citations:
            fb_parts.append(
                f"Ви процитували неіснуючі або неточні ідентифікатори: {', '.join(f'[{c}]' for c in invalid_citations)}."
            )
        if not citations:
            fb_parts.append("У вашій відповіді немає жодного посилання у форматі [chunk_id].")
        fb_parts.append(
            f"Перепишіть відповідь українською мовою, використовуючи ВИКЛЮЧНО точні ідентифікатори з контексту: {allowed_fmt}. "
            f"Якщо інформації у джерелах недостатньо, почніть відповідь з {refusal_marker}:."
        )
        return ContractResult(
            valid=False,
            status="invalid",
            citations=citations,
            invalid_citations=invalid_citations,
            errors=errors,
            retry_feedback=" ".join(fb_parts),
        )

    return ContractResult(
        valid=True,
        status="ok",
        citations=citations,
        invalid_citations=[],
        errors=[],
    )


def build_uncertain_fallback(retrieved_ids: Iterable[str], errors: List[str]) -> str:
    """Return a safe fallback message when the model fails contract validation even after retry."""
    ids_str = ", ".join(f"[{cid}]" for cid in retrieved_ids)
    reason = "; ".join(errors) if errors else "порушення формату цитування"
    return (
        "НЕВПЕВНЕНА_ВІДПОВІДЬ: система не змогла сформувати відповідь із коректними посиланнями на джерела "
        f"({reason}). Перевірте знайдені фрагменти корпусу вручну: {ids_str}."
    )
