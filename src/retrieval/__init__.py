"""Retrieval package: Dense (ChromaDB), Sparse (BM25Okapi), and Hybrid (RRF).

Provides unified metadata normalization helpers for optional precision-agriculture
filtering by crop (`crop`) and soil type (`soil`).
"""
from __future__ import annotations

from typing import Optional

# Canonical soil names stored in chunks.jsonl / ChromaDB metadata
SOIL_SYNONYMS = {
    "чорнозем": "Чорнозем",
    "чорноземний": "Чорнозем",
    "піщаний": "Піщаний",
    "пісок": "Піщаний",
    "глинистий": "Глинистий",
    "глина": "Глинистий",
    "суглинок": "Суглинок",
    "суглинковий": "Суглинок",
    "супіщаний": "Супіщаний",
    "супісок": "Супіщаний",
    "торфовий": "Торфовий",
    "торф'яний": "Торфовий",
    "торф’яний": "Торфовий",
    "торф": "Торфовий",
}

# Canonical crop names (lowercase Ukrainian) stored in chunks.jsonl / ChromaDB
CROP_SYNONYMS = {
    "буряк": "буряк",
    "столовий буряк": "буряк",
    "цукровий буряк": "цукровий буряк",
    "виноград": "виноград",
    "картопля": "картопля",
    "кукурудза": "кукурудза",
    "лохина": "лохина",
    "льон": "льон",
    "морква": "морква",
    "полуниця": "полуниця",
    "суниця": "полуниця",
    "пшениця": "пшениця",
    "озима пшениця": "пшениця",
    "яра пшениця": "пшениця",
    "ріпак": "ріпак",
    "соняшник": "соняшник",
    "соя": "соя",
    "томат": "томат",
    "томати": "томат",
    "помідор": "томат",
    "помідори": "томат",
    "тютюн": "тютюн",
    "цибуля": "цибуля",
    "яблуня": "яблуня",
    "ячмінь": "ячмінь",
}


def normalize_crop(crop: Optional[str]) -> Optional[str]:
    """Normalize user-supplied crop name to canonical lowercase metadata value."""
    if not crop:
        return None
    key = crop.strip().lower()
    return CROP_SYNONYMS.get(key, key)


def normalize_soil(soil: Optional[str]) -> Optional[str]:
    """Normalize user-supplied soil type to canonical metadata value."""
    if not soil:
        return None
    key = soil.strip().lower()
    if key in SOIL_SYNONYMS:
        return SOIL_SYNONYMS[key]
    return soil.strip().capitalize()
