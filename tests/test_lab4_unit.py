"""Unit tests for Lab 4 components: RRF math, Ukrainian BM25 tokenizer, and citation contract."""
from __future__ import annotations

from src.generation.contract import (
    build_uncertain_fallback,
    extract_citations,
    validate_contract,
)
from src.retrieval import normalize_crop, normalize_soil
from src.retrieval.hybrid import reciprocal_rank_fusion
from src.retrieval.sparse import tokenize_uk


def test_tokenize_uk_numbers_and_stemming():
    tokens = tokenize_uk("Картопля на чорноземі при pH 5,2 та температурі 17°C і вологості 72%")
    assert "5.2" in tokens
    assert "ph" in tokens
    assert "17" in tokens
    assert "72" in tokens
    assert "чорнозем" in tokens


def test_metadata_normalization():
    assert normalize_crop("Картопля") == "картопля"
    assert normalize_crop("Помідори") == "томат"
    assert normalize_soil("чорнозем") == "Чорнозем"
    assert normalize_soil("торф'яний") == "Торфовий"


def test_rrf_formula_exact():
    dense = [
        {"rank": 1, "chunk_id": "a", "source_doc_id": "d1", "title": "A", "source": "S", "snippet": "", "text": "A", "metadata": {}, "similarity": 0.9},
        {"rank": 2, "chunk_id": "b", "source_doc_id": "d2", "title": "B", "source": "S", "snippet": "", "text": "B", "metadata": {}, "similarity": 0.8},
    ]
    bm25 = [
        {"rank": 1, "chunk_id": "b", "source_doc_id": "d2", "title": "B", "source": "S", "snippet": "", "text": "B", "metadata": {}, "bm25_score": 20.0},
        {"rank": 2, "chunk_id": "c", "source_doc_id": "d3", "title": "C", "source": "S", "snippet": "", "text": "C", "metadata": {}, "bm25_score": 10.0},
    ]
    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=3)
    assert fused[0]["chunk_id"] == "b"
    expected_b = round(1 / 62 + 1 / 61, 6)
    assert fused[0]["rrf_score"] == expected_b
    assert fused[0]["dense_rank"] == 2
    assert fused[0]["bm25_rank"] == 1


def test_contract_valid_and_invalid_cases():
    retrieved = ["ss_potato_chernozem_c000", "ukwiki_2168937_c000"]

    ok = validate_contract("Оптимальний pH 5.0–6.5 [ss_potato_chernozem_c000].", retrieved)
    assert ok.valid is True
    assert ok.status == "ok"
    assert ok.citations == ["ss_potato_chernozem_c000"]

    no_cite = validate_contract("Оптимальний pH 5.0–6.5 без посилання.", retrieved)
    assert no_cite.valid is False
    assert "немає жодного посилання" in no_cite.retry_feedback

    fake_cite = validate_contract("Норма pH 6.0 [fake_999].", retrieved)
    assert fake_cite.valid is False
    assert fake_cite.invalid_citations == ["fake_999"]

    numeric_cite = validate_contract("Норма pH 6.0 [1].", retrieved)
    assert numeric_cite.valid is False
    assert numeric_cite.invalid_citations == ["1"]

    refusal = validate_contract("НЕДОСТАТНЬО_КОНТЕКСТУ: даних про авокадо немає в корпусі.", retrieved)
    assert refusal.valid is True
    assert refusal.status == "refusal"

    fb = build_uncertain_fallback(retrieved, fake_cite.errors)
    assert "НЕВПЕВНЕНА_ВІДПОВІДЬ" in fb
    assert "[ss_potato_chernozem_c000]" in fb


def test_extract_citations_ignores_cyrillic_brackets():
    ans = "Для [Агрономічне досьє: Картопля] норма pH 5.0–6.5 [ss_potato_chernozem_c000, ukwiki_2168937_c000]."
    assert extract_citations(ans) == ["ss_potato_chernozem_c000", "ukwiki_2168937_c000"]
