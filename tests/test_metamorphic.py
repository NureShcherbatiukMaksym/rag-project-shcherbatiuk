"""Metamorphic tests for SoilScout Agronomic RAG Engine (Lab 5).

Tests 3 metamorphic relations (MRs) over the HybridRetriever:
- MR-1: Recall@5 invariance across 10 original <-> paraphrased query pairs.
- MR-2: Jaccard overlap of top-5 retrieved chunk sets (citation pool) under paraphrasing.
- MR-3: Ranking stability under politeness framing & clause reordering.
"""
from __future__ import annotations

from typing import List, Tuple

import pytest

from src.retrieval.hybrid import HybridRetriever

# 10 (original, paraphrased, gold_chunk_id) pairs spanning both SoilScout and Wikipedia
PARAPHRASE_PAIRS: List[Tuple[str, str, str]] = [
    (
        "Які оптимальні норми температури, вологості та pH ґрунту для пшениці на чорноземі?",
        "Назвіть рекомендований діапазон pH, вологості та температури ґрунту при вирощуванні пшениці на чорноземних ґрунтах",
        "ss_wheat_chernozem_c000",
    ),
    (
        "Який рівень кислотності pH потрібен для вирощування лохини на торфовому ґрунті?",
        "Оптимальна кислотність торфу для культури лохина",
        "ss_blueberry_peat_c000",
    ),
    (
        "Які базові вимоги картоплі до температури, вологості та pH на піщаному ґрунті?",
        "Норми pH, температури і вологості ґрунту для картоплі на піщаних ґрунтах",
        "ss_potato_sandy_c000",
    ),
    (
        "Оптимальні показники температури, вологості та pH для кукурудзи на суглинку",
        "Які параметри ґрунту (pH, вологість, температура) найкращі для кукурудзи на суглинковому ґрунті?",
        "ss_corn_loam_c000",
    ),
    (
        "Які норми вологості, температури і pH ґрунту підходять для соняшнику на чорноземі?",
        "Рекомендовані умови ґрунту для вирощування соняшнику на чорноземі: температура, вологість, pH",
        "ss_sunflower_chernozem_c000",
    ),
    (
        "Що таке вапнування ґрунтів і які вапняні добрива застосовують для хімічної меліорації?",
        "Поясніть суть вапнування кислих ґрунтів та які матеріали вносять для цього",
        "ukwiki_2168937_c000",
    ),
    (
        "Що таке гумус і як відбувається процес гуміфікації органічних решток у ґрунті?",
        "Як утворюється гумус у ґрунті внаслідок гуміфікації рослинних решток?",
        "ukwiki_121262_c000",
    ),
    (
        "Для чого вирощують сидерати (зелені добрива) на вільних ділянках поля?",
        "Яку користь приносять зелені добрива (сидерати) для родючості ґрунту?",
        "ukwiki_511212_c000",
    ),
    (
        "Навіщо застосовують мульчування поверхні ґрунту соломою або перегноєм?",
        "Яке призначення мульчування ґрунту органічними матеріалами?",
        "ukwiki_363236_c000",
    ),
    (
        "Що таке компост і як його виготовляють із рослинних та органічних відходів?",
        "Як отримують органічне добриво компост із рослинних решток?",
        "ukwiki_518464_c000",
    ),
]


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    return HybridRetriever()


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def test_mr1_recall_at_5_invariance_under_paraphrasing(retriever: HybridRetriever):
    """MR-1: Recall@5 must remain invariant (|delta| <= 0.10, both >= 0.90) across 10 paraphrase pairs."""
    hits_orig = 0
    hits_para = 0
    for q_orig, q_para, gold_id in PARAPHRASE_PAIRS:
        ids_orig = [h["chunk_id"] for h in retriever.search(q_orig, top_k=5, mode="hybrid")]
        ids_para = [h["chunk_id"] for h in retriever.search(q_para, top_k=5, mode="hybrid")]
        hits_orig += int(gold_id in ids_orig)
        hits_para += int(gold_id in ids_para)

    r5_orig = hits_orig / len(PARAPHRASE_PAIRS)
    r5_para = hits_para / len(PARAPHRASE_PAIRS)
    assert r5_orig >= 0.90, f"Original Recall@5 too low: {r5_orig:.2f}"
    assert r5_para >= 0.90, f"Paraphrased Recall@5 too low: {r5_para:.2f}"
    assert abs(r5_orig - r5_para) <= 0.10, f"Recall@5 drift too large: {r5_orig:.2f} vs {r5_para:.2f}"


def test_mr2_jaccard_overlap_of_retrieved_citations(retriever: HybridRetriever):
    """MR-2: Mean Jaccard overlap of top-5 retrieved chunk sets >= 0.45 and doc-level top-1 >= 0.70."""
    jaccards: List[float] = []
    doc_top1_matches = 0
    for q_orig, q_para, _ in PARAPHRASE_PAIRS:
        h_orig = retriever.search(q_orig, top_k=5, mode="hybrid")
        h_para = retriever.search(q_para, top_k=5, mode="hybrid")
        s_orig = {h["chunk_id"] for h in h_orig}
        s_para = {h["chunk_id"] for h in h_para}
        jaccards.append(_jaccard(s_orig, s_para))
        doc_top1_matches += int(h_orig[0]["source_doc_id"] == h_para[0]["source_doc_id"])

    mean_jaccard = sum(jaccards) / len(jaccards)
    doc_consistency = doc_top1_matches / len(PARAPHRASE_PAIRS)
    assert mean_jaccard >= 0.45, f"Mean Jaccard overlap too low: {mean_jaccard:.3f} ({jaccards})"
    assert doc_consistency >= 0.70, f"Document-level top-1 consistency too low: {doc_consistency:.2f}"


def test_mr3_politeness_framing_and_clause_order_stability(retriever: HybridRetriever):
    """MR-3: Adding polite conversational wrappers or reordering clauses preserves gold chunk in top-5."""
    cases = [
        (
            "Що таке бонітування ґрунтів?",
            "Доброго дня! Підкажіть, будь ласка, що означає бонітування ґрунтів у сільському господарстві? Дякую!",
            "ukwiki_77244_c000",
        ),
        (
            "Які оптимальні норми температури, вологості та pH ґрунту для пшениці на чорноземі?",
            "Для пшениці на чорноземі: підкажіть, будь ласка, оптимальні норми pH, вологості та температури ґрунту.",
            "ss_wheat_chernozem_c000",
        ),
        (
            "Які існують види ерозії ґрунту під дією води та вітру?",
            "Добрий день, які види ерозії ґрунту виникають під дією вітру та води?",
            "ukwiki_35658_c000",
        ),
        (
            "Для чого вирощують сидерати на полях?",
            "Підкажіть, будь ласка, на вільних ділянках поля для чого вирощують сидерати? Заздалегідь дякую!",
            "ukwiki_511212_c000",
        ),
    ]
    for q_base, q_wrapped, gold_id in cases:
        ids_base = [h["chunk_id"] for h in retriever.search(q_base, top_k=5, mode="hybrid")]
        ids_wrap = [h["chunk_id"] for h in retriever.search(q_wrapped, top_k=5, mode="hybrid")]
        assert gold_id in ids_base, f"Base missed {gold_id}: {ids_base}"
        assert gold_id in ids_wrap, f"Wrapped missed {gold_id}: {ids_wrap}"
