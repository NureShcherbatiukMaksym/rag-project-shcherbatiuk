"""Fixed-size word-window chunking with overlap & corpus analytics (Lab 2 Tasks 3-5).

Reads data/processed/cleaned_documents.jsonl, splits documents into overlapping
chunks (300 words, 15% overlap), writes data/processed/chunks.jsonl, computes
corpus statistics including top-20 frequent words, and saves a reproducible
sample of 10 cleaned documents for manual inspection.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Tuple

from src.config_loader import load_config, resolve_path

WORD_TOKEN_RE = re.compile(r"[а-яіїєґa-z0-9]+(?:['’-][а-яіїєґa-z0-9]+)?", re.IGNORECASE)

# Standard Ukrainian functional stopwords for meaningful content Top-20 analysis
UK_STOPWORDS = {
    "і", "й", "та", "в", "у", "на", "з", "із", "зі", "до", "від", "за", "по",
    "для", "про", "при", "під", "над", "між", "через", "без", "після", "перед",
    "що", "який", "яка", "яке", "які", "яких", "якого", "якій", "яким", "якими",
    "це", "цей", "ця", "ці", "цих", "цього", "цій", "тим", "того", "той", "та", "те", "ті",
    "не", "ні", "або", "чи", "але", "проте", "однак", "як", "так", "також", "ще", "вже",
    "є", "був", "була", "було", "були", "буде", "будуть", "бути", "може", "можуть",
    "його", "її", "їх", "він", "вона", "воно", "вони", "ми", "ви", "вони", "своїх", "свій",
    "де", "коли", "якщо", "щоб", "тому", "оскільки", "через", "більш", "менш", "дуже",
    "усі", "всі", "всіх", "кожен", "кожного", "інших", "інші", "іншого", "один", "одна", "одне",
    "а", "до", "зі", "із", "би", "б", "же", "ж", "лише", "тільки", "навіть", "саме",
    "час", "таких", "такий", "така", "таке", "такі", "або", "ніж", "тут", "там",
    "млн", "тис", "рр", "см", "мм", "га", "кг", "т", "м", "с", "р",
}


def chunk_words(
    text: str,
    chunk_size_words: int = 300,
    overlap_ratio: float = 0.15,
) -> List[str]:
    """Split text into fixed-size word windows with configurable overlap."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size_words:
        return [" ".join(words)]

    overlap_words = max(1, int(round(chunk_size_words * overlap_ratio)))
    step = max(1, chunk_size_words - overlap_words)

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append(chunk_text)
        if end >= len(words):
            break
        start += step
    return chunks


def run_chunk(
    cfg: Dict[str, Any] | None = None,
    clean_stats: Dict[str, Any] | None = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Chunk cleaned documents into JSONL and compute full Data Card metrics."""
    cfg = cfg or load_config()
    cleaned_path = resolve_path(cfg["corpus"]["cleaned_documents_path"])
    chunks_path = resolve_path(cfg["corpus"]["processed_chunks_path"])
    stats_path = resolve_path(cfg["corpus"]["stats_path"])
    sample_path = resolve_path(cfg["corpus"]["sample_10_path"])
    chunks_path.parent.mkdir(parents=True, exist_ok=True)

    chunk_size = int(cfg["chunking"]["chunk_size_words"])
    overlap_ratio = float(cfg["chunking"]["overlap_ratio"])
    overlap_words = int(round(chunk_size * overlap_ratio))
    seed = int(cfg["corpus"].get("random_seed", 42))

    cleaned_docs: List[Dict[str, Any]] = []
    with cleaned_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cleaned_docs.append(json.loads(line))

    all_chunks: List[Dict[str, Any]] = []
    word_counts: List[int] = []
    char_counts: List[int] = []
    raw_word_freq: Counter[str] = Counter()
    content_word_freq: Counter[str] = Counter()
    chunks_by_source: Dict[str, int] = {}

    for doc in cleaned_docs:
        source_doc_id = doc["doc_id"]
        title = doc.get("title", "")
        text = doc.get("text", "")

        # Prepend title for context preservation if text doesn't already open with it
        already_titled = (
            text.lower().startswith(title.lower()[:20])
            or text.lower().startswith("агрономічне досьє")
        )
        full_text = text if already_titled else f"{title}\n{text}"
        parts = chunk_words(full_text, chunk_size_words=chunk_size, overlap_ratio=overlap_ratio)

        # Count word frequencies across cleaned documents (not double-counting overlaps)
        tokens = [t.lower() for t in WORD_TOKEN_RE.findall(full_text)]
        raw_word_freq.update(tokens)
        content_word_freq.update(
            t for t in tokens if len(t) >= 3 and not t.isdigit() and t not in UK_STOPWORDS
        )

        total_in_doc = len(parts)
        src = doc.get("source", "unknown")
        chunks_by_source[src] = chunks_by_source.get(src, 0) + total_in_doc

        for idx, chunk_text in enumerate(parts):
            # Keep continuation chunks self-contained with document title context
            if idx > 0 and title:
                chunk_text = f"[{title}] {chunk_text}"
            chunk_id = f"{source_doc_id}_c{idx:03d}"
            wc = len(chunk_text.split())
            cc = len(chunk_text)
            word_counts.append(wc)
            char_counts.append(cc)
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source_doc_id": source_doc_id,
                    "chunk_index": idx,
                    "total_chunks_in_doc": total_in_doc,
                    "text": chunk_text,
                    "word_count": wc,
                    "char_count": cc,
                    "metadata": {
                        "title": title,
                        "source": src,
                        "url": doc.get("url", ""),
                        "license": doc.get("license", ""),
                        "category": doc.get("category", ""),
                        "crop": doc.get("crop"),
                        "soil": doc.get("soil"),
                    },
                }
            )

    with chunks_path.open("w", encoding="utf-8") as out_fh:
        for ch in all_chunks:
            out_fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

    jsonl_size_mb = round(chunks_path.stat().st_size / (1024 * 1024), 2)

    # Select 10 reproducible random documents (8 Wikipedia + 2 SoilScout) for manual inspection
    rng = random.Random(seed)
    wiki_pool = [d for d in cleaned_docs if d["source"] == "uk.wikipedia.org"]
    ss_pool = [d for d in cleaned_docs if d["source"] != "uk.wikipedia.org"]
    sample_docs = (
        rng.sample(wiki_pool, k=min(8, len(wiki_pool)))
        + rng.sample(ss_pool, k=min(2, len(ss_pool)))
    )
    sample_export = [
        {
            "doc_id": d["doc_id"],
            "title": d["title"],
            "source": d["source"],
            "license": d["license"],
            "char_count": d["char_count"],
            "word_count": d["word_count"],
            "preview_500_chars": d["text"][:500],
        }
        for d in sample_docs
    ]
    with sample_path.open("w", encoding="utf-8") as sfh:
        json.dump(sample_export, sfh, ensure_ascii=False, indent=2)

    full_stats: Dict[str, Any] = {
        "cleaning": clean_stats or {},
        "chunking": {
            "strategy": cfg["chunking"]["strategy"],
            "chunk_size_words": chunk_size,
            "overlap_ratio": overlap_ratio,
            "overlap_words": overlap_words,
            "total_chunks": len(all_chunks),
            "chunks_by_source": chunks_by_source,
            "avg_chunk_words": round(sum(word_counts) / max(len(word_counts), 1), 1),
            "median_chunk_words": median(word_counts) if word_counts else 0,
            "min_chunk_words": min(word_counts) if word_counts else 0,
            "max_chunk_words": max(word_counts) if word_counts else 0,
            "avg_chunk_chars": round(sum(char_counts) / max(len(char_counts), 1), 1),
            "jsonl_size_mb": jsonl_size_mb,
        },
        "top_20_content_words": content_word_freq.most_common(20),
        "top_20_raw_words": raw_word_freq.most_common(20),
    }

    with stats_path.open("w", encoding="utf-8") as st_fh:
        json.dump(full_stats, st_fh, ensure_ascii=False, indent=2)

    print(
        f"[OK] Saved {len(all_chunks)} chunks to {chunks_path} ({jsonl_size_mb} MB). "
        f"Avg chunk: {full_stats['chunking']['avg_chunk_words']} words / "
        f"{full_stats['chunking']['avg_chunk_chars']} chars."
    )
    return chunks_path, full_stats


if __name__ == "__main__":
    run_chunk()
