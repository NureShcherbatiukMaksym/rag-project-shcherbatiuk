"""Cleaning pipeline for raw agronomic documents (Lab 2 Task 2).

Performs:
1. UTF-8 & Unicode NFKC normalization, stripping zero-width/control chars.
2. HTML tag removal via BeautifulSoup4 + removal of Wikipedia boilerplate/edit markers.
3. Filtering out documents shorter than min_doc_chars (100 chars).
4. Exact text deduplication (SHA-256).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

from bs4 import BeautifulSoup

from src.config_loader import load_config, resolve_path

# Regex helpers for residual wiki/text noise
RE_ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad\u0301]")
RE_WIKI_EDIT = re.compile(r"\[(?:ред\.|ред\.\s*\|\s*ред\.\s*код|джерело\??|прим\.\s*\d+)\]", re.IGNORECASE)
RE_CITATIONS = re.compile(r"\[\d+\]")
RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.;:!?\)])")
RE_SPACE_AFTER_OPEN = re.compile(r"(\()\s+")
RE_MULTI_NEWLINES = re.compile(r"\n{3,}")
RE_MULTI_SPACES = re.compile(r"[ \t]{2,}")

INLINE_TAGS = ("a", "b", "i", "strong", "em", "span", "small", "sub", "u", "abbr", "cite", "code")

# Trailing Wikipedia sections that carry no domain knowledge
TRAILING_SECTION_PATTERNS = [
    r"\n(?:Див\.\s*також|Дивіться також|Примітки|Джерела|Посилання|Література)\s*\n.*$",
]
RE_TRAILING_SECTIONS = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in TRAILING_SECTION_PATTERNS]


def normalize_utf8(text: str, form: str = "NFKC") -> str:
    """Normalize text to UTF-8 and Unicode NFKC, removing invisible control chars."""
    # Round-trip UTF-8 safely
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = unicodedata.normalize(form, text)
    text = RE_ZERO_WIDTH.sub("", text)
    return text


def strip_html(raw_html: str) -> str:
    """Strip HTML tags using BeautifulSoup4 while preserving logical paragraph breaks."""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript", "sup", "table"]):
        tag.decompose()
    for tag in soup.find_all(INLINE_TAGS):
        tag.unwrap()
    soup.smooth()
    text = soup.get_text(separator="\n")
    text = RE_ZERO_WIDTH.sub("", text)
    text = RE_WIKI_EDIT.sub("", text)
    text = RE_CITATIONS.sub("", text)
    for rx in RE_TRAILING_SECTIONS:
        text = rx.sub("", text)

    lines = []
    for ln in text.splitlines():
        ln = RE_MULTI_SPACES.sub(" ", ln).strip()
        ln = RE_SPACE_BEFORE_PUNCT.sub(r"\1", ln)
        ln = RE_SPACE_AFTER_OPEN.sub(r"\1", ln)
        if ln:
            lines.append(ln)
    cleaned = "\n".join(lines)
    cleaned = RE_MULTI_NEWLINES.sub("\n\n", cleaned)
    return cleaned.strip()


def clean_document(doc: Dict[str, Any], norm_form: str = "NFKC", do_strip_html: bool = True) -> str:
    """Apply full cleaning pipeline to a single raw document."""
    raw = doc.get("raw_html", "") or ""
    text = normalize_utf8(raw, form=norm_form)
    if do_strip_html:
        text = strip_html(text)
    text = normalize_utf8(text, form=norm_form)
    return text.strip()


def run_clean(cfg: Dict[str, Any] | None = None) -> Tuple[Path, Dict[str, Any]]:
    """Clean raw documents and write data/processed/cleaned_documents.jsonl."""
    cfg = cfg or load_config()
    raw_path = resolve_path(cfg["corpus"]["raw_documents_path"])
    cleaned_path = resolve_path(cfg["corpus"]["cleaned_documents_path"])
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)

    norm_form = cfg["cleaning"].get("unicode_normalization", "NFKC")
    do_strip_html = bool(cfg["cleaning"].get("strip_html", True))
    min_chars = int(cfg["cleaning"].get("min_doc_chars", 100))

    raw_count = 0
    raw_chars_total = 0
    filtered_short = 0
    filtered_duplicate = 0
    cleaned_chars_total = 0
    cleaned_words_total = 0
    by_source_raw: Dict[str, int] = {}
    by_source_clean: Dict[str, int] = {}

    seen_hashes: set[str] = set()
    cleaned_docs: List[Dict[str, Any]] = []

    with raw_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            doc = json.loads(line)
            raw_count += 1
            src = doc.get("source", "unknown")
            by_source_raw[src] = by_source_raw.get(src, 0) + 1
            raw_chars_total += len(doc.get("raw_html", "") or "")

            clean_text = clean_document(doc, norm_form=norm_form, do_strip_html=do_strip_html)
            if len(clean_text) < min_chars:
                filtered_short += 1
                continue

            text_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                filtered_duplicate += 1
                continue
            seen_hashes.add(text_hash)

            word_count = len(clean_text.split())
            cleaned_chars_total += len(clean_text)
            cleaned_words_total += word_count
            by_source_clean[src] = by_source_clean.get(src, 0) + 1

            cleaned_docs.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": normalize_utf8(doc.get("title", ""), form=norm_form),
                    "source": src,
                    "url": doc.get("url", ""),
                    "license": doc.get("license", ""),
                    "category": doc.get("category", ""),
                    "crop": doc.get("crop"),
                    "soil": doc.get("soil"),
                    "text": clean_text,
                    "char_count": len(clean_text),
                    "word_count": word_count,
                }
            )

    with cleaned_path.open("w", encoding="utf-8") as out_fh:
        for rec in cleaned_docs:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "raw_doc_count": raw_count,
        "cleaned_doc_count": len(cleaned_docs),
        "filtered_short_count": filtered_short,
        "filtered_duplicate_count": filtered_duplicate,
        "raw_total_chars": raw_chars_total,
        "cleaned_total_chars": cleaned_chars_total,
        "cleaned_total_words": cleaned_words_total,
        "html_reduction_pct": round((1 - cleaned_chars_total / max(raw_chars_total, 1)) * 100, 2),
        "by_source_raw": by_source_raw,
        "by_source_cleaned": by_source_clean,
    }

    print(
        f"[OK] Cleaned {raw_count} -> {len(cleaned_docs)} docs "
        f"(short<{min_chars}: {filtered_short}, dup: {filtered_duplicate}, "
        f"markup reduction: {stats['html_reduction_pct']}%)"
    )
    return cleaned_path, stats


if __name__ == "__main__":
    run_clean()
