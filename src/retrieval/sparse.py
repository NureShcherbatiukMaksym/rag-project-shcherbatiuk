"""Sparse lexical BM25 retriever (`BM25Okapi`) with Ukrainian-aware tokenization."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from rank_bm25 import BM25Okapi

from src.config_loader import load_config, resolve_path
from src.retrieval import normalize_crop, normalize_soil

# Common Ukrainian inflectional & adjective suffixes (longest first) for lightweight lexical normalization
_UK_SUFFIXES = (
    "ового", "овому", "овими", "ової", "овою", "ових", "овим", "овій", "овий",
    "ості", "ість", "ами", "ями", "ого", "ому", "ему", "ими", "іми",
    "ої", "єї", "ою", "ею", "єю", "их", "іх", "им", "ім", "ів", "їв",
    "ам", "ям", "ах", "ях", "ий", "ій", "ов", "ев", "єв",
    "і", "ї", "и", "а", "я", "у", "ю", "о", "е", "є", "ь",
)

_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-zа-яіїєґ0-9]+", re.IGNORECASE)
_CYRILLIC_RE = re.compile(r"^[а-яіїєґ]+$")

_UK_STOPWORDS = {
    "та", "і", "й", "в", "у", "на", "до", "з", "із", "зі", "за", "по", "від", "про",
    "для", "при", "над", "під", "між", "через", "без", "як", "що", "чи", "це", "той",
    "такий", "який", "яка", "яке", "які", "яких", "яким", "коли", "де", "тут", "там",
    "або", "але", "бо", "щоби", "щоб", "не", "ні", "так", "вже", "ще", "лише", "тільки",
    "його", "її", "їх", "їхній", "свій", "він", "вона", "воно", "вони", "ми", "ви",
    "є", "був", "була", "було", "були", "буде", "будуть", "може", "можуть", "треба",
    # Conversational politeness fillers that add noise to lexical search
    "доброго", "добрий", "дня", "день", "вітаю", "привіт", "підкажіть", "скажіть",
    "будь", "ласка", "дякую", "спасибі", "заздалегідь", "означає",
}


def _light_uk_stem(token: str) -> str:
    """Strip common Ukrainian inflectional endings while preserving stems >= 4 chars."""
    if len(token) < 5 or not _CYRILLIC_RE.match(token):
        return token
    for suf in _UK_SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 4:
            return token[: -len(suf)]
    return token


def tokenize_uk(text: str, use_stemming: bool = True, remove_stopwords: bool = True) -> List[str]:
    """Tokenize Ukrainian/agronomic text preserving numeric values like `5.2`, `17`, `pH`.

    - Normalizes Ukrainian decimal commas (`5,2` -> `5.2`) so sensor readings match corpus norms.
    - Normalizes apostrophes inside Ukrainian words (`торф'яний` -> `торфяний`).
    - Retains exact Latin/chemical tokens (`ph`, `caco3`, `npk`, `streptomyces`).
    - Optionally applies lightweight Ukrainian suffix stripping (`чорноземі` -> `чорнозем`).
    """
    if not text:
        return []
    s = text.lower()
    # Normalize decimal commas between digits (e.g. "pH 5,2" -> "pH 5.2")
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    # Remove apostrophes inside words
    s = re.sub(r"(?<=[а-яіїєґ])['’ʼ`](?=[а-яіїєґ])", "", s)
    # Split glued degree/percent units from numbers ("17°c" -> "17 c", "72%" -> "72")
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*c\b", r"\1", s)
    s = s.replace("%", " ")

    raw_tokens = _TOKEN_RE.findall(s)
    tokens: List[str] = []
    for tok in raw_tokens:
        if remove_stopwords and tok in _UK_STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.append(_light_uk_stem(tok) if use_stemming else tok)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi retriever over `data/processed/chunks.jsonl`."""

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        chunks_path: Optional[Path] = None,
        use_stemming: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        self.chunks_path = chunks_path or resolve_path(self.cfg["corpus"]["processed_chunks_path"])
        self.use_stemming = use_stemming

        self.chunks: List[Dict[str, Any]] = []
        self.corpus_tokens: List[List[str]] = []

        with self.chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                meta = chunk.get("metadata", {})
                title = meta.get("title", "")
                # Index title + text so document titles (crop, soil, wiki topic) contribute to BM25
                doc_text = f"{title} {chunk['text']}"
                self.chunks.append(chunk)
                self.corpus_tokens.append(tokenize_uk(doc_text, use_stemming=self.use_stemming))

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def _matches_filter(self, chunk: Dict[str, Any], norm_crop: Optional[str], norm_soil: Optional[str]) -> bool:
        if not norm_crop and not norm_soil:
            return True
        meta = chunk.get("metadata", {})
        if norm_crop and str(meta.get("crop", "")).lower() != norm_crop:
            return False
        if norm_soil and str(meta.get("soil", "")) != norm_soil:
            return False
        return True

    def search(
        self,
        query: str,
        top_k: int = 5,
        crop: Optional[str] = None,
        soil: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return top-K lexically matching chunks ranked by BM25Okapi score."""
        q_tokens = tokenize_uk(query, use_stemming=self.use_stemming)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        norm_crop = normalize_crop(crop)
        norm_soil = normalize_soil(soil)

        scored_indices = [
            (idx, float(scores[idx]))
            for idx in range(len(self.chunks))
            if self._matches_filter(self.chunks[idx], norm_crop, norm_soil)
        ]
        scored_indices.sort(key=lambda x: x[1], reverse=True)

        # Keep positive-score matches; if filtering narrowed the set, allow 0-score matches only if needed
        positive = [item for item in scored_indices if item[1] > 0.0]
        selected = (positive if positive else scored_indices)[:top_k]

        hits: List[Dict[str, Any]] = []
        for rank, (idx, score) in enumerate(selected, start=1):
            c = self.chunks[idx]
            meta = c.get("metadata", {})
            text = c["text"]
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": c["chunk_id"],
                    "source_doc_id": c.get("source_doc_id", ""),
                    "score": round(score, 4),
                    "bm25_score": round(score, 4),
                    "title": meta.get("title", ""),
                    "source": meta.get("source", ""),
                    "snippet": text[:240].replace("\n", " "),
                    "text": text,
                    "metadata": meta,
                }
            )
        return hits


def bm25_search(
    query: str,
    top_k: int = 5,
    crop: Optional[str] = None,
    soil: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Functional wrapper for one-off BM25 lexical queries."""
    retriever = BM25Retriever(cfg=cfg)
    return retriever.search(query=query, top_k=top_k, crop=crop, soil=soil)
