"""Hybrid retriever combining Dense (ChromaDB) and Sparse (BM25) via Reciprocal Rank Fusion."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config_loader import load_config
from src.retrieval.dense import DenseRetriever
from src.retrieval.sparse import BM25Retriever


def reciprocal_rank_fusion(
    dense_hits: List[Dict[str, Any]],
    bm25_hits: List[Dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Fuse two ranked lists using Reciprocal Rank Fusion: RRF(d) = sum(1 / (k + rank_i(d)))."""
    fused: Dict[str, Dict[str, Any]] = {}

    for hit in dense_hits:
        cid = hit["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "source_doc_id": hit["source_doc_id"],
                "title": hit["title"],
                "source": hit["source"],
                "snippet": hit["snippet"],
                "text": hit["text"],
                "metadata": hit["metadata"],
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_similarity": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + hit["rank"])
        entry["dense_rank"] = hit["rank"]
        entry["dense_similarity"] = hit.get("similarity", hit.get("score"))

    for hit in bm25_hits:
        cid = hit["chunk_id"]
        entry = fused.setdefault(
            cid,
            {
                "chunk_id": cid,
                "source_doc_id": hit["source_doc_id"],
                "title": hit["title"],
                "source": hit["source"],
                "snippet": hit["snippet"],
                "text": hit["text"],
                "metadata": hit["metadata"],
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_similarity": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + hit["rank"])
        entry["bm25_rank"] = hit["rank"]
        entry["bm25_score"] = hit.get("bm25_score", hit.get("score"))

    # Deterministic tie-breaking: higher RRF score -> higher dense similarity -> lower chunk_id
    ranked = sorted(
        fused.values(),
        key=lambda x: (
            x["rrf_score"],
            x["dense_similarity"] if x["dense_similarity"] is not None else -1.0,
            x["bm25_score"] if x["bm25_score"] is not None else -1.0,
        ),
        reverse=True,
    )[:top_k]

    results: List[Dict[str, Any]] = []
    for rank, item in enumerate(ranked, start=1):
        out = dict(item)
        out["rank"] = rank
        out["rrf_score"] = round(out["rrf_score"], 6)
        out["score"] = out["rrf_score"]
        results.append(out)
    return results


class HybridRetriever:
    """Unified retriever supporting `dense`, `bm25`, and `hybrid` (RRF) modes."""

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        dense: Optional[DenseRetriever] = None,
        sparse: Optional[BM25Retriever] = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.ret_cfg = self.cfg.get("retrieval", {})
        self.dense = dense or DenseRetriever(cfg=self.cfg)
        self.sparse = sparse or BM25Retriever(cfg=self.cfg)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        crop: Optional[str] = None,
        soil: Optional[str] = None,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Execute search in `dense`, `bm25`, or `hybrid` mode with optional crop/soil filtering."""
        mode_norm = mode.strip().lower()
        if mode_norm == "dense":
            return self.dense.search(query=query, top_k=top_k, crop=crop, soil=soil)
        if mode_norm == "bm25":
            return self.sparse.search(query=query, top_k=top_k, crop=crop, soil=soil)
        if mode_norm != "hybrid":
            raise ValueError(f"Unsupported retrieval mode: {mode!r}. Use 'dense', 'bm25', or 'hybrid'.")

        d_k = dense_top_k or max(int(self.ret_cfg.get("dense_top_k", 20)), top_k)
        b_k = bm25_top_k or max(int(self.ret_cfg.get("bm25_top_k", 20)), top_k)
        k_rrf = rrf_k if rrf_k is not None else int(self.ret_cfg.get("rrf_k", 60))

        dense_hits = self.dense.search(query=query, top_k=d_k, crop=crop, soil=soil)
        bm25_hits = self.sparse.search(query=query, top_k=b_k, crop=crop, soil=soil)
        return reciprocal_rank_fusion(dense_hits, bm25_hits, rrf_k=k_rrf, top_k=top_k)
