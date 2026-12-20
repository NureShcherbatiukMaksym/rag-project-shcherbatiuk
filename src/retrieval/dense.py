"""Dense vector retriever over the persistent ChromaDB index built in Lab 3."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import chromadb

from src.config_loader import load_config, resolve_path
from src.embeddings.embedder import TextEmbedder
from src.retrieval import normalize_crop, normalize_soil


def _build_where_filter(crop: Optional[str], soil: Optional[str]) -> Optional[Dict[str, Any]]:
    clauses: List[Dict[str, Any]] = []
    norm_crop = normalize_crop(crop)
    norm_soil = normalize_soil(soil)
    if norm_crop:
        clauses.append({"crop": norm_crop})
    if norm_soil:
        clauses.append({"soil": norm_soil})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class DenseRetriever:
    """Reusable ChromaDB dense retriever with cached embedder and collection handle."""

    def __init__(
        self,
        cfg: Optional[Dict[str, Any]] = None,
        embedder: Optional[TextEmbedder] = None,
    ) -> None:
        self.cfg = cfg or load_config()
        db_path = resolve_path(self.cfg["vector_store"]["persist_directory"])
        col_name = self.cfg["vector_store"]["collection_name"]
        emb_cfg = self.cfg["embeddings"]

        self.client = chromadb.PersistentClient(path=str(db_path))
        self.collection = self.client.get_collection(name=col_name)
        self.col_meta = self.collection.metadata or {}
        self.space = self.col_meta.get("hnsw:space", "cosine")

        if embedder is not None:
            self.embedder = embedder
        else:
            self.embedder = TextEmbedder(
                model_name=self.col_meta.get("embedding_model", emb_cfg["model_name"]),
                device=emb_cfg.get("device", "cpu"),
                query_prefix=self.col_meta.get("query_prefix", emb_cfg.get("query_prefix", "")),
                passage_prefix=self.col_meta.get("passage_prefix", emb_cfg.get("passage_prefix", "")),
                normalize_embeddings=True,
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
        crop: Optional[str] = None,
        soil: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return top-K semantically similar chunks from ChromaDB."""
        q_vec = self.embedder.encode_query(query)
        where = _build_where_filter(crop, soil)

        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [q_vec],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where

        res = self.collection.query(**query_kwargs)

        ids = res["ids"][0] if res.get("ids") else []
        docs = res["documents"][0] if res.get("documents") else []
        metas = res["metadatas"][0] if res.get("metadatas") else []
        dists = res["distances"][0] if res.get("distances") else []

        hits: List[Dict[str, Any]] = []
        for rank, (cid, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            if self.space == "cosine":
                similarity = round(1.0 - float(dist), 4)
            else:
                similarity = round(1.0 / (1.0 + float(dist)), 4)
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "source_doc_id": meta.get("source_doc_id", ""),
                    "score": similarity,
                    "similarity": similarity,
                    "distance": round(float(dist), 4),
                    "title": meta.get("title", ""),
                    "source": meta.get("source", ""),
                    "snippet": text[:240].replace("\n", " "),
                    "text": text,
                    "metadata": meta,
                }
            )
        return hits


def dense_search(
    query: str,
    top_k: int = 5,
    crop: Optional[str] = None,
    soil: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    embedder: Optional[TextEmbedder] = None,
) -> List[Dict[str, Any]]:
    """Functional wrapper for one-off dense vector queries."""
    retriever = DenseRetriever(cfg=cfg, embedder=embedder)
    return retriever.search(query=query, top_k=top_k, crop=crop, soil=soil)
