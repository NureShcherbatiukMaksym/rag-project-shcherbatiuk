"""Build persistent ChromaDB vector index from data/processed/chunks.jsonl (Lab 3)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import chromadb

from src.config_loader import load_config, resolve_path
from src.embeddings.embedder import TextEmbedder


def load_chunks(chunks_path: Path) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def sanitize_metadata(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten chunk metadata into ChromaDB-compatible primitive values (no None)."""
    meta = chunk.get("metadata", {})
    return {
        "source_doc_id": str(chunk["source_doc_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "total_chunks_in_doc": int(chunk.get("total_chunks_in_doc", 1)),
        "word_count": int(chunk.get("word_count", 0)),
        "char_count": int(chunk.get("char_count", 0)),
        "title": str(meta.get("title") or ""),
        "source": str(meta.get("source") or ""),
        "url": str(meta.get("url") or ""),
        "license": str(meta.get("license") or ""),
        "category": str(meta.get("category") or ""),
        "crop": str(meta.get("crop") or ""),
        "soil": str(meta.get("soil") or ""),
    }


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return round(total / (1024 * 1024), 2)


def build_chroma_index(
    cfg: Dict[str, Any] | None = None,
    model_name: str | None = None,
    distance_metric: str | None = None,
    use_prefixes: bool = True,
    hnsw_m: int = 32,
    hnsw_construction_ef: int = 200,
    hnsw_search_ef: int = 100,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    save_stats_path: Path | None = None,
) -> Dict[str, Any]:
    """Encode all chunks and build a clean persistent ChromaDB HNSW index."""
    cfg = cfg or load_config()
    chunks_path = resolve_path(cfg["corpus"]["processed_chunks_path"])
    db_path = persist_dir or resolve_path(cfg["vector_store"]["persist_directory"])
    col_name = collection_name or cfg["vector_store"]["collection_name"]
    metric = distance_metric or cfg["vector_store"].get("distance_metric", "cosine")

    emb_cfg = cfg["embeddings"]
    m_name = model_name or emb_cfg["model_name"]
    device = emb_cfg.get("device", "cpu")
    q_pref = emb_cfg.get("query_prefix", "") if use_prefixes else ""
    p_pref = emb_cfg.get("passage_prefix", "") if use_prefixes else ""

    chunks = load_chunks(chunks_path)
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [sanitize_metadata(c) for c in chunks]

    t0 = time.perf_counter()
    print(f"[1/3] Loading embedding model '{m_name}' on {device}...")
    embedder = TextEmbedder(
        model_name=m_name,
        device=device,
        query_prefix=q_pref,
        passage_prefix=p_pref,
        normalize_embeddings=True,
    )

    print(f"[2/3] Encoding {len(texts)} chunks (dim={embedder.dimension}, passage_prefix='{p_pref}')...")
    t_enc = time.perf_counter()
    embeddings = embedder.encode_passages(texts, batch_size=64, show_progress=True)
    encode_sec = round(time.perf_counter() - t_enc, 2)

    print(f"[3/3] Writing HNSW index to ChromaDB ({db_path}, space={metric}, M={hnsw_m}, ef={hnsw_search_ef})...")
    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path))

    existing = [c.name for c in client.list_collections()]
    if col_name in existing:
        client.delete_collection(col_name)

    collection = client.create_collection(
        name=col_name,
        metadata={
            "hnsw:space": metric,
            "hnsw:M": hnsw_m,
            "hnsw:construction_ef": hnsw_construction_ef,
            "hnsw:search_ef": hnsw_search_ef,
            "embedding_model": m_name,
            "query_prefix": q_pref,
            "passage_prefix": p_pref,
        },
    )

    batch_size = 500
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            documents=texts[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    total_sec = round(time.perf_counter() - t0, 2)
    disk_mb = dir_size_mb(db_path)

    stats = {
        "model_name": m_name,
        "dimension": embedder.dimension,
        "vector_count": collection.count(),
        "distance_metric": metric,
        "hnsw_M": hnsw_m,
        "hnsw_construction_ef": hnsw_construction_ef,
        "hnsw_search_ef": hnsw_search_ef,
        "use_prefixes": use_prefixes,
        "persist_directory": str(db_path),
        "disk_size_mb": disk_mb,
        "encode_time_sec": encode_sec,
        "total_build_time_sec": total_sec,
    }

    if save_stats_path is not None:
        save_stats_path.parent.mkdir(parents=True, exist_ok=True)
        with save_stats_path.open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(
        f"[OK] Built index '{col_name}': {stats['vector_count']} vectors "
        f"(dim={stats['dimension']}, disk={disk_mb} MB, time={total_sec}s)"
    )
    return stats


if __name__ == "__main__":
    build_chroma_index(
        save_stats_path=resolve_path("reports/lab-3/index_stats.json"),
    )
