"""Unified CLI for SoilScout Agronomic RAG Engine.

Lab 3:
    python -m src.cli search "Який оптимальний pH для пшениці на чорноземі?" --top-k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import chromadb

from src.config_loader import load_config, resolve_path
from src.embeddings.embedder import TextEmbedder


def dense_search_chroma(
    query: str,
    top_k: int = 5,
    cfg: Dict[str, Any] | None = None,
    embedder: TextEmbedder | None = None,
) -> List[Dict[str, Any]]:
    """Query the persistent ChromaDB vector index and return top-K chunks with similarity scores."""
    cfg = cfg or load_config()
    db_path = resolve_path(cfg["vector_store"]["persist_directory"])
    col_name = cfg["vector_store"]["collection_name"]
    emb_cfg = cfg["embeddings"]

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_collection(name=col_name)
    col_meta = collection.metadata or {}

    if embedder is None:
        embedder = TextEmbedder(
            model_name=col_meta.get("embedding_model", emb_cfg["model_name"]),
            device=emb_cfg.get("device", "cpu"),
            query_prefix=col_meta.get("query_prefix", emb_cfg.get("query_prefix", "")),
            passage_prefix=col_meta.get("passage_prefix", emb_cfg.get("passage_prefix", "")),
            normalize_embeddings=True,
        )

    q_vec = embedder.encode_query(query)
    res = collection.query(
        query_embeddings=[q_vec],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    space = col_meta.get("hnsw:space", "cosine")
    hits: List[Dict[str, Any]] = []
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    for rank, (cid, text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        # Convert distance to intuitive similarity score in [0, 1]
        if space == "cosine":
            similarity = round(1.0 - float(dist), 4)
        else:
            similarity = round(1.0 / (1.0 + float(dist)), 4)
        hits.append(
            {
                "rank": rank,
                "chunk_id": cid,
                "source_doc_id": meta.get("source_doc_id", ""),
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


def cmd_search(args: argparse.Namespace) -> None:
    cfg = load_config()
    hits = dense_search_chroma(query=args.query, top_k=args.top_k, cfg=cfg)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump({"query": args.query, "top_k": args.top_k, "results": hits}, fh, ensure_ascii=False, indent=2)
        print(f"Saved JSON results to {out_path}")

    print(f"\nQuery: {args.query}")
    print("=" * 88)
    for h in hits:
        print(f"#{h['rank']}  [{h['chunk_id']}]  similarity={h['similarity']:.4f}  |  {h['title']}")
        print(f"    source={h['source']}  doc={h['source_doc_id']}")
        print(f"    {h['snippet']}...")
        print("-" * 88)


def main() -> None:
    # Ensure UTF-8 console output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="SoilScout Agronomic RAG Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Dense vector search over ChromaDB index (Lab 3)")
    p_search.add_argument("query", type=str, help="Natural-language query in Ukrainian")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of top chunks to return (default: 5)")
    p_search.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON output")
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
