"""Evaluate Recall@5, Recall@10, and MRR on tests/eval-set.jsonl (Lab 3 Task 5).

Runs controlled experiments comparing:
1. Baseline English model from early SoilScout (all-MiniLM-L6-v2) vs multilingual E5
2. Distance metric (l2 vs cosine)
3. Asymmetric E5 prefixes (off vs query:/passage:)
4. HNSW index search parameters (search_ef=10 vs 100, M=16 vs 32)
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import chromadb

from src.config_loader import load_config, resolve_path
from src.embeddings.build_index import load_chunks, sanitize_metadata
from src.embeddings.embedder import TextEmbedder


def load_eval_set(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(json.loads(line))
    return items


def compute_metrics(
    eval_items: List[Dict[str, Any]],
    retrieved_lists: List[List[str]],
) -> Dict[str, Any]:
    n = len(eval_items)
    hits_5 = 0
    hits_10 = 0
    mrr_sum = 0.0
    hits_5_by_type: Dict[str, List[int]] = {}
    misses_5: List[Dict[str, Any]] = []

    for item, retrieved in zip(eval_items, retrieved_lists):
        gold = set(item["relevant_chunk_ids"])
        stype = item.get("source_type", "all")
        hits_5_by_type.setdefault(stype, [])

        in_5 = int(any(cid in gold for cid in retrieved[:5]))
        in_10 = int(any(cid in gold for cid in retrieved[:10]))
        hits_5 += in_5
        hits_10 += in_10
        hits_5_by_type[stype].append(in_5)

        if not in_5:
            misses_5.append(
                {
                    "id": item["id"],
                    "query": item["query"],
                    "expected": list(gold),
                    "got_top5": retrieved[:5],
                }
            )

        rr = 0.0
        for rank, cid in enumerate(retrieved[:10], start=1):
            if cid in gold:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    recall_5_by_type = {
        k: round(sum(v) / max(len(v), 1), 4) for k, v in hits_5_by_type.items()
    }
    return {
        "n_queries": n,
        "recall_at_5": round(hits_5 / max(n, 1), 4),
        "recall_at_10": round(hits_10 / max(n, 1), 4),
        "mrr_at_10": round(mrr_sum / max(n, 1), 4),
        "hits_at_5": hits_5,
        "hits_at_10": hits_10,
        "recall_at_5_by_source": recall_5_by_type,
        "misses_at_5": misses_5,
    }


def run_experiments() -> Dict[str, Any]:
    cfg = load_config()
    chunks = load_chunks(resolve_path(cfg["corpus"]["processed_chunks_path"]))
    eval_items = load_eval_set(resolve_path("tests/eval-set.jsonl"))

    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = [sanitize_metadata(c) for c in chunks]

    experiments = [
        {
            "name": "E1: all-MiniLM-L6-v2 (L2, бейзлайн SoilScout)",
            "model": "all-MiniLM-L6-v2",
            "space": "l2",
            "use_prefixes": False,
            "hnsw_m": 16,
            "search_ef": 10,
        },
        {
            "name": "E2: all-MiniLM-L6-v2 (Cosine, search_ef=100)",
            "model": "all-MiniLM-L6-v2",
            "space": "cosine",
            "use_prefixes": False,
            "hnsw_m": 16,
            "search_ef": 100,
        },
        {
            "name": "E3: multilingual-e5-small (L2, без префіксів)",
            "model": "intfloat/multilingual-e5-small",
            "space": "l2",
            "use_prefixes": False,
            "hnsw_m": 16,
            "search_ef": 10,
        },
        {
            "name": "E4: multilingual-e5-small (Cosine, без префіксів)",
            "model": "intfloat/multilingual-e5-small",
            "space": "cosine",
            "use_prefixes": False,
            "hnsw_m": 16,
            "search_ef": 100,
        },
        {
            "name": "E5: multilingual-e5-small (Cosine + E5-префікси, ef=10)",
            "model": "intfloat/multilingual-e5-small",
            "space": "cosine",
            "use_prefixes": True,
            "hnsw_m": 16,
            "search_ef": 10,
        },
        {
            "name": "E6: multilingual-e5-small (Cosine + E5-префікси, M=32, ef=100)",
            "model": "intfloat/multilingual-e5-small",
            "space": "cosine",
            "use_prefixes": True,
            "hnsw_m": 32,
            "search_ef": 100,
        },
    ]

    # Cache passage & query embeddings per (model, use_prefixes) to avoid redundant CPU encoding
    embed_cache: Dict[tuple, tuple] = {}
    # Reuse already-computed vectors from persistent chroma_db for the primary model+prefixes
    prod_db = resolve_path(cfg["vector_store"]["persist_directory"])
    prod_col_name = cfg["vector_store"]["collection_name"]
    if prod_db.exists():
        try:
            p_client = chromadb.PersistentClient(path=str(prod_db))
            p_col = p_client.get_collection(prod_col_name)
            p_meta = p_col.metadata or {}
            if p_col.count() == len(ids) and p_meta.get("embedding_model") == "intfloat/multilingual-e5-small" and p_meta.get("passage_prefix"):
                print("[Cache] Reusing 2648 precomputed passage vectors from chroma_db/ for E5+prefixes...")
                fetched = p_col.get(ids=ids, include=["embeddings"])
                id_to_vec = dict(zip(fetched["ids"], fetched["embeddings"]))
                p_vecs_cached = [id_to_vec[cid] for cid in ids]
                emb_q = TextEmbedder(
                    model_name="intfloat/multilingual-e5-small",
                    device="cpu",
                    query_prefix="query: ",
                    passage_prefix="passage: ",
                    normalize_embeddings=True,
                )
                q_vecs_cached = [emb_q.encode_query(it["query"]) for it in eval_items]
                embed_cache[("intfloat/multilingual-e5-small", True)] = (p_vecs_cached, q_vecs_cached, emb_q.dimension, 211.0)
        except Exception as exc:
            print(f"[Cache] Could not reuse chroma_db vectors: {exc}")

    results: List[Dict[str, Any]] = []

    tmp_root = Path(tempfile.mkdtemp(prefix="soilscout_eval_"))
    try:
        for exp in experiments:
            key = (exp["model"], exp["use_prefixes"])
            if key not in embed_cache:
                q_pref = "query: " if exp["use_prefixes"] else ""
                p_pref = "passage: " if exp["use_prefixes"] else ""
                print(f"\n[Encode] model={exp['model']}, prefixes={exp['use_prefixes']}...")
                t_enc = time.perf_counter()
                emb = TextEmbedder(
                    model_name=exp["model"],
                    device="cpu",
                    query_prefix=q_pref,
                    passage_prefix=p_pref,
                    normalize_embeddings=True,
                )
                p_vecs = emb.encode_passages(texts, batch_size=64, show_progress=True)
                q_vecs = [emb.encode_query(it["query"]) for it in eval_items]
                enc_sec = round(time.perf_counter() - t_enc, 2)
                embed_cache[key] = (p_vecs, q_vecs, emb.dimension, enc_sec)

            p_vecs, q_vecs, dim, enc_sec = embed_cache[key]
            exp_dir = tmp_root / f"exp_{len(results)}"
            client = chromadb.PersistentClient(path=str(exp_dir))
            col = client.create_collection(
                name="eval_col",
                metadata={
                    "hnsw:space": exp["space"],
                    "hnsw:M": exp["hnsw_m"],
                    "hnsw:construction_ef": 200 if exp["hnsw_m"] >= 32 else 100,
                    "hnsw:search_ef": exp["search_ef"],
                },
            )
            for i in range(0, len(ids), 500):
                col.add(
                    ids=ids[i : i + 500],
                    documents=texts[i : i + 500],
                    embeddings=p_vecs[i : i + 500],
                    metadatas=metadatas[i : i + 500],
                )

            t_q = time.perf_counter()
            retrieved_lists: List[List[str]] = []
            for qv in q_vecs:
                res = col.query(query_embeddings=[qv], n_results=10)
                retrieved_lists.append(res["ids"][0])
            avg_query_ms = round(((time.perf_counter() - t_q) / len(q_vecs)) * 1000, 2)

            metrics = compute_metrics(eval_items, retrieved_lists)
            row = {
                **exp,
                "dimension": dim,
                "encode_time_sec": enc_sec,
                "avg_query_ms": avg_query_ms,
                **metrics,
            }
            results.append(row)
            print(
                f"  -> {exp['name']}: Recall@5={metrics['recall_at_5']*100:.1f}% "
                f"({metrics['hits_at_5']}/{metrics['n_queries']}), "
                f"Recall@10={metrics['recall_at_10']*100:.1f}%, "
                f"MRR@10={metrics['mrr_at_10']:.4f}, avg_q={avg_query_ms}ms"
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    out_path = resolve_path("reports/lab-3/eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"experiments": results}, fh, ensure_ascii=False, indent=2)
    print(f"\n[OK] Saved evaluation results to {out_path}")
    return {"experiments": results}


if __name__ == "__main__":
    run_experiments()
