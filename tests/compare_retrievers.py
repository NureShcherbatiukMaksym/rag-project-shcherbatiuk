"""Compare Dense, BM25, and Hybrid (RRF) retrievers on eval-set.jsonl and 5 contrasting queries.

Outputs: reports/lab-4/retrieval_comparison.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from src.config_loader import load_config, resolve_path
from src.retrieval.hybrid import HybridRetriever


def evaluate_mode(
    retriever: HybridRetriever,
    eval_items: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    r1_hits = 0
    r5_hits = 0
    r10_hits = 0
    rr_sum = 0.0
    latencies_ms: List[float] = []
    misses_at_5: List[Dict[str, Any]] = []

    for item in eval_items:
        q = item["query"]
        gold = set(item["relevant_chunk_ids"])
        t0 = time.perf_counter()
        hits = retriever.search(query=q, top_k=10, mode=mode)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        ids = [h["chunk_id"] for h in hits]
        top1 = any(cid in gold for cid in ids[:1])
        top5 = any(cid in gold for cid in ids[:5])
        top10 = any(cid in gold for cid in ids[:10])

        r1_hits += int(top1)
        r5_hits += int(top5)
        r10_hits += int(top10)

        rr = 0.0
        for idx, cid in enumerate(ids[:10], start=1):
            if cid in gold:
                rr = 1.0 / idx
                break
        rr_sum += rr

        if not top5:
            misses_at_5.append(
                {
                    "id": item.get("id", ""),
                    "query": q,
                    "gold": list(gold),
                    "top5_returned": ids[:5],
                }
            )

    n = len(eval_items)
    return {
        "mode": mode,
        "num_queries": n,
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_5": round(r5_hits / n, 4),
        "recall_at_10": round(r10_hits / n, 4),
        "mrr_at_10": round(rr_sum / n, 4),
        "hits_at_1": r1_hits,
        "hits_at_5": r5_hits,
        "hits_at_10": r10_hits,
        "avg_latency_ms": round(sum(latencies_ms) / n, 2),
        "misses_at_5": misses_at_5,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    eval_path = resolve_path("tests/eval-set.jsonl")
    eval_items = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    t_init = time.perf_counter()
    retriever = HybridRetriever(cfg=cfg)
    init_sec = round(time.perf_counter() - t_init, 2)
    print(f"Initialized HybridRetriever (ChromaDB + BM25 over {len(retriever.sparse.chunks)} chunks) in {init_sec}s")

    benchmark: Dict[str, Any] = {}
    for mode in ("dense", "bm25", "hybrid"):
        res = evaluate_mode(retriever, eval_items, mode=mode)
        benchmark[mode] = res
        print(
            f"[{mode.upper():6s}] Recall@1={res['recall_at_1']*100:5.1f}%  "
            f"Recall@5={res['recall_at_5']*100:5.1f}% ({res['hits_at_5']}/{res['num_queries']})  "
            f"Recall@10={res['recall_at_10']*100:5.1f}%  "
            f"MRR@10={res['mrr_at_10']:.4f}  avg={res['avg_latency_ms']:.2f}ms"
        )

    contrasting_queries = [
        {
            "case": "exact_sensor_potato",
            "description": "Запит із показаннями датчиків (картопля на чорноземі, 17°C, 72%, pH 4.2)",
            "query": "Картопля на чорноземі, датчики показують 17°C, вологість 72%, pH 4.2 — чи треба вносити вапно?",
            "crop": None,
            "soil": None,
        },
        {
            "case": "exact_latin_term",
            "description": "Точний латинський термін і числовий поріг (Streptomyces, парша картоплі при pH>6.5)",
            "query": "Streptomyces звичайна парша картоплі при pH 6.5 на піщаному ґрунті",
            "crop": None,
            "soil": None,
        },
        {
            "case": "numeric_ph_wheat_q02",
            "description": "Точний числовий сценарій pH 7.8 для пшениці на чорноземі (промах Dense у ЛР №3)",
            "query": "Що робити, якщо для пшениці на чорноземі кислотність pH критично висока 7.8, а температура і вологість в нормі?",
            "crop": None,
            "soil": None,
        },
        {
            "case": "paraphrased_semantic",
            "description": "Перефразований семантичний запит без прямого слова «вапнування»",
            "query": "Як знизити надмірну кислотність ґрунту на полі та нейтралізувати закислення?",
            "crop": None,
            "soil": None,
        },
        {
            "case": "filtered_precision_ag",
            "description": "Точне землеробство з метаданими (--crop картопля --soil Чорнозем)",
            "query": "Датчики показують температуру 17°C, вологість 72%, кислотність pH 4.2 — які добрива внести?",
            "crop": "картопля",
            "soil": "Чорнозем",
        },
    ]

    case_comparisons: List[Dict[str, Any]] = []
    for cq in contrasting_queries:
        entry: Dict[str, Any] = {
            "case": cq["case"],
            "description": cq["description"],
            "query": cq["query"],
            "crop": cq["crop"],
            "soil": cq["soil"],
            "modes": {},
        }
        print(f"\n=== Case: {cq['case']} ({cq['description']}) ===")
        for mode in ("dense", "bm25", "hybrid"):
            hits = retriever.search(
                query=cq["query"],
                top_k=5,
                mode=mode,
                crop=cq["crop"],
                soil=cq["soil"],
            )
            entry["modes"][mode] = [
                {
                    "rank": h["rank"],
                    "chunk_id": h["chunk_id"],
                    "title": h["title"],
                    "score": h["score"],
                    "dense_rank": h.get("dense_rank"),
                    "bm25_rank": h.get("bm25_rank"),
                }
                for h in hits
            ]
            top_str = ", ".join(f"{h['chunk_id']} ({h['score']})" for h in hits[:3])
            print(f"  {mode.upper():6s}: {top_str}")
        case_comparisons.append(entry)

    out_path = resolve_path("reports/lab-4/retrieval_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "init_seconds": init_sec,
        "corpus_chunks": len(retriever.sparse.chunks),
        "rrf_k": cfg.get("retrieval", {}).get("rrf_k", 60),
        "benchmark_eval_set_22": benchmark,
        "contrasting_cases": case_comparisons,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved retrieval comparison to {out_path}")


if __name__ == "__main__":
    main()
