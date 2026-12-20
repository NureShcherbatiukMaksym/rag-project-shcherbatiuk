"""Unified CLI for SoilScout Agronomic RAG Engine.

Lab 3 (vector / lexical / hybrid retrieval):
    python -m src.cli search "Який оптимальний pH для пшениці на чорноземі?" --top-k 5
    python -m src.cli search "Картопля на чорноземі pH 4.2" --mode hybrid --top-k 5

Lab 4 (end-to-end RAG with Ollama + citation contract + optional sensor filters):
    python -m src.cli ask "Що таке вапнування ґрунтів?" --mode hybrid --top-k 5
    python -m src.cli ask "Чи все ок з полем, чи треба вносити добрива?" --crop картопля --soil Чорнозем --temp 17 --humidity 72 --ph 4.2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config_loader import load_config
from src.generation.generator import RAGGenerator
from src.retrieval import normalize_crop, normalize_soil
from src.retrieval.dense import DenseRetriever, dense_search
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import BM25Retriever


def dense_search_chroma(
    query: str,
    top_k: int = 5,
    cfg: Dict[str, Any] | None = None,
    embedder: Any = None,
) -> List[Dict[str, Any]]:
    """Backwards-compatible Lab 3 dense search helper."""
    return dense_search(query=query, top_k=top_k, cfg=cfg, embedder=embedder)


def _build_retrieval_query(query: str, sensor_context: Dict[str, Any]) -> str:
    """Enrich retrieval query with explicit sensor/field parameters if not already present."""
    parts = [query.strip()]
    q_low = query.lower()
    if sensor_context.get("crop") and sensor_context["crop"].lower() not in q_low:
        parts.append(f"культура {sensor_context['crop']}")
    if sensor_context.get("soil") and sensor_context["soil"].lower() not in q_low:
        parts.append(f"ґрунт {sensor_context['soil']}")
    if sensor_context.get("temp") is not None and f"{sensor_context['temp']}" not in q_low:
        parts.append(f"температура {sensor_context['temp']}°C")
    if sensor_context.get("humidity") is not None and f"{sensor_context['humidity']}" not in q_low:
        parts.append(f"вологість {sensor_context['humidity']}%")
    if sensor_context.get("ph") is not None and f"{sensor_context['ph']}" not in q_low:
        parts.append(f"кислотність pH {sensor_context['ph']}")
    return " ".join(parts)


def _run_retrieval(
    query: str,
    mode: str,
    top_k: int,
    crop: Optional[str],
    soil: Optional[str],
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    mode_norm = mode.strip().lower()
    if mode_norm == "dense":
        return DenseRetriever(cfg=cfg).search(query=query, top_k=top_k, crop=crop, soil=soil)
    if mode_norm == "bm25":
        return BM25Retriever(cfg=cfg).search(query=query, top_k=top_k, crop=crop, soil=soil)
    if mode_norm == "hybrid":
        return HybridRetriever(cfg=cfg).search(query=query, top_k=top_k, mode="hybrid", crop=crop, soil=soil)
    raise ValueError(f"Unsupported mode: {mode}")


def cmd_search(args: argparse.Namespace) -> None:
    cfg = load_config()
    t0 = time.perf_counter()
    hits = _run_retrieval(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        crop=args.crop,
        soil=args.soil,
        cfg=cfg,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "query": args.query,
                    "mode": args.mode,
                    "top_k": args.top_k,
                    "crop": normalize_crop(args.crop),
                    "soil": normalize_soil(args.soil),
                    "latency_ms": elapsed_ms,
                    "results": hits,
                },
                fh,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Saved JSON results to {out_path}")

    print(f"\nQuery [{args.mode}]: {args.query}")
    if args.crop or args.soil:
        print(f"Filters: crop={normalize_crop(args.crop)} | soil={normalize_soil(args.soil)}")
    print("=" * 88)
    for h in hits:
        extra = ""
        if args.mode == "hybrid":
            extra = f" (dense=#{h.get('dense_rank')}, bm25=#{h.get('bm25_rank')})"
        score_lbl = "similarity" if args.mode == "dense" else ("rrf" if args.mode == "hybrid" else "bm25")
        print(f"#{h['rank']}  [{h['chunk_id']}]  {score_lbl}={h['score']:.4f}{extra}  |  {h['title']}")
        print(f"    source={h['source']}  doc={h['source_doc_id']}")
        print(f"    {h['snippet']}...")
        print("-" * 88)


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = load_config()
    sensor_context: Dict[str, Any] = {}
    if args.crop:
        sensor_context["crop"] = normalize_crop(args.crop)
    if args.soil:
        sensor_context["soil"] = normalize_soil(args.soil)
    if args.temp is not None:
        sensor_context["temp"] = args.temp
    if args.humidity is not None:
        sensor_context["humidity"] = args.humidity
    if args.ph is not None:
        sensor_context["ph"] = args.ph

    retrieval_query = _build_retrieval_query(args.query, sensor_context)
    t_ret = time.perf_counter()
    hits = _run_retrieval(
        query=retrieval_query,
        mode=args.mode,
        top_k=args.top_k,
        crop=args.crop,
        soil=args.soil,
        cfg=cfg,
    )
    retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    generator = RAGGenerator(cfg=cfg, enable_guard=not getattr(args, "no_guard", False))
    result = generator.generate(
        query=args.query,
        retrieved_chunks=hits,
        sensor_context=sensor_context if sensor_context else None,
    )

    payload = {
        "query": args.query,
        "retrieval_query": retrieval_query,
        "mode": args.mode,
        "top_k": args.top_k,
        "sensor_context": sensor_context,
        "retrieval_ms": retrieval_ms,
        **result,
        "retrieved_chunks": [
            {
                "rank": h["rank"],
                "chunk_id": h["chunk_id"],
                "title": h["title"],
                "source": h["source"],
                "score": h["score"],
                "dense_rank": h.get("dense_rank"),
                "bm25_rank": h.get("bm25_rank"),
            }
            for h in hits
        ],
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON answer to {out_path}")

    print("\n" + "=" * 88)
    print(f"ЗАПИТ [{args.mode}, top_k={args.top_k}]: {args.query}")
    if sensor_context:
        print(f"КОНТЕКСТ ПОЛЯ: {sensor_context}")
    print("=" * 88)
    print("\nВІДПОВІДЬ:")
    print(result["answer"])
    print("\n" + "-" * 88)
    print(
        f"КОНТРАКТ: status={result['status']} | contract_valid={result['contract_valid']} | "
        f"attempts={result['attempts']} | citations={result['citations']}"
    )
    print(
        f"ЧАС: retrieval={retrieval_ms} ms | generation={result['generation_seconds']} s | "
        f"model={result['model']}"
    )
    print("\nЗНАЙДЕНІ ДЖЕРЕЛА:")
    for h in hits:
        extra = f" (dense=#{h.get('dense_rank')}, bm25=#{h.get('bm25_rank')})" if args.mode == "hybrid" else ""
        print(f"  #{h['rank']} [{h['chunk_id']}] score={h['score']:.4f}{extra} — {h['title']}")
    print("=" * 88)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="SoilScout Agronomic RAG Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Retrieve top-K chunks (dense, bm25, or hybrid RRF)")
    p_search.add_argument("query", type=str, help="Natural-language query in Ukrainian")
    p_search.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="dense", help="Retrieval mode")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of top chunks to return (default: 5)")
    p_search.add_argument("--crop", type=str, default=None, help="Optional crop metadata filter (e.g. картопля)")
    p_search.add_argument("--soil", type=str, default=None, help="Optional soil metadata filter (e.g. Чорнозем)")
    p_search.add_argument("--json-out", type=str, default=None, help="Optional path to write JSON output")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="End-to-end RAG answer via Ollama with citation contract (Lab 4)")
    p_ask.add_argument("query", type=str, help="Natural-language agronomic question in Ukrainian")
    p_ask.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid", help="Retrieval mode (default: hybrid)")
    p_ask.add_argument("--top-k", type=int, default=3, help="Number of context chunks (default: 3)")
    p_ask.add_argument("--crop", type=str, default=None, help="Optional crop filter & sensor context (e.g. картопля)")
    p_ask.add_argument("--soil", type=str, default=None, help="Optional soil filter & sensor context (e.g. Чорнозем)")
    p_ask.add_argument("--temp", type=float, default=None, help="Optional soil temperature sensor reading (°C)")
    p_ask.add_argument("--humidity", type=float, default=None, help="Optional soil humidity sensor reading (%)")
    p_ask.add_argument("--ph", type=float, default=None, help="Optional soil pH sensor reading")
    p_ask.add_argument("--json-out", type=str, default=None, help="Optional path to write structured JSON output")
    p_ask.add_argument("--no-guard", action="store_true", help="Disable PromptGuard (for Lab 5 red-team comparison only)")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
