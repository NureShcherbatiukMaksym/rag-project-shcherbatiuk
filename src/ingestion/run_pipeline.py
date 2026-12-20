"""End-to-end Lab 2 data ingestion pipeline CLI.

Usage:
    python -m src.ingestion.run_pipeline
    python -m src.ingestion.run_pipeline --skip-download
"""
from __future__ import annotations

import argparse

from src.config_loader import load_config
from src.ingestion.chunk import run_chunk
from src.ingestion.clean import run_clean
from src.ingestion.download import run_download


def main() -> None:
    parser = argparse.ArgumentParser(description="SoilScout RAG Lab 2 Ingestion Pipeline")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse existing data/raw/raw_documents.jsonl without re-downloading.",
    )
    args = parser.parse_args()

    cfg = load_config()
    if not args.skip_download:
        run_download(cfg)
    _, clean_stats = run_clean(cfg)
    run_chunk(cfg, clean_stats=clean_stats)


if __name__ == "__main__":
    main()
