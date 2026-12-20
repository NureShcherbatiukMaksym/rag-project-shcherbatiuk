"""Embedding model wrapper using sentence-transformers (Lab 3)."""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class TextEmbedder:
    """Thin wrapper over SentenceTransformer with optional asymmetric E5 prefixes."""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        query_prefix: str = "",
        passage_prefix: str = "",
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.normalize_embeddings = normalize_embeddings
        self.model = SentenceTransformer(model_name, device=device)

    @property
    def dimension(self) -> int:
        fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        return int(fn())

    def encode_passages(self, texts: Sequence[str], batch_size: int = 64, show_progress: bool = True) -> List[List[float]]:
        prefixed = [f"{self.passage_prefix}{t}" for t in texts] if self.passage_prefix else list(texts)
        vecs: np.ndarray = self.model.encode(
            prefixed,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def encode_query(self, query: str) -> List[float]:
        prefixed = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec: np.ndarray = self.model.encode(
            [prefixed],
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )[0]
        return vec.tolist()
