"""Semantic tagging utilities for tutorial frames."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, List, Sequence

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None  # type: ignore


@dataclass
class SemanticTag:
    tag: str
    weight: float = 1.0


class SemanticTagger:
    """Embed semantic tags using a lightweight sentence transformer."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._encoder = None
        self._fallback_dim = 128

    @property
    def encoder(self):  # pragma: no cover - thin wrapper
        if self._encoder is None:
            if SentenceTransformer is None:
                return None
            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    @lru_cache(maxsize=2048)
    def encode(self, tag: str) -> np.ndarray:
        encoder = self.encoder
        if encoder is None:
            rng = np.random.default_rng(abs(hash(tag)) % (2**32))
            return rng.normal(size=self._fallback_dim).astype(np.float32)
        embedding = encoder.encode(tag, convert_to_numpy=True, normalize_embeddings=True)
        return embedding.astype(np.float32)

    def encode_many(self, tags: Sequence[SemanticTag]) -> np.ndarray:
        if not tags:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        weights = np.array([tag.weight for tag in tags], dtype=np.float32)
        embeddings = np.stack([self.encode(tag.tag) for tag in tags])
        weighted = (embeddings * weights[:, None]).sum(axis=0) / max(weights.sum(), 1e-6)
        return weighted.astype(np.float32)

    @property
    def embedding_dim(self) -> int:
        return int(self.encode("placeholder").shape[0])

    def build_semantic_vector(self, labels: Iterable[str]) -> np.ndarray:
        tags = [SemanticTag(tag) for tag in labels]
        return self.encode_many(tags)
