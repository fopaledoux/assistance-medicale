from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any
import unicodedata

from langchain_core.embeddings import Embeddings

from app.core.config import settings


TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class EmbeddingModelInfo:
    name: str
    dimensions: int


class LightweightHashingEmbeddings(Embeddings):
    """Small deterministic embedding model for the local MVP.

    It avoids network/model downloads and can be swapped later for a semantic
    model while preserving the vector store interface.
    """

    def __init__(
        self,
        *,
        model_name: str = settings.EMBEDDING_MODEL_NAME,
        dimensions: int = settings.EMBEDDING_DIMENSIONS,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive")
        self.info = EmbeddingModelInfo(name=model_name, dimensions=dimensions)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.info.dimensions
        tokens = tokenize(text)
        features = tokens + [f"{left}_{right}" for left, right in zip(tokens, tokens[1:])]

        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.info.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


class BioBertEmbeddings(Embeddings):
    """BioBERT sentence embeddings for biomedical semantic retrieval."""

    def __init__(
        self,
        *,
        model_name: str = settings.BIOBERT_MODEL_NAME,
        device: str = settings.BIOBERT_DEVICE,
        batch_size: int = settings.BIOBERT_BATCH_SIZE,
        normalize_embeddings: bool = settings.BIOBERT_NORMALIZE_EMBEDDINGS,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "BioBERT embeddings require sentence-transformers. "
                "Install backend requirements or rebuild the backend Docker image."
            ) from exc

        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.model: Any = SentenceTransformer(model_name, device=device)
        dimensions = (
            self.model.get_sentence_embedding_dimension()
            or settings.EMBEDDING_DIMENSIONS
        )
        self.info = EmbeddingModelInfo(name=model_name, dimensions=int(dimensions))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
    return TOKEN_PATTERN.findall(ascii_text)


def get_embedding_model() -> Embeddings:
    if settings.EMBEDDING_MODEL_NAME == "hashing-mvp-384":
        return LightweightHashingEmbeddings(
            model_name=settings.EMBEDDING_MODEL_NAME,
            dimensions=settings.EMBEDDING_DIMENSIONS,
        )
    if settings.EMBEDDING_MODEL_NAME == "biobert":
        return BioBertEmbeddings()
    raise RuntimeError(
        "Unsupported embedding model "
        f"{settings.EMBEDDING_MODEL_NAME!r}. "
        "Use 'biobert' or 'hashing-mvp-384'."
    )
