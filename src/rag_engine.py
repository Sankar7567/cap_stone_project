"""Document chunking and vector retrieval with optional FAISS embeddings."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DocumentChunk:
    source: str
    text: str
    chunk_index: int


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str
    score: float
    label: str


def chunk_text(text: str, max_chars: int = 700, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph and word edges."""
    if max_chars < 1 or overlap < 0 or overlap >= max_chars:
        raise ValueError("max_chars must be positive and overlap smaller than max_chars")
    clean = str(text).replace("\r", "").strip()
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + max_chars)
        if end < len(clean):
            boundary = max(clean.rfind("\n", start, end), clean.rfind(". ", start, end), clean.rfind(" ", start, end))
            if boundary > start + max_chars * 0.55:
                end = boundary + 1
        part = clean[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _fallback_embedding(text: str, dimensions: int = 384) -> list[float]:
    """Create a deterministic, normalized hashed unigram/trigram vector."""
    vector = [0.0] * dimensions
    normalized = re.sub(r"\s+", " ", text.lower())
    features = re.findall(r"[a-z0-9_+#.-]{2,}", normalized)
    features.extend(normalized[index : index + 3] for index in range(max(0, len(normalized) - 2)))
    for feature in features:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest[:4], "little")
        index = value % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _lexical_similarity(query: str, text: str) -> float:
    ignored = {"the", "and", "for", "with", "that", "this", "how", "what", "does", "from", "using"}
    query_terms = set(re.findall(r"[a-z0-9_+#.-]{2,}", query.lower())) - ignored
    text_terms = set(re.findall(r"[a-z0-9_+#.-]{2,}", text.lower())) - ignored
    if not query_terms or not text_terms:
        return 0.0
    return len(query_terms & text_terms) / math.sqrt(len(query_terms) * len(text_terms))


class RAGEngine:
    """Small local index using FAISS when installed and a cosine fallback."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.chunks: list[DocumentChunk] = []
        self.vectors: list[list[float]] = []
        self._model = None
        self._faiss = None
        self._index = None
        self.embedding_backend = "hash"
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(model_name)
                self.embedding_backend = "sentence-transformers"
            except Exception:
                self._model = None

    def _embed(self, texts: Iterable[str]) -> list[list[float]]:
        values = list(texts)
        if self._model is not None:
            embedded = self._model.encode(values, normalize_embeddings=True)
            vectors = [[float(value) for value in row] for row in embedded]
        else:
            vectors = [_fallback_embedding(value) for value in values]
        return vectors

    def _try_faiss(self, vectors: list[list[float]]) -> None:
        if not vectors:
            self._index = None
            return
        try:
            import faiss
            import numpy as np

            array = np.asarray(vectors, dtype="float32")
            faiss.normalize_L2(array)
            index = faiss.IndexFlatIP(array.shape[1])
            index.add(array)
            self._faiss = faiss
            self._index = index
            if "+faiss" not in self.embedding_backend:
                self.embedding_backend += "+faiss"
        except ImportError:
            self._faiss = None
            self._index = None

    def add_text(self, text: str, source: str = "notes") -> int:
        pieces = chunk_text(text)
        new_chunks = [DocumentChunk(source=source, text=piece, chunk_index=index) for index, piece in enumerate(pieces)]
        self.chunks.extend(new_chunks)
        self.vectors = self._embed(chunk.text for chunk in self.chunks)
        self._try_faiss(self.vectors)
        return len(new_chunks)

    def add_file(self, path: str | Path) -> int:
        file_path = Path(path)
        return self.add_text(file_path.read_text(encoding="utf-8"), source=file_path.name)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not self.chunks or top_k < 1:
            return []
        query_vector = self._embed([query])[0]
        if self._index is not None:
            import numpy as np

            scores, indexes = self._index.search(np.asarray([query_vector], dtype="float32"), min(top_k, len(self.chunks)))
            ranked = [(int(index), float(score)) for index, score in zip(indexes[0], scores[0]) if index >= 0]
        else:
            ranked = [
                (
                    index,
                    max(0.0, sum(left * right for left, right in zip(query_vector, vector))) * 0.25
                    + _lexical_similarity(query, chunk.text) * 0.75,
                )
                for index, (vector, chunk) in enumerate(zip(self.vectors, self.chunks))
            ]
            ranked.sort(key=lambda item: item[1], reverse=True)
            ranked = ranked[:top_k]
        return [
            RetrievedChunk(
                source=self.chunks[index].source,
                text=self.chunks[index].text,
                score=score,
                label=f"[Source {rank}]",
            )
            for rank, (index, score) in enumerate(ranked, start=1)
        ]

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)
