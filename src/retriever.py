"""Find the chunks most relevant to a question.

Three methods, so they can be compared (see src/evaluate.py):
- "vector":  semantic search with sentence embeddings (understands meaning,
             e.g. "car" ~ "automobile", but can miss exact terms or codes)
- "bm25":    classic keyword search (great for exact words, names, numbers)
- "hybrid":  combine both rankings with Reciprocal Rank Fusion (RRF)
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.chunker import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # small, fast, runs on CPU


class SentenceEmbedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder, vectors=None):
        if not chunks:
            raise ValueError("No text found. Is the PDF scanned (image only)?")
        self.chunks = chunks
        self.embed = embedder
        # vectors can be passed in from a saved index, so the app starts fast
        if vectors is None:
            vectors = embedder([c.text for c in chunks])
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def _vector_rank(self, question: str) -> np.ndarray:
        q = np.asarray(self.embed([question]), dtype=np.float32)[0]
        return np.argsort(-(self.vectors @ q))          # cosine (vectors are normalised)

    def _bm25_rank(self, question: str) -> np.ndarray:
        return np.argsort(-self.bm25.get_scores(tokenize(question)))

    def search(self, question: str, k: int = 4, method: str = "hybrid") -> list[Chunk]:
        if method == "vector":
            order = self._vector_rank(question)
        elif method == "bm25":
            order = self._bm25_rank(question)
        elif method == "hybrid":
            # RRF: score = sum of 1 / (60 + rank) over both rankings.
            # Uses only ranks, so the two very different score scales don't matter.
            scores = np.zeros(len(self.chunks))
            for order_ in (self._vector_rank(question), self._bm25_rank(question)):
                scores[order_] += 1 / (60 + np.arange(1, len(order_) + 1))
            order = np.argsort(-scores)
        else:
            raise ValueError(f"unknown method {method}")
        return [self.chunks[i] for i in order[:k]]
