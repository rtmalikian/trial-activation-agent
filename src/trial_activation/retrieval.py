"""Hybrid retrieval: BM25 + TF-IDF vector search, RRF fusion, reranking.

The vector side uses TF-IDF embeddings computed locally so the pipeline runs
offline and in CI without an embedding API. On GCP the same interface accepts
Vertex AI text embeddings (see ``VertexEmbedder``); ranking, fusion, and
reranking are unchanged.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Chunk, tokenize


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        scores: list[tuple[int, float]] = []
        for i, tokens in enumerate(self.doc_tokens):
            tf = Counter(tokens)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                denom = tf[term] + self.k1 * (
                    1 - self.b + self.b * self.doc_len[i] / self.avg_len
                )
                score += self.idf.get(term, 0.0) * tf[term] * (self.k1 + 1) / denom
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda x: -x[1])[:top_k]


class TfidfVectorIndex:
    """Local embedding fallback: L2-normalized TF-IDF vectors, cosine search."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        df: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = [self._embed_tokens(t) for t in self.doc_tokens]

    def _embed_tokens(self, tokens: list[str]) -> dict[str, float]:
        tf = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def embed(self, text: str) -> dict[str, float]:
        return self._embed_tokens(tokenize(text))

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q = self.embed(query)
        scores = []
        for i, vec in enumerate(self.vectors):
            score = sum(q.get(t, 0.0) * v for t, v in vec.items())
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda x: -x[1])[:top_k]


class VertexEmbedder:
    """Vertex AI text-embedding adapter (used on GCP when configured).

    Kept behind the same cosine-search contract as ``TfidfVectorIndex`` so
    fusion/reranking code is identical in both environments.
    """

    def __init__(self, project: str, location: str, model: str = "text-embedding-005"):
        self.project, self.location, self.model = project, location, model

    def embed(self, text: str) -> list[float]:  # pragma: no cover - needs GCP
        from vertexai.language_models import TextEmbeddingModel

        model = TextEmbeddingModel.from_pretrained(self.model)
        return model.get_embeddings([text])[0].values


def _rrf(rankings: list[list[tuple[int, float]]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (idx, _score) in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


def rerank(query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
    """Cross-encoder-style reranker: exact-phrase + term-coverage boost.

    A production deployment swaps this for a Vertex AI Ranking API call; the
    contract (query + candidates -> reordered candidates) is the same.
    """
    q_tokens = set(tokenize(query))
    q_phrase = query.lower()

    def boost(sc: ScoredChunk) -> float:
        text = sc.chunk.text.lower()
        coverage = len(q_tokens & set(tokenize(text))) / max(len(q_tokens), 1)
        phrase = 0.15 if q_phrase in text else 0.0
        heading = 0.1 if q_tokens & set(tokenize(sc.chunk.heading)) else 0.0
        return sc.score + 0.2 * coverage + phrase + heading

    return sorted(candidates, key=boost, reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Index(chunks)
        self.vector = TfidfVectorIndex(chunks)

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        bm25_hits = self.bm25.search(query, top_k=top_k * 3)
        vector_hits = self.vector.search(query, top_k=top_k * 3)
        fused = _rrf([bm25_hits, vector_hits])
        bm25_rank = {idx: r for r, (idx, _) in enumerate(bm25_hits)}
        vector_rank = {idx: r for r, (idx, _) in enumerate(vector_hits)}
        candidates = [
            ScoredChunk(
                chunk=self.chunks[idx],
                score=score,
                bm25_rank=bm25_rank.get(idx),
                vector_rank=vector_rank.get(idx),
            )
            for idx, score in fused.items()
        ]
        return rerank(query, candidates)[:top_k]
