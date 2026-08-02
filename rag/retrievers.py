"""
Retrievers — fetch relevant documents from a VectorStore.

Pure Python, no external dependencies.

Tutorial: https://pyshine.com/Quick-Python-Tips/

Retrievers:
  - TopKRetriever:      Simple top-k similarity search
  - ThresholdRetriever: Only return results above a score
  - MMRRetriever:       Maximal Marginal Relevance (diversity-aware)
  - MultiQueryRetriever: Generate variations of the query, merge results
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Union

from .embeddings import cosine_similarity
from .vectorstore import Document, SearchResult, VectorStore


# ---------------------------------------------------------------------------
# Base Retriever
# ---------------------------------------------------------------------------
class Retriever:
    """Base retriever interface."""

    def retrieve(self, query: str, k: int = 4) -> List[SearchResult]:
        raise NotImplementedError

    def __call__(self, query: str, k: int = 4) -> List[SearchResult]:
        return self.retrieve(query, k)


# ---------------------------------------------------------------------------
# Top-K Retriever
# ---------------------------------------------------------------------------
class TopKRetriever(Retriever):
    """Simple top-k similarity search.

    >>> store = VectorStore()
    >>> store.add(Document("cats are great", embedding=[1, 0]))
    >>> store.add(Document("dogs are loyal", embedding=[0, 1]))
    >>> from .embeddings import HashingEmbed
    >>> emb = HashingEmbed(8)
    >>> retriever = TopKRetriever(store, emb, k=1)
    >>> results = retriever.retrieve("cats")
    >>> len(results)
    1
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        k: int = 4,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.k = k

    def retrieve(self, query: str, k: Optional[int] = None) -> List[SearchResult]:
        n = k or self.k
        query_emb = self.embedder.transform_one(query)
        return self.store.search(query_emb, k=n)


# ---------------------------------------------------------------------------
# Threshold Retriever
# ---------------------------------------------------------------------------
class ThresholdRetriever(Retriever):
    """Only return results above a minimum similarity score.

    >>> store = VectorStore()
    >>> store.add(Document("cat", embedding=[1, 0]))
    >>> store.add(Document("dog", embedding=[0, 1]))
    >>> retriever = ThresholdRetriever(store, MockEmbedder(), min_score=0.5)
    >>> results = retriever.retrieve("cat")
    >>> all(r.score >= 0.5 for r in results)
    True
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        min_score: float = 0.5,
        k: int = 10,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.min_score = min_score
        self.k = k

    def retrieve(self, query: str, k: Optional[int] = None) -> List[SearchResult]:
        n = k or self.k
        query_emb = self.embedder.transform_one(query)
        return self.store.search_with_threshold(query_emb, k=n, min_score=self.min_score)


# ---------------------------------------------------------------------------
# MMR (Maximal Marginal Relevance) Retriever
# ---------------------------------------------------------------------------
class MMRRetriever(Retriever):
    """Maximal Marginal Relevance — balances relevance and diversity.

    Selects documents that are both relevant to the query AND diverse
    from each other. Prevents redundant results.

    >>> store = VectorStore()
    >>> store.add(Document("doc1", embedding=[1, 0, 0]))
    >>> store.add(Document("doc2", embedding=[0.99, 0.01, 0]))
    >>> store.add(Document("doc3", embedding=[0, 1, 0]))
    >>> retriever = MMRRetriever(store, MockEmbedder(), lambda_mmr=0.5)
    >>> results = retriever.retrieve("query", k=2)
    >>> len(results)
    2
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        lambda_mmr: float = 0.7,
        k: int = 4,
        fetch_k: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.lambda_mmr = lambda_mmr
        self.k = k
        self.fetch_k = fetch_k

    def retrieve(self, query: str, k: Optional[int] = None) -> List[SearchResult]:
        n = k or self.k
        query_emb = self.embedder.transform_one(query)

        # Step 1: Fetch top fetch_k candidates
        candidates = self.store.search(query_emb, k=self.fetch_k)
        if not candidates:
            return []

        # Step 2: Select using MMR
        selected: List[SearchResult] = []
        selected_embeddings: List[List[float]] = []
        remaining = list(candidates)

        while remaining and len(selected) < n:
            best_idx = 0
            best_score = float("-inf")

            for i, candidate in enumerate(remaining):
                # Relevance to query
                relevance = candidate.score

                # Diversity: max similarity to already selected
                if selected_embeddings:
                    candidate_emb = self.store._embeddings[
                        self.store.documents.index(candidate.document)
                    ]
                    max_sim = max(
                        cosine_similarity(candidate_emb, sel_emb)
                        for sel_emb in selected_embeddings
                    )
                else:
                    max_sim = 0.0

                # MMR score
                mmr_score = self.lambda_mmr * relevance - (1 - self.lambda_mmr) * max_sim

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            chosen = remaining.pop(best_idx)
            selected.append(chosen)

            # Record embedding
            chosen_idx = self.store.documents.index(chosen.document)
            selected_embeddings.append(self.store._embeddings[chosen_idx])

        # Re-rank by MMR score
        for i, r in enumerate(selected):
            r.rank = i + 1

        return selected


# ---------------------------------------------------------------------------
# Multi-Query Retriever
# ---------------------------------------------------------------------------
class MultiQueryRetriever(Retriever):
    """Generates multiple query variations, retrieves for each, merges.

    >>> store = VectorStore()
    >>> store.add(Document("cat sat", embedding=[1, 0]))
    >>> store.add(Document("dog ran", embedding=[0, 1]))
    >>> embedder = MockEmbedder()
    >>> def query_expander(q): return [q, q + " animal", q + " pet"]
    >>> retriever = MultiQueryRetriever(store, embedder, query_expander)
    >>> results = retriever.retrieve("cat")
    >>> len(results) > 0
    True
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Any,
        query_expander: Optional[Callable[[str], List[str]]] = None,
        k: int = 4,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.query_expander = query_expander or self._default_expander
        self.k = k

    @staticmethod
    def _default_expander(query: str) -> List[str]:
        """Default: just return the original query."""
        return [query]

    def retrieve(self, query: str, k: Optional[int] = None) -> List[SearchResult]:
        n = k or self.k
        queries = self.query_expander(query)

        all_results: Dict[str, SearchResult] = {}

        for q in queries:
            query_emb = self.embedder.transform_one(q)
            results = self.store.search(query_emb, k=n)
            for r in results:
                doc_id = r.document.id or r.document.text
                if doc_id not in all_results or r.score > all_results[doc_id].score:
                    all_results[doc_id] = r

        # Sort by score and return top k
        sorted_results = sorted(all_results.values(), key=lambda r: r.score, reverse=True)
        top = sorted_results[:n]

        for i, r in enumerate(top):
            r.rank = i + 1

        return top


# ---------------------------------------------------------------------------
# Mock Embedder (for testing)
# ---------------------------------------------------------------------------
class MockEmbedder:
    """Returns pre-set embeddings. Useful for tests.

    >>> emb = MockEmbedder({"cat": [1, 0], "dog": [0, 1]})
    >>> emb.transform_one("cat")
    [1, 0]
    """

    def __init__(self, embeddings: Optional[Dict[str, Sequence[float]]] = None) -> None:
        self._embeddings = embeddings or {}
        self._default = [1.0, 0.0, 0.0]

    def set(self, text: str, embedding: Sequence[float]) -> None:
        self._embeddings[text] = list(embedding)

    def transform_one(self, text: str) -> List[float]:
        if text in self._embeddings:
            return list(self._embeddings[text])
        # Hash text to a pseudo-embedding
        h = hash(text) % 100
        return [float(h % 2), float((h // 2) % 2), float((h // 4) % 2)]

    def transform(self, texts: Sequence[str]) -> List[List[float]]:
        return [self.transform_one(t) for t in texts]
