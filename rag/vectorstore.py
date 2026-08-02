"""
Vector Store — in-memory vector database for RAG.

Stores documents and their embeddings, supports similarity search.

Pure Python, no external dependencies.

Tutorial: https://pyshine.com/Quick-Python-Tips/
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .embeddings import cosine_similarity, dot_product, euclidean_similarity


class Document:
    """A document with text, optional metadata, and an embedding.

    >>> doc = Document("hello world", metadata={"source": "test"})
    >>> doc.text
    'hello world'
    """

    def __init__(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
        embedding: Optional[Sequence[float]] = None,
        id: Optional[str] = None,
    ) -> None:
        self.text = text
        self.metadata = metadata or {}
        self.embedding = list(embedding) if embedding is not None else None
        self.id = id

    def __repr__(self) -> str:
        preview = self.text[:40].replace("\n", " ")
        return f"Document({preview}..., meta={self.metadata})"

    def __len__(self) -> int:
        return len(self.text)


class VectorStore:
    """In-memory vector store with similarity search.

    >>> store = VectorStore()
    >>> store.add(Document("The cat sat", embedding=[1, 0]))
    >>> store.add(Document("The dog ran", embedding=[0, 1]))
    >>> results = store.search([1, 0], k=1)
    >>> results[0].document.text
    'The cat sat'
    """

    def __init__(self, similarity_metric: str = "cosine") -> None:
        self.documents: List[Document] = []
        self._embeddings: List[List[float]] = []
        self.similarity_metric = similarity_metric

    def add(self, document: Document) -> int:
        """Add a document. Returns its index."""
        if document.embedding is None:
            raise ValueError("Document must have an embedding")
        idx = len(self.documents)
        self.documents.append(document)
        self._embeddings.append(list(document.embedding))
        return idx

    def add_many(self, documents: Sequence[Document]) -> List[int]:
        """Add multiple documents. Returns their indices."""
        return [self.add(doc) for doc in documents]

    def add_texts(
        self,
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[int]:
        """Convenience method to add texts with embeddings."""
        if len(texts) != len(embeddings):
            raise ValueError("texts and embeddings must have same length")
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas length mismatch")

        indices = []
        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            meta = metadatas[i] if metadatas else {}
            doc = Document(text=text, metadata=meta, embedding=emb)
            indices.append(self.add(doc))
        return indices

    def _similarity(self, query: Sequence[float], doc_emb: Sequence[float]) -> float:
        """Compute similarity based on the configured metric."""
        if self.similarity_metric == "cosine":
            return cosine_similarity(query, doc_emb)
        elif self.similarity_metric == "dot":
            return dot_product(query, doc_emb)
        elif self.similarity_metric == "euclidean":
            return euclidean_similarity(query, doc_emb)
        else:
            raise ValueError(f"Unknown metric: {self.similarity_metric}")

    def search(
        self,
        query_embedding: Sequence[float],
        k: int = 4,
        filter_fn: Optional[Any] = None,
    ) -> List["SearchResult"]:
        """Search for the top-k most similar documents.

        >>> store = VectorStore()
        >>> store.add(Document("cat", embedding=[1, 0]))
        >>> store.add(Document("dog", embedding=[0, 1]))
        >>> results = store.search([1, 0], k=1)
        >>> len(results)
        1
        """
        if not self.documents:
            return []

        scored: List[Tuple[float, int]] = []
        for i, doc_emb in enumerate(self._embeddings):
            if filter_fn is not None and not filter_fn(self.documents[i]):
                continue
            score = self._similarity(query_embedding, doc_emb)
            scored.append((score, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:k]

        return [
            SearchResult(
                document=self.documents[idx],
                score=score,
                rank=rank + 1,
            )
            for rank, (score, idx) in enumerate(top)
        ]

    def search_with_threshold(
        self,
        query_embedding: Sequence[float],
        k: int = 4,
        min_score: float = 0.0,
    ) -> List["SearchResult"]:
        """Search but only return results above a score threshold."""
        results = self.search(query_embedding, k=k)
        return [r for r in results if r.score >= min_score]

    def get(self, index: int) -> Document:
        """Get a document by index."""
        return self.documents[index]

    def get_by_id(self, id: str) -> Optional[Document]:
        """Get a document by its id."""
        for doc in self.documents:
            if doc.id == id:
                return doc
        return None

    def where(self, filter_fn: Any) -> List[Document]:
        """Filter documents by a predicate."""
        return [doc for doc in self.documents if filter_fn(doc)]

    def count(self) -> int:
        """Number of documents."""
        return len(self.documents)

    def clear(self) -> None:
        """Remove all documents."""
        self.documents.clear()
        self._embeddings.clear()

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self):
        return iter(self.documents)


class SearchResult:
    """A search result with a document and relevance score."""

    def __init__(self, document: Document, score: float, rank: int = 0) -> None:
        self.document = document
        self.score = score
        self.rank = rank

    def __repr__(self) -> str:
        return f"SearchResult(score={self.score:.4f}, rank={self.rank}, doc={self.document})"

    @property
    def text(self) -> str:
        return self.document.text

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.document.metadata
