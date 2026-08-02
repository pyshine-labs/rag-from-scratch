"""
RAG Pipeline — retrieve, augment, generate.

Ties together chunking, embeddings, vector store, retrievers, and an LLM.

Pure Python, no external dependencies.

Tutorial: https://pyshine.com/Quick-Python-Tips/

Components:
  - RAGPipeline:    End-to-end RAG (query → retrieve → augment → generate)
  - ContextBuilder: Format retrieved documents into a context string
  - Reranker:       Re-score retrieved documents
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .chunking import Chunk, chunk_document
from .embeddings import TFIDF, HashingEmbed, BagOfWords
from .retrievers import Retriever, TopKRetriever
from .vectorstore import Document, SearchResult, VectorStore


# ---------------------------------------------------------------------------
# Context Builder
# ---------------------------------------------------------------------------
class ContextBuilder:
    """Format retrieved documents into a context string for the LLM.

    >>> results = [SearchResult(Document("Fact 1"), 0.9), SearchResult(Document("Fact 2"), 0.8)]
    >>> builder = ContextBuilder()
    >>> ctx = builder.build(results)
    >>> "Fact 1" in ctx
    True
    >>> "Fact 2" in ctx
    True
    """

    def __init__(
        self,
        template: str = "{context}\n\nQuestion: {question}\nAnswer:",
        max_context_chars: int = 4000,
        include_scores: bool = False,
        separator: str = "\n\n",
    ) -> None:
        self.template = template
        self.max_context_chars = max_context_chars
        self.include_scores = include_scores
        self.separator = separator

    def build(self, results: List[SearchResult], question: str = "") -> str:
        """Build a context string from search results."""
        parts: List[str] = []
        total_chars = 0

        for i, r in enumerate(results, 1):
            text = r.document.text
            if self.include_scores:
                text = f"[score: {r.score:.3f}] {text}"

            if total_chars + len(text) > self.max_context_chars:
                break

            parts.append(f"[{i}] {text}")
            total_chars += len(text)

        context = self.separator.join(parts)

        if "{context}" in self.template and "{question}" in self.template:
            return self.template.format(context=context, question=question)
        elif "{context}" in self.template:
            return self.template.format(context=context)
        else:
            return context


# ---------------------------------------------------------------------------
# Reranker
# ---------------------------------------------------------------------------
class Reranker:
    """Re-score retrieved documents using a custom scoring function.

    >>> results = [SearchResult(Document("short"), 0.5), SearchResult(Document("longer text"), 0.4)]
    >>> reranker = Reranker(lambda doc, query: len(doc.text))
    >>> rereranked = reranker.rerank(results, "query")
    >>> rereranked[0].document.text
    'longer text'
    """

    def __init__(self, score_fn: Callable[[Document, str], float]) -> None:
        self.score_fn = score_fn

    def rerank(
        self,
        results: List[SearchResult],
        query: str,
    ) -> List[SearchResult]:
        """Re-score and re-sort results."""
        for r in results:
            r.score = self.score_fn(r.document, query)
        results.sort(key=lambda r: r.score, reverse=True)
        for i, r in enumerate(results):
            r.rank = i + 1
        return results


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------
class RAGPipeline:
    """End-to-end RAG: ingest → embed → retrieve → augment → generate.

    >>> from .embeddings import HashingEmbed
    >>> store = VectorStore()
    >>> embedder = HashingEmbed(16)
    >>> retriever = TopKRetriever(store, embedder, k=2)
    >>> def llm(prompt): return f"Answer based on: {prompt[:20]}"
    >>> rag = RAGPipeline(retriever, llm)
    >>> rag.ingest(["Paris is in France.", "France is in Europe."])
    >>> answer = rag.query("Where is Paris?")
    >>> "Answer" in answer
    True
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: Callable[[str], str],
        context_builder: Optional[ContextBuilder] = None,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.context_builder = context_builder or ContextBuilder()
        self.reranker = reranker
        self._documents: List[str] = []

    def ingest(
        self,
        documents: Sequence[str],
        chunk_strategy: str = "recursive",
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> int:
        """Ingest documents: chunk, embed, and add to the store.

        Returns the number of chunks created.
        """
        all_chunks: List[str] = []

        for doc_text in documents:
            self._documents.append(doc_text)
            chunks = chunk_document(
                doc_text,
                strategy=chunk_strategy,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend([c.text for c in chunks])

        # Embed and add to store
        for chunk_text in all_chunks:
            emb = self.retriever.embedder.transform_one(chunk_text)
            self.retriever.store.add(Document(text=chunk_text, embedding=emb))

        return len(all_chunks)

    def retrieve(self, query: str, k: Optional[int] = None) -> List[SearchResult]:
        """Retrieve relevant documents for a query."""
        results = self.retriever.retrieve(query, k=k)
        if self.reranker:
            results = self.reranker.rerank(results, query)
        return results

    def augment(self, query: str, results: List[SearchResult]) -> str:
        """Build the augmented prompt with retrieved context."""
        return self.context_builder.build(results, query)

    def generate(self, prompt: str) -> str:
        """Call the LLM with the augmented prompt."""
        return self.llm(prompt)

    def query(self, question: str, k: Optional[int] = None) -> str:
        """End-to-end: retrieve → augment → generate."""
        results = self.retrieve(question, k=k)
        prompt = self.augment(question, results)
        return self.generate(prompt)

    def query_with_sources(
        self,
        question: str,
        k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Like query() but also returns the sources used."""
        results = self.retrieve(question, k=k)
        prompt = self.augment(question, results)
        answer = self.generate(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "text": r.document.text,
                    "score": r.score,
                    "rank": r.rank,
                    "metadata": r.document.metadata,
                }
                for r in results
            ],
            "prompt": prompt,
        }


# ---------------------------------------------------------------------------
# Convenience: create a RAG pipeline from scratch
# ---------------------------------------------------------------------------
def create_rag(
    documents: Sequence[str],
    llm: Callable[[str], str],
    embedder: Optional[Any] = None,
    chunk_strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 50,
    k: int = 4,
) -> RAGPipeline:
    """Create a RAG pipeline from documents and an LLM.

    >>> from .embeddings import HashingEmbed
    >>> embedder = HashingEmbed(32)
    >>> def llm(prompt): return "I don't know"
    >>> rag = create_rag(["doc1", "doc2"], llm, embedder=embedder, chunk_size=100)
    >>> isinstance(rag, RAGPipeline)
    True
    """
    if embedder is None:
        embedder = HashingEmbed(n_features=128)

    # Fit the embedder on the corpus if it supports fitting (e.g. TF-IDF, BoW)
    if hasattr(embedder, "fit"):
        embedder.fit(list(documents))

    store = VectorStore()
    retriever = TopKRetriever(store, embedder, k=k)
    rag = RAGPipeline(retriever, llm)
    rag.ingest(
        documents,
        chunk_strategy=chunk_strategy,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return rag
