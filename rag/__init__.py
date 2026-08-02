"""
RAG from Scratch — Retrieval-Augmented Generation in pure Python.

No numpy, no langchain, no openai. Just the standard library.

Tutorial: https://pyshine.com/Quick-Python-Tips/

Modules:
  - chunking:    Text chunking strategies (fixed, sentence, recursive, markdown)
  - embeddings:  TF-IDF, Bag-of-Words, Hashing embeddings + similarity functions
  - vectorstore: In-memory VectorStore with Document and SearchResult
  - retrievers:  Top-K, Threshold, MMR (diversity), Multi-Query retrievers
  - pipeline:    RAGPipeline, ContextBuilder, Reranker, create_rag()
"""

from .chunking import (
    fixed_size, by_sentence, by_word, by_paragraph, recursive, markdown,
    split_sentences, chunk_document, Chunk,
)
from .embeddings import (
    tokenize, BagOfWords, TFIDF, HashingEmbed,
    dot_product, cosine_similarity, euclidean_distance, euclidean_similarity,
)
from .vectorstore import Document, VectorStore, SearchResult
from .retrievers import (
    Retriever, TopKRetriever, ThresholdRetriever,
    MMRRetriever, MultiQueryRetriever, MockEmbedder,
)
from .pipeline import (
    ContextBuilder, Reranker, RAGPipeline, create_rag,
)

__all__ = [
    # Chunking
    "fixed_size", "by_sentence", "by_word", "by_paragraph",
    "recursive", "markdown", "split_sentences",
    "chunk_document", "Chunk",
    # Embeddings
    "tokenize", "BagOfWords", "TFIDF", "HashingEmbed",
    "dot_product", "cosine_similarity",
    "euclidean_distance", "euclidean_similarity",
    # Vector Store
    "Document", "VectorStore", "SearchResult",
    # Retrievers
    "Retriever", "TopKRetriever", "ThresholdRetriever",
    "MMRRetriever", "MultiQueryRetriever", "MockEmbedder",
    # Pipeline
    "ContextBuilder", "Reranker", "RAGPipeline", "create_rag",
]
