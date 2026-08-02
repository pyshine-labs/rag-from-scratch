"""
Embeddings — convert text to vectors in pure Python.

No numpy, no transformers. Three methods:
  - BagOfWords:    one-hot word counts
  - TFIDF:         term frequency × inverse document frequency
  - HashingEmbed:  hashed bag-of-words (fixed-size, no vocabulary)

Tutorial: https://pyshine.com/Quick-Python-Tips/
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Simple tokenizer — splits on non-alphanumeric, lowercases.

    >>> tokenize("Hello, World! 123")
    ['hello', 'world', '123']
    """
    if lowercase:
        text = text.lower()
    return [t for t in re.split(r"\W+", text) if t]


# ---------------------------------------------------------------------------
# Bag of Words
# ---------------------------------------------------------------------------
class BagOfWords:
    """Bag-of-words embeddings with a learned vocabulary.

    >>> bow = BagOfWords()
    >>> bow.fit(["the cat sat", "the dog ran"])
    >>> vec = bow.transform("the cat ran")
    >>> len(vec)
    5
    >>> bow.transform_one("cat sat")[bow.vocab_["cat"]]
    1
    """

    def __init__(self, lowercase: bool = True) -> None:
        self.lowercase = lowercase
        self.vocab_: Dict[str, int] = {}

    def fit(self, documents: Sequence[str]) -> "BagOfWords":
        """Build vocabulary from a list of documents."""
        vocab: Dict[str, int] = {}
        for doc in documents:
            for token in tokenize(doc, self.lowercase):
                if token not in vocab:
                    vocab[token] = len(vocab)
        self.vocab_ = vocab
        return self

    def transform_one(self, document: str) -> List[int]:
        """Convert a single document to a count vector."""
        vec = [0] * len(self.vocab_)
        for token in tokenize(document, self.lowercase):
            idx = self.vocab_.get(token)
            if idx is not None:
                vec[idx] += 1
        return vec

    def transform(self, documents: Union[str, Sequence[str]]) -> List[List[int]]:
        """Convert one or more documents to count vectors."""
        if isinstance(documents, str):
            return [self.transform_one(documents)]
        return [self.transform_one(doc) for doc in documents]

    def fit_transform(self, documents: Sequence[str]) -> List[List[int]]:
        """Fit then transform."""
        self.fit(documents)
        return self.transform(documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vocab_)


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------
class TFIDF:
    """TF-IDF embeddings.

    >>> tfidf = TFIDF()
    >>> tfidf.fit(["the cat sat", "the dog ran"])
    >>> vec = tfidf.transform_one("the cat ran")
    >>> len(vec)
    5
    """

    def __init__(self, lowercase: bool = True, smooth_idf: bool = True) -> None:
        self.lowercase = lowercase
        self.smooth_idf = smooth_idf
        self.vocab_: Dict[str, int] = {}
        self.idf_: Dict[str, float] = {}

    def fit(self, documents: Sequence[str]) -> "TFIDF":
        """Compute IDF scores from a corpus."""
        # Build vocabulary
        vocab: Dict[str, int] = {}
        doc_freq: Dict[str, int] = {}
        n_docs = len(documents)

        for doc in documents:
            tokens = set(tokenize(doc, self.lowercase))
            for token in tokens:
                if token not in vocab:
                    vocab[token] = len(vocab)
                doc_freq[token] = doc_freq.get(token, 0) + 1

        self.vocab_ = vocab

        # Compute IDF
        for token, df in doc_freq.items():
            if self.smooth_idf:
                self.idf_[token] = math.log((1 + n_docs) / (1 + df)) + 1
            else:
                self.idf_[token] = math.log(n_docs / df) + 1

        return self

    def transform_one(self, document: str) -> List[float]:
        """Convert a document to a TF-IDF vector."""
        vec = [0.0] * len(self.vocab_)
        tokens = tokenize(document, self.lowercase)

        # Term frequency
        tf: Dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1

        # TF-IDF
        for token, count in tf.items():
            idx = self.vocab_.get(token)
            if idx is not None:
                idf = self.idf_.get(token, 0.0)
                vec[idx] = count * idf

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]

        return vec

    def transform(self, documents: Union[str, Sequence[str]]) -> List[List[float]]:
        if isinstance(documents, str):
            return [self.transform_one(documents)]
        return [self.transform_one(doc) for doc in documents]

    def fit_transform(self, documents: Sequence[str]) -> List[List[float]]:
        self.fit(documents)
        return self.transform(documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self.vocab_)


# ---------------------------------------------------------------------------
# Hashing Embeddings
# ---------------------------------------------------------------------------
class HashingEmbed:
    """Hashing trick embeddings — fixed-size, no vocabulary needed.

    >>> he = HashingEmbed(n_features=16)
    >>> vec = he.transform_one("hello world hello")
    >>> len(vec)
    16
    >>> sum(1 for v in vec if v != 0) <= 2  # at most 2 unique tokens
    True
    """

    def __init__(
        self,
        n_features: int = 256,
        lowercase: bool = True,
        signed: bool = False,
    ) -> None:
        self.n_features = n_features
        self.lowercase = lowercase
        self.signed = signed

    def _hash(self, token: str) -> int:
        """Hash a token to an index in [0, n_features)."""
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h[:8], 16) % self.n_features

    def _sign(self, token: str) -> int:
        """Return +1 or -1 based on token hash (for signed hashing)."""
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return 1 if int(h[8], 16) % 2 == 0 else -1

    def transform_one(self, document: str) -> List[float]:
        """Convert a document to a hashed vector."""
        vec = [0.0] * self.n_features
        tokens = tokenize(document, self.lowercase)

        for token in tokens:
            idx = self._hash(token)
            sign = self._sign(token) if self.signed else 1
            vec[idx] += sign

        # L2 normalize
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]

        return vec

    def transform(self, documents: Union[str, Sequence[str]]) -> List[List[float]]:
        if isinstance(documents, str):
            return [self.transform_one(documents)]
        return [self.transform_one(doc) for doc in documents]


# ---------------------------------------------------------------------------
# Similarity functions
# ---------------------------------------------------------------------------
def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute the dot product of two vectors.

    >>> dot_product([1, 2, 3], [4, 5, 6])
    32
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors.

    >>> cosine_similarity([1, 0, 0], [1, 0, 0])
    1.0
    >>> cosine_similarity([1, 0, 0], [0, 1, 0])
    0.0
    >>> cosine_similarity([1, 0, 0], [-1, 0, 0])
    -1.0
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute Euclidean distance between two vectors.

    >>> euclidean_distance([0, 0], [3, 4])
    5.0
    """
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def euclidean_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Convert Euclidean distance to a similarity score in [0, 1].

    >>> euclidean_similarity([0, 0], [0, 0])
    1.0
    """
    dist = euclidean_distance(a, b)
    return 1.0 / (1.0 + dist)
