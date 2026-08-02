"""
Text chunking strategies — split documents into retrieval-ready chunks.

Pure Python, no external dependencies.

Tutorial: https://pyshine.com/Quick-Python-Tips/

Strategies:
  - fixed_size:     Split by character count with overlap
  - by_sentence:    Split on sentence boundaries
  - by_word:        Split by word count
  - recursive:      Try larger separators first, fall back to smaller
  - by_paragraph:   Split on blank lines
  - markdown:       Split on markdown headers
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Fixed-size chunking
# ---------------------------------------------------------------------------
def fixed_size(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[str]:
    """Split text into fixed-size character chunks with overlap.

    >>> fixed_size("Hello World!", chunk_size=5, overlap=0)
    ['Hello', ' Worl', 'd!']

    >>> fixed_size("abcdefghij", chunk_size=4, overlap=2)
    ['abcd', 'cdef', 'efgh', 'ghij']
    """
    if not text or chunk_size <= 0:
        return []
    if overlap < 0:
        overlap = 0
    if overlap >= chunk_size:
        overlap = 0

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


# ---------------------------------------------------------------------------
# Sentence chunking
# ---------------------------------------------------------------------------
_SENTENCE_ENDINGS = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences.

    >>> split_sentences("Hello world. How are you? I am fine!")
    ['Hello world.', 'How are you?', 'I am fine!']
    """
    sentences = _SENTENCE_ENDINGS.split(text.strip())
    return [s for s in sentences if s.strip()]


def by_sentence(
    text: str,
    max_chunk_size: int = 500,
    overlap_sentences: int = 0,
) -> List[str]:
    """Group sentences into chunks under max_chunk_size characters.

    >>> by_sentence("A. B. C.", max_chunk_size=10)
    ['A.', 'B.', 'C.']
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent)
        if current and current_len + sent_len + 1 > max_chunk_size:
            chunks.append(" ".join(current))
            if overlap_sentences > 0:
                overlap = current[-overlap_sentences:]
                current = list(overlap)
                current_len = sum(len(s) for s in current) + len(current) - 1
            else:
                current = []
                current_len = 0
        current.append(sent)
        current_len += sent_len + (1 if current_len > 0 else 0)

    if current:
        chunks.append(" ".join(current))

    return chunks


# ---------------------------------------------------------------------------
# Word chunking
# ---------------------------------------------------------------------------
def by_word(
    text: str,
    words_per_chunk: int = 100,
    overlap_words: int = 0,
) -> List[str]:
    """Split text by word count.

    >>> by_word("one two three four five", words_per_chunk=2)
    ['one two', 'three four', 'five']
    """
    if words_per_chunk <= 0:
        return []
    if overlap_words < 0:
        overlap_words = 0
    if overlap_words >= words_per_chunk:
        overlap_words = 0

    words = text.split()
    if not words:
        return []

    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i : i + words_per_chunk]
        chunks.append(" ".join(chunk))
        if i + words_per_chunk >= len(words):
            break
        i = i + words_per_chunk - overlap_words
    return chunks


# ---------------------------------------------------------------------------
# Paragraph chunking
# ---------------------------------------------------------------------------
def by_paragraph(text: str, max_chunk_size: int = 1000) -> List[str]:
    """Split text on blank lines, merging short paragraphs.

    >>> by_paragraph("Para 1\\n\\nPara 2\\n\\nPara 3")
    ['Para 1', 'Para 2', 'Para 3']
    """
    paragraphs = re.split(r"\n\s*\n", text.strip())
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if not paragraphs:
        return []

    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for para in paragraphs:
        if current and current_len + len(para) + 2 > max_chunk_size:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(para)
        current_len += len(para) + 2

    if current:
        chunks.append("\n\n".join(current))

    return chunks


# ---------------------------------------------------------------------------
# Recursive chunking (LangChain-style)
# ---------------------------------------------------------------------------
def recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    separators: Optional[Sequence[str]] = None,
) -> List[str]:
    """Split text recursively, trying larger separators first.

    Tries each separator in order. If a piece is still too large,
    recursively splits it with the next separator.

    >>> recursive("A\\nB\\nC\\nD", chunk_size=5, separators=["\\n", " "])
    ['A', 'B', 'C', 'D']
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    return _recursive_split(text, chunk_size, overlap, list(separators))


def _recursive_split(
    text: str,
    chunk_size: int,
    overlap: int,
    separators: List[str],
) -> List[str]:
    if not separators:
        return fixed_size(text, chunk_size, overlap)

    sep = separators[0]
    remaining_seps = separators[1:]

    if sep == "":
        return fixed_size(text, chunk_size, overlap)

    pieces = text.split(sep)
    if len(pieces) == 1:
        return _recursive_split(text, chunk_size, overlap, remaining_seps)

    chunks: List[str] = []
    current = ""
    current_len = 0

    for piece in pieces:
        piece_with_sep = piece if not current else sep + piece
        if len(piece) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
                current_len = 0
            sub_chunks = _recursive_split(piece, chunk_size, overlap, remaining_seps)
            chunks.extend(sub_chunks)
        elif current_len + len(piece_with_sep) > chunk_size:
            chunks.append(current.strip())
            if overlap > 0 and current:
                overlap_text = current[-overlap:]
                current = overlap_text + piece_with_sep
                current_len = len(current)
            else:
                current = piece
                current_len = len(piece)
        else:
            current += piece_with_sep
            current_len += len(piece_with_sep)

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Markdown chunking
# ---------------------------------------------------------------------------
def markdown(
    text: str,
    max_chunk_size: int = 1000,
) -> List[str]:
    """Split markdown on headers (##, ###, etc.).

    >>> md = "# Title\\n\\nIntro\\n\\n## Section 1\\n\\nContent 1\\n\\n## Section 2\\n\\nContent 2"
    >>> chunks = markdown(md)
    >>> len(chunks)
    3
    """
    header_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    matches = list(header_pattern.finditer(text))

    if not matches:
        return by_paragraph(text, max_chunk_size)

    chunks: List[str] = []

    # Text before first header
    if matches[0].start() > 0:
        pre = text[: matches[0].start()].strip()
        if pre:
            chunks.append(pre)

    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        if chunk:
            if len(chunk) > max_chunk_size:
                sub = by_paragraph(chunk, max_chunk_size)
                chunks.extend(sub)
            else:
                chunks.append(chunk)

    return chunks


# ---------------------------------------------------------------------------
# Chunk metadata
# ---------------------------------------------------------------------------
class Chunk:
    """A chunk of text with metadata."""

    def __init__(
        self,
        text: str,
        index: int = 0,
        source: str = "",
        metadata: Optional[dict] = None,
    ) -> None:
        self.text = text
        self.index = index
        self.source = source
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        preview = self.text[:50].replace("\n", " ")
        return f"Chunk({preview}..., len={len(self.text)})"

    def __len__(self) -> int:
        return len(self.text)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Chunk):
            return False
        return self.text == other.text and self.index == other.index


def chunk_document(
    text: str,
    strategy: str = "recursive",
    chunk_size: int = 500,
    overlap: int = 50,
    source: str = "",
) -> List[Chunk]:
    """Chunk a document using the specified strategy.

    Returns a list of Chunk objects with index and source metadata.

    >>> chunks = chunk_document("Hello world. Goodbye world.", strategy="sentence", chunk_size=100)
    >>> len(chunks)
    2
    """
    if strategy == "fixed":
        texts = fixed_size(text, chunk_size, overlap)
    elif strategy == "sentence":
        texts = by_sentence(text, chunk_size, overlap)
    elif strategy == "word":
        texts = by_word(text, chunk_size, overlap)
    elif strategy == "paragraph":
        texts = by_paragraph(text, chunk_size)
    elif strategy == "recursive":
        texts = recursive(text, chunk_size, overlap)
    elif strategy == "markdown":
        texts = markdown(text, chunk_size)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return [
        Chunk(text=t, index=i, source=source)
        for i, t in enumerate(texts)
    ]
