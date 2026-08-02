# RAG from Scratch

> Build **Retrieval-Augmented Generation** in pure Python. No LangChain. No OpenAI SDK. No numpy. Just the standard library.

**110 tests passing. Zero dependencies. LLM-agnostic.**

<p align="center">
  <img src="https://img.shields.io/badge/tests-110%20passed-brightgreen" />
  <img src="https://img.shields.io/badge/dependencies-0-blue" />
  <img src="https://img.shields.io/badge/python-3.7%2B-yellow" />
  <img src="https://img.shields.io/badge/license-MIT-orange" />
</p>

---

## Why This Repo?

Every company is building RAG. But most tutorials wrap it in 5 layers of abstraction — LangChain, LlamaIndex, Pinecone, OpenAI, vector DBs — until you can't see what's actually happening.

This repo shows you **exactly how RAG works**, line by line, in pure Python. No black boxes.

```
┌─────────────────────────────────────────────────────────┐
│                    RAG PIPELINE                          │
│                                                          │
│  Documents → Chunk → Embed → Store → Retrieve → Generate │
│                                                          │
│  "How do I deploy a FastAPI app?"                        │
│       ↓                                                  │
│  [Chunk: "Deploy FastAPI with: uvicorn main:app..."]     │
│       ↓                                                  │
│  Context: "Deploy FastAPI with: uvicorn main:app..."     │
│       ↓                                                  │
│  LLM: "To deploy FastAPI, run: uvicorn main:app..."      │
└─────────────────────────────────────────────────────────┘
```

**Tutorial**: [pyshine.com/Quick-Python-Tips/](https://pyshine.com/Quick-Python-Tips/)

---

## Quick Start

```bash
git clone https://github.com/pyshine-labs/rag-from-scratch.git
cd rag-from-scratch
python tests/test_rag.py  # 110/110 passed
```

### 5-Line RAG

```python
from rag import create_rag

rag = create_rag(
    documents=["Paris is the capital of France.", "Tokyo is the capital of Japan."],
    llm=lambda prompt: f"Based on context: {prompt[:50]}",
)

print(rag.query("What is the capital of France?"))
# → Based on context: [1] Paris is the capital of France.
```

### With a Real LLM (ChatGPT / Claude / Any API)

```python
from rag import create_rag

def my_llm(prompt: str) -> str:
    # Call OpenAI, Claude, Ollama, or any LLM here
    import requests
    response = requests.post("https://api.openai.com/v1/chat/completions", ...)
    return response.json()["choices"][0]["message"]["content"]

rag = create_rag(
    documents=open("knowledge_base.txt").read().split("\n\n"),
    llm=my_llm,
)

answer = rag.query_with_sources("How do I configure the server?")
print(answer["answer"])
for src in answer["sources"]:
    print(f"  [{src['rank']}] score={src['score']:.3f}: {src['text'][:80]}")
```

---

## What's Inside?

### 6 Chunking Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| `fixed_size` | Split by character count + overlap | Simple, predictable |
| `by_sentence` | Group sentences under max size | Articles, prose |
| `by_word` | Split by word count | Token-budget control |
| `by_paragraph` | Split on blank lines | Structured docs |
| `recursive` | Try larger separators first | **General purpose (default)** |
| `markdown` | Split on `#`, `##`, `###` | READMEs, docs |

```python
from rag import chunk_document

# Recursive (LangChain-style)
chunks = chunk_document(text, strategy="recursive", chunk_size=500, overlap=50)

# Markdown
chunks = chunk_document(md_text, strategy="markdown", chunk_size=1000)

for chunk in chunks:
    print(f"[{chunk.index}] {chunk.text[:80]}...")
```

### 3 Embedding Methods (Pure Python)

| Method | Vocab Needed | Size | Description |
|--------|-------------|------|-------------|
| `BagOfWords` | Yes | Dynamic | Word count vectors |
| `TFIDF` | Yes | Dynamic | TF × IDF, L2-normalized |
| `HashingEmbed` | No | Fixed | Hashing trick, no vocab |

```python
from rag import TFIDF, HashingEmbed

# TF-IDF (learns vocabulary from corpus)
tfidf = TFIDF()
tfidf.fit(["the cat sat", "the dog ran"])
vec = tfidf.transform_one("the cat ran")
# → [0.0, 0.71, 0.71, 0.0, 0.0]  (L2-normalized)

# Hashing (no vocabulary needed, fixed size)
hasher = HashingEmbed(n_features=256)
vec = hasher.transform_one("hello world")
# → [0.0, 0.0, ..., 0.577, ..., 0.577, ...]  (fixed 256-dim)
```

### Vector Store with 3 Similarity Metrics

```python
from rag import VectorStore, Document

store = VectorStore(similarity_metric="cosine")  # or "dot", "euclidean"
store.add(Document("Cats are great pets", embedding=[0.8, 0.2]))
store.add(Document("Dogs are loyal friends", embedding=[0.2, 0.8]))

results = store.search([0.9, 0.1], k=1)
print(results[0].document.text)  # → "Cats are great pets"
print(results[0].score)          # → 0.9899

# Filter by metadata
store.add(Document("Birds can fly", embedding=[0.5, 0.5], metadata={"category": "wild"}))
wild = store.where(lambda d: d.metadata.get("category") == "wild")
```

### 4 Retrievers

| Retriever | Description | When to Use |
|-----------|-------------|-------------|
| `TopKRetriever` | Simple top-k similarity | Default, fast |
| `ThresholdRetriever` | Only results above score | Quality control |
| `MMRRetriever` | Maximal Marginal Relevance | **Avoid redundant results** |
| `MultiQueryRetriever` | Multiple query variations | Better recall |

```python
from rag import MMRRetriever, MultiQueryRetriever

# MMR: balance relevance + diversity
retriever = MMRRetriever(store, embedder, lambda_mmr=0.7, k=4)
# lambda=1.0 → pure relevance (like TopK)
# lambda=0.0 → pure diversity

# Multi-Query: expand the query, merge results
def expand(q):
    return [q, q + " explained", q + " example"]

retriever = MultiQueryRetriever(store, embedder, query_expander=expand)
```

### RAG Pipeline + Reranker + Context Builder

```python
from rag import RAGPipeline, TopKRetriever, ContextBuilder, Reranker

# Custom context template
builder = ContextBuilder(
    template="Context:\n{context}\n\nQ: {question}\nA:",
    max_context_chars=2000,
    include_scores=True,
)

# Custom reranker (e.g., prefer longer documents)
reranker = Reranker(score_fn=lambda doc, query: len(doc.text))

rag = RAGPipeline(
    retriever=TopKRetriever(store, embedder, k=10),
    llm=my_llm,
    context_builder=builder,
    reranker=reranker,
)

# Query with full source tracking
result = rag.query_with_sources("How does X work?")
print(result["answer"])
print(f"Used {len(result['sources'])} sources")
```

---

## Architecture

```
rag/
├── __init__.py        # Public API
├── chunking.py        # 6 chunking strategies + Chunk class
├── embeddings.py      # TF-IDF, BoW, Hashing + similarity functions
├── vectorstore.py     # VectorStore, Document, SearchResult
├── retrievers.py      # TopK, Threshold, MMR, MultiQuery + MockEmbedder
└── pipeline.py        # RAGPipeline, ContextBuilder, Reranker, create_rag()

tests/
├── framework.py       # Minimal test framework (zero deps)
└── test_rag.py        # 110 tests covering everything
```

---

## How RAG Works (Visual)

```
Step 1: INGEST
┌──────────────────┐
│  "Paris is the   │  →  chunk  →  embed  →  VectorStore
│   capital of     │     ─────     ─────      ┌─────────┐
│   France..."     │   [chunk1]   [0.7,0.3]  │ Vector  │
│                  │   [chunk2]   [0.2,0.8]  │ Store   │
└──────────────────┘                         └─────────┘

Step 2: QUERY
┌──────────────────┐
│ "What is the     │  →  embed  →  search  →  top-k results
│  capital of      │     ─────     ─────       ┌──────────┐
│  France?"        │   [0.6,0.4]  cosine sim  │ [chunk1] │
└──────────────────┘                          │ [chunk3] │
                                              └──────────┘

Step 3: GENERATE
┌──────────────────────────────────┐
│ Context: [1] Paris is the cap... │  →  LLM  →  "Paris is the
│ Question: What is the capital?   │     ────     capital of France."
│ Answer:                          │
└──────────────────────────────────┘
```

---

## Comparison: This vs LangChain vs LlamaIndex

| Feature | **rag-from-scratch** | LangChain | LlamaIndex |
|---------|---------------------|-----------|------------|
| Dependencies | **0** | 50+ | 30+ |
| Lines of code | ~800 | 100k+ | 50k+ |
| Learning curve | 1 hour | 1 week | 3 days |
| Customization | **Full (it's your code)** | Hard (deep abstractions) | Medium |
| Vector DB | In-memory (swap any) | Many (complex config) | Many |
| LLM support | **Any callable** | Many (adapters) | Many |
| Production-ready | Educational | Yes | Yes |
| Understand the code | **Yes, 100%** | No, too much | Partially |

> **Use this repo to LEARN. Use LangChain in production (once you understand it).**

---

## When to Use Which Retriever?

```
Need speed?
  └─→ TopKRetriever (simple, fast)

Need quality?
  └─→ ThresholdRetriever (filter low-score junk)

Getting redundant results?
  └─→ MMRRetriever (diversity-aware)

Need better recall?
  └─→ MultiQueryRetriever (query expansion)

Need to re-order results?
  └─→ Reranker (custom scoring function)
```

---

## Embedding Cheat Sheet

```
TF-IDF:
  - Learns vocabulary from corpus
  - Best for: keyword-heavy retrieval
  - Pro: Interpretable (you can see which words matter)
  - Con: No semantic similarity (synonyms don't match)

Hashing:
  - No vocabulary needed (streaming-friendly)
  - Best for: prototyping, large-scale
  - Pro: Fixed size, no retraining
  - Con: Hash collisions

Bag-of-Words:
  - Simple word counts
  - Best for: learning, simple tasks
  - Pro: Easy to understand
  - Con: Common words dominate

For production: Use OpenAI embeddings, Sentence-BERT, or BGE.
This repo shows you HOW embeddings work, not replaces them.
```

---

## Real-World Example: QA Bot

```python
from rag import create_rag, chunk_document

# 1. Load your knowledge base
with open("docs.txt") as f:
    text = f.read()

# 2. Create RAG pipeline
def llm(prompt: str) -> str:
    # Replace with your LLM call
    return f"[LLM response based on: {prompt[:100]}...]"

rag = create_rag(
    documents=[text],
    llm=llm,
    chunk_strategy="recursive",
    chunk_size=500,
    overlap=50,
    k=3,
)

# 3. Ask questions
while True:
    q = input("Q: ")
    if q == "quit":
        break
    result = rag.query_with_sources(q)
    print(f"A: {result['answer']}\n")
    for src in result["sources"]:
        print(f"  Source [{src['rank']}] (score: {src['score']:.3f}): {src['text'][:100]}...")
```

---

## Testing

```bash
python tests/test_rag.py
```

```
============================================================
Results: 110/110 passed
============================================================
```

Tests cover:
- **Chunking**: 22 tests (fixed, sentence, word, paragraph, recursive, markdown, Chunk metadata)
- **Embeddings**: 20 tests (TF-IDF, BoW, Hashing, similarity functions, normalization)
- **VectorStore**: 20 tests (add, search, filter, threshold, metrics, iteration)
- **Retrievers**: 14 tests (TopK, Threshold, MMR diversity, MultiQuery dedup)
- **Pipeline**: 12 tests (ingest, query, sources, reranker, context builder)
- **End-to-End**: 4 tests (TF-IDF RAG, full pipeline, chunking integration, MMR diversity)

---

## Related Repositories

- [prompt-engineering-guide](https://github.com/pyshine-labs/prompt-engineering-guide) — 26 prompt techniques + 18 templates
- [ai-agents-from-scratch](https://github.com/pyshine-labs/ai-agents-from-scratch) — 9 agent patterns in pure Python
- [ml-from-scratch](https://github.com/pyshine-labs/ml-from-scratch) — 10 ML algorithms from scratch
- [python-data-science](https://github.com/pyshine-labs/python-data-science) — DataFrame, stats, plotting in pure Python

**Complete AI learning path**: Prompts → RAG → Agents → ML → Data Science

---

## Tutorials & Courses

- [pyshine.com](https://pyshine.com) — Python tutorials
- [Quick Python Tips](https://pyshine.com/Quick-Python-Tips/) — Daily Python tips
- [pyshine YouTube](https://www.youtube.com/@PyShine) — Video tutorials

---

## License

MIT — Use it, learn from it, build with it.

---

## Star History

If this helped you understand RAG, give it a star!

<p align="center">
  <a href="https://github.com/pyshine-labs/rag-from-scratch">
    <img src="https://img.shields.io/badge/Star-this%20repo-yellow?style=for-the-badge" />
  </a>
</p>

---

<p align="center">
  Made with care by <a href="https://pyshine.com">pyshine.com</a>
</p>
