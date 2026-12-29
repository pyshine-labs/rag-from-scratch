"""
Comprehensive tests for rag-from-scratch.

Run: python tests/test_rag.py
"""

import sys
import os
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.framework import test, run, assert_equal, assert_true, assert_false, assert_in, assert_raises
from rag import (
    fixed_size, by_sentence, by_word, by_paragraph, recursive, markdown,
    split_sentences, chunk_document, Chunk,
    tokenize, BagOfWords, TFIDF, HashingEmbed,
    dot_product, cosine_similarity, euclidean_distance, euclidean_similarity,
    Document, VectorStore, SearchResult,
    Retriever, TopKRetriever, ThresholdRetriever,
    MMRRetriever, MultiQueryRetriever, MockEmbedder,
    ContextBuilder, Reranker, RAGPipeline, create_rag,
)


# ===========================================================================
# Chunking Tests
# ===========================================================================

@test
def test_fixed_size_basic():
    chunks = fixed_size("Hello World!", chunk_size=5, overlap=0)
    assert_equal(len(chunks), 3)
    assert_equal(chunks[0], "Hello")


@test
def test_fixed_size_overlap():
    chunks = fixed_size("abcdefghij", chunk_size=4, overlap=2)
    assert_equal(chunks[0], "abcd")
    assert_equal(chunks[1], "cdef")
    assert_equal(chunks[-1], "ghij")


@test
def test_fixed_size_empty():
    assert_equal(fixed_size("", chunk_size=10), [])


@test
def test_fixed_size_chunk_larger_than_text():
    assert_equal(fixed_size("hi", chunk_size=100), ["hi"])


@test
def test_fixed_size_invalid_chunk_size():
    assert_equal(fixed_size("hello", chunk_size=0), [])


@test
def test_split_sentences_basic():
    sentences = split_sentences("Hello world. How are you? I am fine!")
    assert_equal(len(sentences), 3)
    assert_equal(sentences[0], "Hello world.")


@test
def test_split_sentences_single():
    assert_equal(split_sentences("Just one sentence."), ["Just one sentence."])


@test
def test_split_sentences_empty():
    assert_equal(split_sentences(""), [])


@test
def test_by_sentence_basic():
    chunks = by_sentence("A. B. C.", max_chunk_size=10)
    assert_true(len(chunks) >= 1)


@test
def test_by_sentence_grouping():
    text = "Short one. Short two. Short three."
    chunks = by_sentence(text, max_chunk_size=100)
    assert_equal(len(chunks), 1)
    assert_in("Short one", chunks[0])


@test
def test_by_word_basic():
    chunks = by_word("one two three four five", words_per_chunk=2)
    assert_equal(len(chunks), 3)
    assert_equal(chunks[0], "one two")
    assert_equal(chunks[2], "five")


@test
def test_by_word_overlap():
    chunks = by_word("one two three four", words_per_chunk=2, overlap_words=1)
    assert_equal(chunks[0], "one two")
    assert_equal(chunks[1], "two three")
    assert_equal(chunks[2], "three four")


@test
def test_by_word_empty():
    assert_equal(by_word("", words_per_chunk=5), [])


@test
def test_by_paragraph_basic():
    text = "Para 1\n\nPara 2\n\nPara 3"
    chunks = by_paragraph(text, max_chunk_size=10)
    assert_equal(len(chunks), 3)
    assert_equal(chunks[0], "Para 1")


@test
def test_by_paragraph_merging():
    text = "A\n\nB\n\nC"
    chunks = by_paragraph(text, max_chunk_size=100)
    assert_equal(len(chunks), 1)


@test
def test_recursive_basic():
    text = "A\nB\nC\nD"
    chunks = recursive(text, chunk_size=5, separators=["\n", " "])
    assert_true(len(chunks) >= 1)


@test
def test_recursive_short_text():
    assert_equal(recursive("hi", chunk_size=100), ["hi"])


@test
def test_recursive_long_text():
    text = "word " * 100
    chunks = recursive(text, chunk_size=50, overlap=10)
    assert_true(len(chunks) > 1)


@test
def test_markdown_basic():
    md = "# Title\n\nIntro\n\n## Section 1\n\nContent 1\n\n## Section 2\n\nContent 2"
    chunks = markdown(md)
    assert_true(len(chunks) >= 2)


@test
def test_markdown_no_headers():
    chunks = markdown("Just plain text\n\nwith paragraphs")
    assert_true(len(chunks) >= 1)


@test
def test_chunk_document_recursive():
    chunks = chunk_document("Hello world. Goodbye.", strategy="recursive", chunk_size=100)
    assert_true(len(chunks) >= 1)


@test
def test_chunk_document_fixed():
    chunks = chunk_document("Hello World!", strategy="fixed", chunk_size=5)
    assert_true(len(chunks) >= 1)


@test
def test_chunk_document_sentence():
    chunks = chunk_document("A. B. C.", strategy="sentence", chunk_size=100)
    assert_true(len(chunks) >= 1)


@test
def test_chunk_document_word():
    chunks = chunk_document("one two three", strategy="word", chunk_size=2)
    assert_true(len(chunks) >= 1)


@test
def test_chunk_document_invalid_strategy():
    assert_raises(ValueError, chunk_document, "text", strategy="invalid")


@test
def test_chunk_metadata():
    chunks = chunk_document("Hello. World.", strategy="sentence", source="test.txt")
    assert_equal(chunks[0].source, "test.txt")
    assert_equal(chunks[0].index, 0)


@test
def test_chunk_repr():
    c = Chunk("Hello world", index=0)
    assert_in("Chunk", repr(c))


@test
def test_chunk_len():
    c = Chunk("Hello", index=0)
    assert_equal(len(c), 5)


@test
def test_chunk_equality():
    c1 = Chunk("Hello", index=0)
    c2 = Chunk("Hello", index=0)
    assert_true(c1 == c2)


# ===========================================================================
# Embeddings Tests
# ===========================================================================

@test
def test_tokenize_basic():
    tokens = tokenize("Hello, World! 123")
    assert_equal(tokens, ["hello", "world", "123"])


@test
def test_tokenize_empty():
    assert_equal(tokenize(""), [])


@test
def test_tokenize_no_lowercase():
    tokens = tokenize("Hello World", lowercase=False)
    assert_equal(tokens, ["Hello", "World"])


@test
def test_bow_fit():
    bow = BagOfWords()
    bow.fit(["the cat sat", "the dog ran"])
    assert_true(bow.vocabulary_size > 0)
    assert_in("cat", bow.vocab_)


@test
def test_bow_transform():
    bow = BagOfWords()
    bow.fit(["the cat sat"])
    vec = bow.transform_one("the cat")
    assert_equal(len(vec), bow.vocabulary_size)
    assert_equal(vec[bow.vocab_["the"]], 1)
    assert_equal(vec[bow.vocab_["cat"]], 1)


@test
def test_bow_counts():
    bow = BagOfWords()
    bow.fit(["cat cat dog"])
    vec = bow.transform_one("cat cat cat")
    assert_equal(vec[bow.vocab_["cat"]], 3)


@test
def test_bow_fit_transform():
    bow = BagOfWords()
    vecs = bow.fit_transform(["cat", "dog"])
    assert_equal(len(vecs), 2)


@test
def test_bow_unknown_words():
    bow = BagOfWords()
    bow.fit(["cat"])
    vec = bow.transform_one("cat unknown")
    assert_equal(vec[bow.vocab_["cat"]], 1)


@test
def test_tfidf_fit():
    tfidf = TFIDF()
    tfidf.fit(["the cat sat", "the dog ran"])
    assert_true(tfidf.vocabulary_size > 0)
    assert_in("cat", tfidf.idf_)


@test
def test_tfidf_transform():
    tfidf = TFIDF()
    tfidf.fit(["cat sat", "dog ran"])
    vec = tfidf.transform_one("cat ran")
    assert_equal(len(vec), tfidf.vocabulary_size)


@test
def test_tfidf_normalized():
    import math
    tfidf = TFIDF()
    tfidf.fit(["cat sat", "dog ran"])
    vec = tfidf.transform_one("cat ran")
    norm = math.sqrt(sum(v * v for v in vec))
    assert_true(abs(norm - 1.0) < 0.01 or norm == 0.0)


@test
def test_tfidf_fit_transform():
    tfidf = TFIDF()
    vecs = tfidf.fit_transform(["cat", "dog"])
    assert_equal(len(vecs), 2)


@test
def test_tfidf_common_words_lower_idf():
    tfidf = TFIDF()
    docs = ["the cat", "the dog", "the bird"]
    tfidf.fit(docs)
    # "the" appears in all docs → lower IDF
    assert_true(tfidf.idf_["the"] < tfidf.idf_["cat"])


@test
def test_hashing_embed_basic():
    he = HashingEmbed(n_features=16)
    vec = he.transform_one("hello world")
    assert_equal(len(vec), 16)


def test_euclidean_distance_same_dimensions():
    assert euclidean_distance([0, 0], [3, 4]) == 5.0


def test_euclidean_distance_different_dimensions():
    with pytest.raises(ValueError):
        euclidean_distance([1, 2, 3], [4, 5])


def test_euclidean_distance_empty_vectors():
    assert euclidean_distance([], []) == 0.0


def test_euclidean_similarity_dimension_mismatch():
    with pytest.raises(ValueError):
        euclidean_similarity([1, 2], [1, 2, 3])



@test
def test_hashing_embed_deterministic():
    he = HashingEmbed(n_features=16)
    vec1 = he.transform_one("hello world")
    vec2 = he.transform_one("hello world")
    assert_equal(vec1, vec2)


@test
def test_hashing_embed_normalized():
    import math
    he = HashingEmbed(n_features=16)
    vec = he.transform_one("hello world hello")
    norm = math.sqrt(sum(v * v for v in vec))
    assert_true(abs(norm - 1.0) < 0.01 or norm == 0.0)


@test
def test_hashing_embed_signed():
    he = HashingEmbed(n_features=16, signed=True)
    vec = he.transform_one("hello world")
    assert_equal(len(vec), 16)


@test
def test_hashing_embed_repeat_words():
    he = HashingEmbed(n_features=32)
    vec = he.transform_one("hello hello hello")
    # Only one unique token, so only one dimension is non-zero
    non_zero = sum(1 for v in vec if v != 0)
    assert_true(non_zero <= 1)


@test
def test_dot_product():
    assert_equal(dot_product([1, 2, 3], [4, 5, 6]), 32)


@test
def test_dot_product_mismatched():
    assert_raises(ValueError, dot_product, [1, 2], [1, 2, 3])


@test
def test_cosine_similarity_identical():
    assert_true(abs(cosine_similarity([1, 0, 0], [1, 0, 0]) - 1.0) < 0.001)


@test
def test_cosine_similarity_orthogonal():
    assert_equal(cosine_similarity([1, 0], [0, 1]), 0.0)


@test
def test_cosine_similarity_opposite():
    assert_true(abs(cosine_similarity([1, 0], [-1, 0]) - (-1.0)) < 0.001)


@test
def test_cosine_similarity_zero_vector():
    assert_equal(cosine_similarity([0, 0], [1, 1]), 0.0)


@test
def test_euclidean_distance():
    assert_equal(euclidean_distance([0, 0], [3, 4]), 5.0)


@test
def test_euclidean_similarity_identical():
    assert_equal(euclidean_similarity([1, 2], [1, 2]), 1.0)


@test
def test_euclidean_similarity_different():
    sim = euclidean_similarity([0, 0], [0, 1])
    assert_true(0 < sim < 1)


# ===========================================================================
# VectorStore Tests
# ===========================================================================

@test
def test_document_creation():
    doc = Document("hello", metadata={"src": "test"})
    assert_equal(doc.text, "hello")
    assert_equal(doc.metadata["src"], "test")


@test
def test_document_default_metadata():
    doc = Document("hello")
    assert_equal(doc.metadata, {})


@test
def test_document_repr():
    doc = Document("hello world")
    assert_in("Document", repr(doc))


@test
def test_vectorstore_add():
    store = VectorStore()
    idx = store.add(Document("test", embedding=[1, 0]))
    assert_equal(idx, 0)
    assert_equal(store.count(), 1)


@test
def test_vectorstore_add_many():
    store = VectorStore()
    docs = [Document("a", embedding=[1, 0]), Document("b", embedding=[0, 1])]
    indices = store.add_many(docs)
    assert_equal(len(indices), 2)
    assert_equal(store.count(), 2)


@test
def test_vectorstore_add_texts():
    store = VectorStore()
    store.add_texts(["a", "b"], [[1, 0], [0, 1]])
    assert_equal(store.count(), 2)


@test
def test_vectorstore_add_no_embedding():
    store = VectorStore()
    assert_raises(ValueError, store.add, Document("no embedding"))


@test
def test_vectorstore_search():
    store = VectorStore()
    store.add(Document("cat", embedding=[1, 0]))
    store.add(Document("dog", embedding=[0, 1]))
    results = store.search([1, 0], k=1)
    assert_equal(len(results), 1)
    assert_equal(results[0].document.text, "cat")


@test
def test_vectorstore_search_top_k():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0.9, 0.1]))
    store.add(Document("c", embedding=[0, 1]))
    results = store.search([1, 0], k=2)
    assert_equal(len(results), 2)


@test
def test_vectorstore_search_rank():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0, 1]))
    results = store.search([1, 0], k=2)
    assert_equal(results[0].rank, 1)
    assert_equal(results[1].rank, 2)


@test
def test_vectorstore_search_score_ordering():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0.5, 0.5]))
    results = store.search([1, 0], k=2)
    assert_true(results[0].score >= results[1].score)


@test
def test_vectorstore_search_empty():
    store = VectorStore()
    assert_equal(store.search([1, 0], k=5), [])


@test
def test_vectorstore_search_with_filter():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0], metadata={"keep": True}))
    store.add(Document("b", embedding=[1, 0], metadata={"keep": False}))
    results = store.search([1, 0], k=5, filter_fn=lambda d: d.metadata.get("keep"))
    assert_equal(len(results), 1)
    assert_equal(results[0].document.text, "a")


@test
def test_vectorstore_search_threshold():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0, 1]))
    results = store.search_with_threshold([1, 0], k=5, min_score=0.9)
    assert_equal(len(results), 1)


@test
def test_vectorstore_get():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    assert_equal(store.get(0).text, "a")


@test
def test_vectorstore_get_by_id():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0], id="doc1"))
    doc = store.get_by_id("doc1")
    assert_true(doc is not None)
    assert_equal(doc.text, "a")


@test
def test_vectorstore_get_by_id_not_found():
    store = VectorStore()
    assert_true(store.get_by_id("nope") is None)


@test
def test_vectorstore_where():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0], metadata={"type": "x"}))
    store.add(Document("b", embedding=[0, 1], metadata={"type": "y"}))
    filtered = store.where(lambda d: d.metadata["type"] == "x")
    assert_equal(len(filtered), 1)
    assert_equal(filtered[0].text, "a")


@test
def test_vectorstore_clear():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.clear()
    assert_equal(store.count(), 0)


@test
def test_vectorstore_len():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    assert_equal(len(store), 1)


@test
def test_vectorstore_iter():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0, 1]))
    docs = list(store)
    assert_equal(len(docs), 2)


@test
def test_vectorstore_dot_metric():
    store = VectorStore(similarity_metric="dot")
    store.add(Document("a", embedding=[2, 0]))
    results = store.search([3, 0], k=1)
    assert_equal(results[0].score, 6)


@test
def test_vectorstore_euclidean_metric():
    store = VectorStore(similarity_metric="euclidean")
    store.add(Document("a", embedding=[1, 0]))
    results = store.search([1, 0], k=1)
    assert_true(results[0].score > 0.99)


@test
def test_vectorstore_invalid_metric():
    store = VectorStore(similarity_metric="bogus")
    store.add(Document("a", embedding=[1, 0]))
    assert_raises(ValueError, store.search, [1, 0])


@test
def test_search_result_properties():
    doc = Document("text", metadata={"src": "test"})
    r = SearchResult(doc, score=0.95, rank=1)
    assert_equal(r.text, "text")
    assert_equal(r.metadata["src"], "test")


# ===========================================================================
# Retriever Tests
# ===========================================================================

@test
def test_topk_retriever():
    store = VectorStore()
    store.add(Document("cat sat here", embedding=[1, 0]))
    store.add(Document("dog ran there", embedding=[0, 1]))
    emb = MockEmbedder({"cat": [1, 0], "dog": [0, 1]})
    retriever = TopKRetriever(store, emb, k=1)
    results = retriever.retrieve("cat")
    assert_equal(len(results), 1)
    assert_equal(results[0].document.text, "cat sat here")


@test
def test_topk_retriever_custom_k():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0, 1]))
    emb = MockEmbedder({"query": [1, 0]})
    retriever = TopKRetriever(store, emb, k=1)
    results = retriever.retrieve("query", k=2)
    assert_equal(len(results), 2)


@test
def test_threshold_retriever():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    store.add(Document("b", embedding=[0, 1]))
    emb = MockEmbedder({"query": [1, 0]})
    retriever = ThresholdRetriever(store, emb, min_score=0.99, k=10)
    results = retriever.retrieve("query")
    assert_equal(len(results), 1)
    assert_equal(results[0].document.text, "a")


@test
def test_threshold_retriever_no_results():
    store = VectorStore()
    store.add(Document("a", embedding=[0, 1]))
    emb = MockEmbedder({"query": [1, 0]})
    retriever = ThresholdRetriever(store, emb, min_score=0.99, k=10)
    results = retriever.retrieve("query")
    assert_equal(len(results), 0)


@test
def test_mmr_retriever_basic():
    store = VectorStore()
    store.add(Document("doc1", embedding=[1, 0, 0]))
    store.add(Document("doc2", embedding=[0.99, 0.01, 0]))
    store.add(Document("doc3", embedding=[0, 1, 0]))
    emb = MockEmbedder({"query": [1, 0, 0]})
    retriever = MMRRetriever(store, emb, lambda_mmr=0.5, k=2)
    results = retriever.retrieve("query")
    assert_equal(len(results), 2)


@test
def test_mmr_diversity():
    store = VectorStore()
    store.add(Document("dup1", embedding=[1, 0]))
    store.add(Document("dup2", embedding=[1, 0]))
    store.add(Document("diff", embedding=[0, 1]))
    emb = MockEmbedder({"query": [1, 0]})
    retriever = MMRRetriever(store, emb, lambda_mmr=0.0, k=2)
    # lambda=0 means pure diversity → should pick dup1 and diff
    results = retriever.retrieve("query")
    texts = [r.document.text for r in results]
    assert_in("diff", texts)


@test
def test_multi_query_retriever():
    store = VectorStore()
    store.add(Document("cat", embedding=[1, 0]))
    store.add(Document("dog", embedding=[0, 1]))
    emb = MockEmbedder({"cat": [1, 0], "cat animal": [1, 0], "dog": [0, 1]})
    def expander(q): return [q, q + " animal"]
    retriever = MultiQueryRetriever(store, emb, expander, k=2)
    results = retriever.retrieve("cat")
    assert_true(len(results) >= 1)


@test
def test_multi_query_dedup():
    store = VectorStore()
    store.add(Document("cat", embedding=[1, 0], id="cat"))
    emb = MockEmbedder({"cat": [1, 0], "cat pet": [1, 0]})
    def expander(q): return [q, q + " pet"]
    retriever = MultiQueryRetriever(store, emb, expander, k=5)
    results = retriever.retrieve("cat")
    # Should deduplicate to 1
    assert_equal(len(results), 1)


@test
def test_retriever_call():
    store = VectorStore()
    store.add(Document("a", embedding=[1, 0]))
    emb = MockEmbedder({"query": [1, 0]})
    retriever = TopKRetriever(store, emb, k=1)
    results = retriever("query")
    assert_equal(len(results), 1)


@test
def test_mock_embedder_set():
    emb = MockEmbedder()
    emb.set("hello", [1, 2, 3])
    assert_equal(emb.transform_one("hello"), [1, 2, 3])


@test
def test_mock_embedder_default():
    emb = MockEmbedder()
    vec = emb.transform_one("anything")
    assert_equal(len(vec), 3)


# ===========================================================================
# Pipeline Tests
# ===========================================================================

@test
def test_context_builder_basic():
    results = [SearchResult(Document("Fact 1"), 0.9), SearchResult(Document("Fact 2"), 0.8)]
    builder = ContextBuilder()
    ctx = builder.build(results, "What?")
    assert_in("Fact 1", ctx)
    assert_in("Fact 2", ctx)
    assert_in("What?", ctx)


@test
def test_context_builder_max_chars():
    long_text = "x" * 200
    results = [
        SearchResult(Document(long_text), 0.9),
        SearchResult(Document(long_text), 0.8),
    ]
    builder = ContextBuilder(max_context_chars=250)
    ctx = builder.build(results, "?")
    assert_true(len(ctx) < 500)


@test
def test_context_builder_scores():
    results = [SearchResult(Document("Fact"), 0.95)]
    builder = ContextBuilder(include_scores=True)
    ctx = builder.build(results, "?")
    assert_in("0.950", ctx)


@test
def test_context_builder_custom_template():
    results = [SearchResult(Document("Ctx"), 0.9)]
    builder = ContextBuilder(template="Context: {context}\nQ: {question}")
    ctx = builder.build(results, "Why?")
    assert_in("Context:", ctx)
    assert_in("Q: Why?", ctx)


@test
def test_reranker_basic():
    results = [
        SearchResult(Document("short"), 0.5),
        SearchResult(Document("longer text here"), 0.4),
    ]
    reranker = Reranker(lambda doc, q: len(doc.text))
    reranked = reranker.rerank(results, "query")
    assert_equal(reranked[0].document.text, "longer text here")


@test
def test_rag_pipeline_creation():
    store = VectorStore()
    emb = HashingEmbed(16)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return "Answer"
    rag = RAGPipeline(retriever, llm)
    assert_true(rag.retriever is retriever)


@test
def test_rag_pipeline_ingest():
    store = VectorStore()
    emb = HashingEmbed(16)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return "Answer"
    rag = RAGPipeline(retriever, llm)
    n = rag.ingest(["Hello world.", "Goodbye world."])
    assert_true(n > 0)
    assert_equal(store.count(), n)


@test
def test_rag_pipeline_query():
    store = VectorStore()
    emb = HashingEmbed(32)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return f"Answer based on context"
    rag = RAGPipeline(retriever, llm)
    rag.ingest(["Paris is in France.", "France is in Europe."])
    answer = rag.query("Where is Paris?")
    assert_equal(answer, "Answer based on context")


@test
def test_rag_pipeline_query_with_sources():
    store = VectorStore()
    emb = HashingEmbed(32)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return "Answer"
    rag = RAGPipeline(retriever, llm)
    rag.ingest(["Paris is in France.", "France is in Europe."])
    result = rag.query_with_sources("Where is Paris?")
    assert_in("answer", result)
    assert_in("sources", result)
    assert_in("question", result)
    assert_equal(result["question"], "Where is Paris?")
    assert_true(len(result["sources"]) > 0)


@test
def test_rag_pipeline_retrieve():
    store = VectorStore()
    emb = HashingEmbed(32)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return "Answer"
    rag = RAGPipeline(retriever, llm)
    rag.ingest(["Paris is in France."])
    results = rag.retrieve("Paris")
    assert_true(len(results) > 0)


@test
def test_rag_pipeline_augment():
    store = VectorStore()
    emb = HashingEmbed(32)
    retriever = TopKRetriever(store, emb, k=2)
    def llm(prompt): return "Answer"
    rag = RAGPipeline(retriever, llm)
    rag.ingest(["Paris is in France."])
    results = rag.retrieve("Paris")
    prompt = rag.augment("Where?", results)
    assert_true(len(prompt) > 0)


@test
def test_rag_pipeline_with_reranker():
    store = VectorStore()
    emb = HashingEmbed(32)
    retriever = TopKRetriever(store, emb, k=5)
    def llm(prompt): return "Answer"
    reranker = Reranker(lambda doc, q: len(doc.text))
    rag = RAGPipeline(retriever, llm, reranker=reranker)
    rag.ingest(["a", "bb", "ccc"])
    results = rag.retrieve("query")
    # Reranker sorts by text length → longest first
    assert_equal(results[0].document.text, "ccc")


@test
def test_create_rag():
    def llm(prompt): return "I don't know"
    rag = create_rag(
        ["doc1", "doc2"],
        llm,
        embedder=HashingEmbed(32),
        chunk_size=100,
    )
    assert_true(isinstance(rag, RAGPipeline))
    answer = rag.query("anything")
    assert_equal(answer, "I don't know")


@test
def test_create_rag_default_embedder():
    def llm(prompt): return "Answer"
    rag = create_rag(["doc1"], llm, chunk_size=100)
    answer = rag.query("anything")
    assert_equal(answer, "Answer")


# ===========================================================================
# Integration / End-to-End Tests
# ===========================================================================

@test
def test_e2e_tfidf_rag():
    """End-to-end: TF-IDF embeddings + RAG pipeline."""
    docs = [
        "Python is a programming language.",
        "Cats are popular pets.",
        "The Eiffel Tower is in Paris.",
        "Machine learning uses algorithms.",
    ]

    # Build TF-IDF
    tfidf = TFIDF()
    tfidf.fit(docs)

    # Create store
    store = VectorStore()
    for doc in docs:
        emb = tfidf.transform_one(doc)
        store.add(Document(doc, embedding=emb))

    # Query
    retriever = TopKRetriever(store, tfidf, k=2)
    results = retriever.retrieve("What is Python?")
    assert_true(len(results) > 0)
    assert_equal(results[0].document.text, "Python is a programming language.")


@test
def test_e2e_full_rag():
    """End-to-end RAG with real chunking and generation."""
    documents = [
        "The capital of France is Paris. Paris is known for the Eiffel Tower.",
        "Tokyo is the capital of Japan. Japan is an island nation in East Asia.",
    ]

    def llm(prompt: str) -> str:
        if "Paris" in prompt:
            return "Paris is the capital of France."
        elif "Tokyo" in prompt:
            return "Tokyo is the capital of Japan."
        return "I don't know."

    rag = create_rag(documents, llm, embedder=TFIDF(), chunk_size=200)
    answer = rag.query("What is the capital of France?")
    assert_in("Paris", answer)


@test
def test_e2e_with_chunking():
    """Verify chunking produces retrievable chunks."""
    long_text = "Python is great. " * 50
    chunks = chunk_document(long_text, strategy="recursive", chunk_size=100)
    assert_true(len(chunks) > 1)

    # All chunks should be non-empty
    for c in chunks:
        assert_true(len(c.text) > 0)


@test
def test_e2e_mmr_diversity():
    """MMR should return diverse results."""
    store = VectorStore()
    # Three very similar docs + one different
    store.add(Document("cat animal", embedding=[1, 0, 0]))
    store.add(Document("cat pet", embedding=[0.99, 0.01, 0]))
    store.add(Document("cat feline", embedding=[0.98, 0.02, 0]))
    store.add(Document("dog animal", embedding=[0, 1, 0]))

    emb = MockEmbedder({"query": [1, 0, 0]})
    retriever = MMRRetriever(store, emb, lambda_mmr=0.3, k=2)
    results = retriever.retrieve("query")

    texts = [r.document.text for r in results]
    # With low lambda (high diversity), "dog animal" should be included
    assert_in("dog animal", texts)


if __name__ == "__main__":
    run()
