#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <vector>

#include "rag/bm25.h"
#include "rag/chunker.h"
#include "rag/embeddings.h"
#include "rag/vector_client.h"
#include "rag/retriever.h"

#include <cstdio>
#include <filesystem>
#include <fstream>

using namespace serius;
using namespace serius::rag;

TEST(Embeddings, NormalizeEmbedding)
{
    std::vector<float> embedding = {1.0f, 2.0f, 3.0f};
    normalize_embedding(embedding);

    float norm = l2_norm(embedding);
    EXPECT_NEAR(norm, 1.0f, 1e-5f);
}

TEST(Embeddings, L2Norm)
{
    std::vector<float> vec = {3.0f, 4.0f};
    float norm = l2_norm(vec);
    EXPECT_NEAR(norm, 5.0f, 1e-5f);
}

TEST(Embeddings, CosineSimilarity)
{
    std::vector<float> a = {1.0f, 0.0f};
    std::vector<float> b = {0.0f, 1.0f};
    std::vector<float> c = {1.0f, 0.0f};

    float sim_ab = cosine_similarity(a, b);
    float sim_ac = cosine_similarity(a, c);

    EXPECT_NEAR(sim_ab, 0.0f, 1e-5f);
    EXPECT_NEAR(sim_ac, 1.0f, 1e-5f);
}

TEST(Embeddings, ComputeEmbedding)
{
    std::string text = "test text";
    std::vector<float> embedding = compute_embedding(text, 128);

    EXPECT_EQ(embedding.size(), 128);

    // Should be normalized
    float norm = l2_norm(embedding);
    EXPECT_NEAR(norm, 1.0f, 1e-5f);
}

TEST(Embeddings, SimilarTexts)
{
    std::string text1 = "hello world";
    std::string text2 = "hello world";
    std::string text3 = "completely different";

    auto emb1 = compute_embedding(text1, 128);
    auto emb2 = compute_embedding(text2, 128);
    auto emb3 = compute_embedding(text3, 128);

    float sim_12 = cosine_similarity(emb1, emb2);
    float sim_13 = cosine_similarity(emb1, emb3);

    // Same text produces the IDENTICAL embedding (deterministic hash) →
    // cosine similarity must be 1.0 within fp error, not merely ">0.9".
    EXPECT_NEAR(sim_12, 1.0f, 1e-5f);

    // Different text should have lower similarity
    EXPECT_LT(sim_13, sim_12);
}

TEST(VectorDBClient, UpsertAndSearch)
{
    VectorDBClient::Config cfg;
    cfg.use_local = true;
    cfg.dimension = 128;
    VectorDBClient client(cfg);

    std::vector<float> emb1(128, 1.0f);
    std::vector<float> emb2(128, 2.0f);

    client.upsert("doc1", emb1, "Document 1 text");
    client.upsert("doc2", emb2, "Document 2 text");

    EXPECT_EQ(client.size(), 2);

    std::vector<float> query(128, 1.0f);
    auto results = client.search(query, 2, 0.5f);

    // emb1 (all 1.0) and emb2 (all 2.0) are the SAME direction: both cosine
    // similarities are exactly 1.0, so both must be returned with score ~1.
    ASSERT_EQ(results.size(), 2u);
    std::vector<std::string> ids;
    for (const auto &r : results) {
        EXPECT_NEAR(r.score, 1.0f, 1e-5f) << "id=" << r.id;
        ids.push_back(r.id);
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<std::string>{"doc1", "doc2"}));
}

TEST(VectorDBClient, GetDocument)
{
    VectorDBClient::Config cfg;
    cfg.use_local = true;
    cfg.dimension = 64;
    VectorDBClient client(cfg);

    std::vector<float> emb(64, 1.0f);
    client.upsert("doc1", emb, "Test document");

    auto doc = client.get("doc1");
    EXPECT_EQ(doc.id, "doc1");
    EXPECT_EQ(doc.text, "Test document");
}

TEST(VectorDBClient, RemoveDocument)
{
    VectorDBClient::Config cfg;
    cfg.use_local = true;
    cfg.dimension = 64;
    VectorDBClient client(cfg);

    std::vector<float> emb(64, 1.0f);
    client.upsert("doc1", emb, "Test document");

    EXPECT_EQ(client.size(), 1);

    client.remove("doc1");
    EXPECT_EQ(client.size(), 0);

    auto doc = client.get("doc1");
    EXPECT_EQ(doc.id, "");
}

TEST(VectorDBClient, Clear)
{
    VectorDBClient::Config cfg;
    cfg.use_local = true;
    cfg.dimension = 64;
    VectorDBClient client(cfg);

    std::vector<float> emb(64, 1.0f);
    client.upsert("doc1", emb, "Doc 1");
    client.upsert("doc2", emb, "Doc 2");

    EXPECT_EQ(client.size(), 2);

    client.clear();
    EXPECT_EQ(client.size(), 0);
}

TEST(RAGRetriever, AddDocument)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 128;
    RAGRetriever retriever(cfg);

    retriever.add_document("doc1", "This is a test document");

    EXPECT_EQ(retriever.get_vector_db().size(), 1);
}

TEST(RAGRetriever, RetrieveAndBuildPrompt)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 128;
    cfg.top_k = 2;
    cfg.similarity_threshold = 0.0f;  // Include all
    RAGRetriever retriever(cfg);

    retriever.add_document("doc1", "Paris is the capital of France");
    retriever.add_document("doc2", "London is the capital of UK");

    std::string query = "What is the capital of France?";
    std::string prompt = retriever.retrieve(query);

    EXPECT_TRUE(prompt.find("[SYSTEM]") != std::string::npos);
    EXPECT_TRUE(prompt.find("[DOCUMENTI]") != std::string::npos);
    EXPECT_TRUE(prompt.find("[DOMANDA]") != std::string::npos);
    EXPECT_TRUE(prompt.find(query) != std::string::npos);
}

TEST(RAGRetriever, Clear)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 128;
    RAGRetriever retriever(cfg);

    retriever.add_document("doc1", "Test document");
    EXPECT_EQ(retriever.get_vector_db().size(), 1);

    retriever.clear();
    EXPECT_EQ(retriever.get_vector_db().size(), 0);
}

TEST(RAGRetriever, CustomEmbedderIsUsed)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 8;
    cfg.similarity_threshold = 0.0f;
    RAGRetriever retriever(cfg);
    EXPECT_FALSE(retriever.has_custom_embedder());

    int calls = 0;
    retriever.set_embedder([&calls](const std::string &text) {
        ++calls;
        // Deterministic "semantic" embedding: bag-of-chars hashed into 8 dims.
        std::vector<float> v(8, 0.0f);
        for (char c : text) { v[static_cast<size_t>(c) % 8] += 1.0f; }
        return v;
    });
    EXPECT_TRUE(retriever.has_custom_embedder());

    retriever.add_document("doc1", "hello world");
    retriever.add_document("doc2", "goodbye moon");
    // add_document + retrieve => at least 3 embedder calls (2 docs + query)
    EXPECT_GE(calls, 2);

    std::string prompt = retriever.retrieve("hello there");
    EXPECT_TRUE(prompt.find("[DOMANDA]") != std::string::npos);
    EXPECT_GE(calls, 3);
}

TEST(RAGRetriever, MismatchedEmbedderFallsBackToHash)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 16;
    RAGRetriever retriever(cfg);

    // Embedder returns the wrong dimension: retriever must not corrupt the
    // vector DB — it falls back to the hash embedder of matching size.
    retriever.set_embedder([](const std::string &) {
        return std::vector<float>(7, 1.0f);
    });

    retriever.add_document("doc1", "test document");
    EXPECT_EQ(retriever.get_vector_db().size(), 1);

    // Retrieval must not crash and must produce a prompt.
    std::string prompt = retriever.retrieve("test query");
    EXPECT_TRUE(prompt.find("[DOMANDA]") != std::string::npos);
}

// ---------- TextChunker ----------

TEST(TextChunker, EmptyAndShortText)
{
    TextChunker chunker;
    EXPECT_TRUE(chunker.split("").empty());
    EXPECT_TRUE(chunker.split("   \n  ").empty());

    auto chunks = chunker.split("short text");
    ASSERT_EQ(chunks.size(), 1u);
    EXPECT_EQ(chunks[0].text, "short text");
}

TEST(TextChunker, SplitsLongText)
{
    TextChunker::Config cfg;
    cfg.chunk_size = 100;
    cfg.overlap = 10;
    TextChunker chunker(cfg);

    // 10 paragraphs of ~60 chars each -> must produce multiple chunks.
    std::string text;
    for (int i = 0; i < 10; ++i) {
        text += "Paragraph number " + std::to_string(i) +
                " with some reasonably long content to fill space.\n\n";
    }

    auto chunks = chunker.split(text);
    EXPECT_GT(chunks.size(), 1u);
    for (const auto& c : chunks) {
        EXPECT_LE(c.text.size(), cfg.chunk_size + cfg.overlap + 60)
            << "chunk unexpectedly large: " << c.text.size();
        EXPECT_FALSE(c.text.empty());
    }
}

TEST(TextChunker, RespectsParagraphBoundaries)
{
    TextChunker::Config cfg;
    cfg.chunk_size = 200;
    cfg.overlap = 0;
    TextChunker chunker(cfg);

    // Two paragraphs that each fit: prefer keeping them whole.
    std::string p1 = "First paragraph. It has a couple of sentences inside it.";
    std::string p2 = "Second paragraph. Also short and sweet.";
    auto chunks = chunker.split(p1 + "\n\n" + p2);
    ASSERT_EQ(chunks.size(), 1u);
    EXPECT_NE(chunks[0].text.find("First paragraph"), std::string::npos);
    EXPECT_NE(chunks[0].text.find("Second paragraph"), std::string::npos);
}

TEST(TextChunker, EstimateTokens)
{
    EXPECT_EQ(TextChunker::estimate_tokens(""), 0u);
    EXPECT_EQ(TextChunker::estimate_tokens("abcd"), 1u);
    EXPECT_EQ(TextChunker::estimate_tokens(std::string(400, 'x')), 100u);
}

// ---------- Bm25Index ----------

TEST(Bm25Index, RanksRelevantDocument)
{
    Bm25Index idx;
    idx.add("a", "the quick brown fox jumps over the lazy dog");
    idx.add("b", "quantum chromodynamics lattice gauge theory");
    idx.add("c", "foxes and dogs are popular pets");

    auto res = idx.search("fox dog");
    ASSERT_FALSE(res.empty());
    EXPECT_EQ(res[0].first, "a");
}

TEST(Bm25Index, RemoveAndPrefix)
{
    Bm25Index idx;
    idx.add("doc1#0", "alpha beta gamma");
    idx.add("doc1#1", "delta epsilon");
    idx.add("doc2#0", "alpha alpha alpha");
    EXPECT_EQ(idx.size(), 3u);

    EXPECT_EQ(idx.remove_prefix("doc1#"), 2u);
    EXPECT_EQ(idx.size(), 1u);
    EXPECT_TRUE(idx.search("alpha").size() == 1u);

    idx.clear();
    EXPECT_EQ(idx.size(), 0u);
}

// ---------- VectorDBClient persistence ----------

TEST(VectorDBClient, SaveLoadRoundTrip)
{
    const std::string path = "test_rag_index.bin";
    std::remove(path.c_str());

    {
        VectorDBClient::Config cfg;
        cfg.dimension = 16;
        VectorDBClient client(cfg);
        client.upsert("d1", std::vector<float>(16, 0.5f), "hello world",
                      json{{"doc_id", "d1"}});
        client.upsert("d2", std::vector<float>(16, 0.25f), "other text");
        ASSERT_TRUE(client.save(path));
    }

    VectorDBClient::Config cfg2;
    cfg2.dimension = 16;
    VectorDBClient loaded(cfg2);
    ASSERT_TRUE(loaded.load(path));
    EXPECT_EQ(loaded.size(), 2u);
    EXPECT_NE(loaded.get("d1").id.compare(""), 0);
    EXPECT_EQ(loaded.get("d1").text, "hello world");
    EXPECT_EQ(loaded.get("d1").metadata["doc_id"], "d1");
    EXPECT_EQ(loaded.get("d2").text, "other text");

    // Search still works after load.
    auto results = loaded.search(std::vector<float>(16, 0.5f), 5, 0.0f);
    EXPECT_FALSE(results.empty());

    std::remove(path.c_str());
    std::remove((path + ".tmp").c_str());
}

TEST(VectorDBClient, LoadRejectsGarbage)
{
    const std::string path = "test_rag_garbage.bin";
    {
        std::ofstream os(path, std::ios::binary);
        os << "NOTANINDEX";
    }
    VectorDBClient client;
    EXPECT_FALSE(client.load(path));
    std::remove(path.c_str());
}

// ---------- RAGRetriever: ingest/query/remove ----------

TEST(RAGRetriever, IngestChunksLongDocument)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 32;
    cfg.chunk_size = 80;
    cfg.chunk_overlap = 10;
    cfg.use_hybrid = false;  // isolate chunking behaviour
    RAGRetriever retriever(cfg);

    std::string text;
    for (int i = 0; i < 8; ++i) {
        text += "Section " + std::to_string(i) +
                ": the mitochondria is the powerhouse of the cell. ";
    }

    size_t n = retriever.ingest_document("bio", text);
    EXPECT_GT(n, 1u);
    EXPECT_EQ(retriever.get_vector_db().size(), n);

    // Chunk ids follow the doc#n scheme and carry doc metadata.
    auto ids = retriever.document_ids();
    ASSERT_EQ(ids.size(), n);
    EXPECT_EQ(ids[0].substr(0, 4), "bio#");
    auto doc = retriever.get_vector_db().get("bio#0");
    EXPECT_EQ(doc.metadata["doc_id"], "bio");
    EXPECT_EQ(doc.metadata["chunk_count"], static_cast<int>(n));
}

TEST(RAGRetriever, ReingestReplacesChunks)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 32;
    cfg.chunk_size = 60;
    cfg.use_hybrid = false;
    RAGRetriever retriever(cfg);

    retriever.ingest_document("d", std::string(500, 'x'));
    size_t first = retriever.get_vector_db().size();
    EXPECT_GT(first, 1u);

    retriever.ingest_document("d", "short");
    EXPECT_EQ(retriever.get_vector_db().size(), 1u);
    EXPECT_FALSE(retriever.get_vector_db().get("d#0").id.empty());
}

TEST(RAGRetriever, RemoveDocumentDropsAllChunks)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 32;
    cfg.chunk_size = 60;
    cfg.use_hybrid = false;
    RAGRetriever retriever(cfg);

    retriever.ingest_document("a", std::string(300, 'a'));
    retriever.ingest_document("b", "tiny doc");
    EXPECT_GT(retriever.get_vector_db().size(), 2u);

    retriever.remove_document("a");
    EXPECT_EQ(retriever.get_vector_db().size(), 1u);
    EXPECT_FALSE(retriever.get_vector_db().get("b#0").id.empty());
}

TEST(RAGRetriever, QueryReturnsResults)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 64;
    cfg.top_k = 3;
    cfg.similarity_threshold = 0.0f;
    cfg.use_hybrid = true;
    RAGRetriever retriever(cfg);

    retriever.ingest_document("france", "Paris is the capital of France. France is in Europe.");
    retriever.ingest_document("uk", "London is the capital of the United Kingdom.");

    auto results = retriever.query("capital of France");
    ASSERT_FALSE(results.empty());
    EXPECT_LE(results.size(), 3u);
    // Hybrid fusion: the France doc must rank first (vector + BM25 agree).
    EXPECT_NE(results[0].metadata.value("doc_id", std::string("")), "uk");
}

TEST(RAGRetriever, SaveLoadIndexRoundTrip)
{
    const std::string path = "test_rag_retriever_index.bin";
    std::remove(path.c_str());

    {
        RAGRetriever::Config cfg;
        cfg.embedding_dim = 32;
        cfg.use_hybrid = true;
        RAGRetriever retriever(cfg);
        retriever.ingest_document("doc", "the mitochondria powerhouse fact");
        ASSERT_TRUE(retriever.save_index(path));
    }

    RAGRetriever::Config cfg2;
    cfg2.embedding_dim = 32;
    RAGRetriever loaded(cfg2);
    ASSERT_TRUE(loaded.load_index(path));
    EXPECT_EQ(loaded.get_vector_db().size(), 1u);

    // BM25 was rebuilt: lexical query still hits.
    auto results = loaded.query("mitochondria");
    EXPECT_FALSE(results.empty());

    std::remove(path.c_str());
    std::remove((path + ".tmp").c_str());
}

TEST(RAGRetriever, RetrievePromptHasCitationsAndSources)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 64;
    cfg.top_k = 2;
    cfg.similarity_threshold = 0.0f;
    RAGRetriever retriever(cfg);

    retriever.ingest_document("d1", "alpha content here");
    retriever.ingest_document("d2", "beta content there");

    std::string prompt = retriever.retrieve("alpha");
    EXPECT_NE(prompt.find("[1]"), std::string::npos);
    EXPECT_NE(prompt.find("[FONTI]"), std::string::npos);
    EXPECT_NE(prompt.find("(doc: d1"), std::string::npos);
}

TEST(RAGRetriever, SeparateDocAndQueryEmbedders)
{
    RAGRetriever::Config cfg;
    cfg.embedding_dim = 8;
    cfg.similarity_threshold = 0.0f;
    cfg.use_hybrid = false;
    RAGRetriever retriever(cfg);

    int doc_calls = 0, query_calls = 0;
    retriever.set_embedders(
        [&doc_calls](const std::string&) {
            ++doc_calls;
            return std::vector<float>(8, 1.0f);
        },
        [&query_calls](const std::string&) {
            ++query_calls;
            return std::vector<float>(8, 1.0f);
        });

    retriever.add_document("d", "text");
    EXPECT_EQ(doc_calls, 1);
    EXPECT_EQ(query_calls, 0);

    retriever.query("q");
    EXPECT_EQ(query_calls, 1);
}
