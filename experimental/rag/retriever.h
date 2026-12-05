#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "bm25.h"
#include "chunker.h"
#include "embeddings.h"
#include "vector_client.h"
#include "nlohmann/json.hpp"

namespace serius {
namespace rag {

using json = nlohmann::json;

/// RAG Retriever: complete retrieval-augmented generation pipeline.
///
/// ingest_document() chunks long texts (TextChunker) and embeds each chunk;
/// query() fuses dense-vector search with BM25 lexical search via reciprocal
/// rank fusion; retrieve() turns the results into a citation-annotated
/// prompt. The index persists to disk via save_index()/load_index().
///
/// Embedders: install real backends via set_embedder()/set_embedders()
/// (e.g. hub::EmbeddingManager::document_embed_fn/query_embed_fn, which
/// apply the nomic-embed "search_document:"/"search_query:" prefixes).
/// Without a custom embedder a deterministic hash projection is used —
/// fine for tests, useless for real retrieval.
class RAGRetriever
{
public:
    struct Config {
        size_t embedding_dim = 768;
        int top_k = 5;
        float similarity_threshold = 0.7f;
        std::string system_prompt = "Rispondi basandoti SOLO sui documenti forniti. Cita le fonti.";

        /// Chunking parameters (see TextChunker).
        size_t chunk_size = 1200;    // chars (~300 tokens)
        size_t chunk_overlap = 150;  // chars

        /// Hybrid retrieval: fuse vector + BM25 ranks with RRF.
        bool use_hybrid = true;
        /// RRF constant (standard: 60).
        float rrf_k = 60.0f;
        /// How many BM25 candidates to consider before fusion.
        int bm25_candidates = 50;
    };

    RAGRetriever();
    explicit RAGRetriever(const Config& config);
    ~RAGRetriever();

    /// Ingest a document: split into chunks, embed each, upsert into the
    /// index. Chunk ids are `<id>#<n>`; metadata gains doc_id/chunk_index/
    /// chunk_count plus the original character offsets.
    /// Re-ingesting the same id replaces its previous chunks.
    size_t ingest_document(const std::string& id, const std::string& text,
                           const json& metadata = json{});

    /// Backwards-compatible alias: ingest_document() (single-chunk for
    /// short texts, so existing callers see the same index size).
    void add_document(const std::string& id, const std::string& text,
                      const json& metadata = json{});

    /// Remove a document and all its chunks.
    void remove_document(const std::string& id);

    /// Retrieve relevant chunks for a query.
    /// @param top_k_override 0 = use config.top_k; >0 overrides per-call.
    /// @return chunks sorted by fused relevance score
    std::vector<SearchResult> query(const std::string& query_text,
                                    int top_k_override = 0) const;

    /// Retrieved chunks formatted as a bare context block for prompt
    /// injection ("[1] text ... [FONTI] ..."), without the [SYSTEM]/[DOMANDA]
    /// wrapper that retrieve() adds. Empty string when nothing matches.
    std::string context_block(const std::string& query_text, int top_k_override = 0) const;

    /// Retrieve and format a RAG prompt with numbered citations [1], [2]...
    /// that map to the "Fonti" section appended at the end.
    /// @return Formatted prompt (includes sources footer for citation)
    std::string retrieve(const std::string& query_text) const;

    /// Build RAG prompt from query and retrieved documents.
    std::string build_rag_prompt(const std::string& query,
                                 const std::vector<SearchResult>& docs) const;

    /// Get the underlying vector DB client.
    VectorDBClient& get_vector_db() { return vector_db_; }

    /// List all chunk ids currently in the index.
    std::vector<std::string> document_ids() const;

    /// Persist the whole index (vectors + texts + metadata) to `path`.
    bool save_index(const std::string& path) const;

    /// Load an index saved by save_index(). The retriever config (embedder,
    /// thresholds) is preserved; BM25 is rebuilt from stored texts.
    bool load_index(const std::string& path);

    /// Clear all documents.
    void clear();

    /// Install a single embedder used for BOTH documents and queries.
    /// The returned vectors must have `config.embedding_dim` components to
    /// match the vector DB. Pass nullptr/empty to restore the hash fallback.
    void set_embedder(EmbedFn embedder);

    /// Install separate document and query embedders. Embedding models
    /// trained with task prefixes (nomic-embed) produce measurably better
    /// retrieval when documents and queries are embedded differently —
    /// pass hub::EmbeddingManager::document_embed_fn() and
    /// query_embed_fn() respectively. An empty fn falls back to the hash
    /// embedder for that side.
    void set_embedders(EmbedFn doc_embedder, EmbedFn query_embedder);

    /// Whether custom embedders are installed (false = hash fallback).
    bool has_custom_embedder() const;

private:
    Config config_;
    VectorDBClient vector_db_;
    TextChunker chunker_;
    Bm25Index bm25_;
    EmbedFn doc_embedder_;
    EmbedFn query_embedder_;

    mutable std::mutex mu_;  // guards bm25_ and embedder calls

    std::vector<float> embed_doc(const std::string& text) const;
    std::vector<float> embed_query(const std::string& text) const;
    // Takes the callable BY VALUE: callers pass a locked copy so a
    // concurrent set_embedder() can't race the member read.
    std::vector<float> embed_with(EmbedFn fn, const std::string& text) const;
};

}  // namespace rag
}  // namespace serius
