#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "tensor/tensor.h"
#include "nlohmann/json.hpp"

namespace serius {
namespace rag {

using core::Tensor;
using json = nlohmann::json;

/// Result from a vector database search.
struct SearchResult {
    std::string id;
    std::string text;
    float score;
    json metadata;

    SearchResult() : score(0.0f) {}
};

/// Client for vector database operations.
/// Supports local in-memory storage and can be extended for remote DBs.
class VectorDBClient
{
public:
    struct Config {
        std::string endpoint;  // For remote DBs (e.g., Qdrant, Milvus)
        bool use_local = true;  // Use in-memory storage
        size_t dimension = 768;  // Embedding dimension
    };

    VectorDBClient();
    explicit VectorDBClient(const Config& config);
    ~VectorDBClient();

    /// Search for similar documents.
    /// @param query_embedding Query vector
    /// @param top_k Number of results to return
    /// @param threshold Minimum similarity score
    /// @return List of search results
    std::vector<SearchResult> search(const std::vector<float>& query_embedding,
                                      int top_k = 5, float threshold = 0.7f) const;

    /// Upsert (insert or update) a document.
    /// @param id Document ID
    /// @param embedding Document embedding
    /// @param text Document text
    /// @param metadata Additional metadata
    void upsert(const std::string& id, const std::vector<float>& embedding,
                const std::string& text, const json& metadata = json{});

    /// Delete a document by ID.
    /// @param id Document ID
    void remove(const std::string& id);

    /// Get document by ID.
    /// @param id Document ID
    /// @return Document (empty if not found)
    SearchResult get(const std::string& id) const;

    /// Clear all documents.
    void clear();

    /// Get number of documents.
    size_t size() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return documents_.size();
    }

    /// Ids of all stored documents (order unspecified).
    std::vector<std::string> ids() const;

    /// Persist the index to a binary file. Atomic-ish: writes to
    /// `<path>.tmp` then renames over `path`.
    /// @return true on success
    bool save(const std::string& path) const;

    /// Load an index previously written by save(). Replaces current content.
    /// @return true on success; on failure the client is left cleared.
    bool load(const std::string& path);

    /// Embedding dimension configured for this client.
    size_t dimension() const { return config_.dimension; }

private:
    Config config_;

    // In-memory storage
    struct Document {
        std::string id;
        std::vector<float> embedding;
        std::string text;
        json metadata;
    };

    std::vector<Document> documents_;
    // Guards documents_: search/upsert/remove/get/clear/size are public and
    // the client may be shared across server threads.
    mutable std::mutex mu_;

    // Helper: calculate cosine similarity
    float cosine_similarity(const std::vector<float>& a,
                           const std::vector<float>& b) const;
};

}  // namespace rag
}  // namespace serius
