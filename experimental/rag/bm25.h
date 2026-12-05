#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace serius {
namespace rag {

/// Okapi BM25 lexical scorer over an in-memory document set.
///
/// Complements the vector search in RAGRetriever: dense embeddings miss
/// exact keywords (names, codes, rare terms) that BM25 catches reliably.
/// Documents are added/removed by id; the index is rebuilt term stats are
/// updated incrementally.
class Bm25Index
{
public:
    /// Robertson & Zaragoza (2009) defaults.
    float k1 = 1.2f;
    float b = 0.75f;

    /// Add or replace a document (id -> text).
    void add(const std::string& id, const std::string& text);

    /// Remove a document by id. Returns true if it existed.
    bool remove(const std::string& id);

    /// Remove all documents whose id starts with `prefix`.
    /// Returns the number of removed documents.
    size_t remove_prefix(const std::string& prefix);

    /// Score `query` against all documents.
    /// @return (id, score) pairs sorted by descending score; zero-score
    ///         documents are omitted.
    std::vector<std::pair<std::string, float>> search(const std::string& query,
                                                    int top_k = 0) const;

    void clear();
    size_t size() const { return docs_.size(); }

private:
    struct Doc {
        std::vector<std::string> tokens;
        size_t len = 0;  // token count (with repeats)
    };

    std::unordered_map<std::string, Doc> docs_;
    std::unordered_map<std::string, size_t> df_;  // document frequency per term
    size_t total_len_ = 0;
    float avgdl_ = 0.0f;

    static std::vector<std::string> tokenize(const std::string& text);
    void recompute_avgdl();
};

}  // namespace rag
}  // namespace serius
