#include "retriever.h"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace serius {
namespace rag {

namespace {

/// Chunk id scheme: `<doc_id>#<chunk_index>`.
std::string chunk_id(const std::string& doc_id, size_t index)
{
    return doc_id + "#" + std::to_string(index);
}

/// True if `id` belongs to document `doc_id` (exact or `doc_id#...`).
bool id_in_document(const std::string& id, const std::string& doc_id)
{
    return id == doc_id || id.compare(0, doc_id.size() + 1, doc_id + "#") == 0;
}

json merge_metadata(const json& user_meta, const json& extra)
{
    json out = user_meta.is_object() ? user_meta : json::object();
    if (user_meta.is_object()) {
        // keep user fields; `extra` wins on collisions for reserved keys
    } else if (!user_meta.is_null()) {
        out["user"] = user_meta;
    }
    for (auto it = extra.begin(); it != extra.end(); ++it) {
        out[it.key()] = it.value();
    }
    return out;
}

TextChunker::Config make_chunker_config(const RAGRetriever::Config& c)
{
    TextChunker::Config cc;
    cc.chunk_size = c.chunk_size;
    cc.overlap = c.chunk_overlap;
    return cc;
}

}  // namespace

RAGRetriever::RAGRetriever()
    : RAGRetriever(Config{})
{
}

RAGRetriever::RAGRetriever(const Config& config)
    : config_(config),
      vector_db_(VectorDBClient::Config{.use_local = true, .dimension = config.embedding_dim}),
      chunker_(make_chunker_config(config))
{
}

RAGRetriever::~RAGRetriever()
{
}

size_t RAGRetriever::ingest_document(const std::string& id, const std::string& text,
                                     const json& metadata)
{
    // Replace any previous chunks of this document first.
    remove_document(id);

    auto chunks = chunker_.split(text);
    if (chunks.empty()) {
        return 0;
    }

    const size_t n = chunks.size();
    for (size_t i = 0; i < n; ++i) {
        const Chunk& c = chunks[i];
        json meta = merge_metadata(metadata, json{
                                               {"doc_id", id},
                                               {"chunk_index", i},
                                               {"chunk_count", n},
                                               {"char_start", c.start},
                                               {"char_end", c.end},
                                           });
        vector_db_.upsert(chunk_id(id, i), embed_doc(c.text), c.text, meta);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < n; ++i) {
            bm25_.add(chunk_id(id, i), chunks[i].text);
        }
    }
    return n;
}

void RAGRetriever::add_document(const std::string& id, const std::string& text,
                                const json& metadata)
{
    ingest_document(id, text, metadata);
}

void RAGRetriever::remove_document(const std::string& id)
{
    // Vector DB removal is prefix-based on chunk ids.
    for (const auto& cid : vector_db_.ids()) {
        if (id_in_document(cid, id)) {
            vector_db_.remove(cid);
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    bm25_.remove_prefix(id + "#");
    bm25_.remove(id);
}

std::vector<SearchResult> RAGRetriever::query(const std::string& query_text,
                                              int top_k_override) const
{
    const int top_k = (top_k_override > 0) ? top_k_override : config_.top_k;
    std::vector<float> qemb = embed_query(query_text);

    // Candidate pool: vector search (thresholded) + BM25 (top-N).
    std::vector<SearchResult> vec_results =
        vector_db_.search(qemb, std::max(top_k * 4, config_.bm25_candidates),
                          config_.similarity_threshold);

    std::vector<std::pair<std::string, float>> bm25_ranked;
    if (config_.use_hybrid) {
        std::lock_guard<std::mutex> lk(mu_);
        bm25_ranked = bm25_.search(query_text, config_.bm25_candidates);
    }

    if (!config_.use_hybrid || bm25_ranked.empty()) {
        // Pure vector path: already sorted by cosine similarity.
        if (vec_results.size() > static_cast<size_t>(top_k)) {
            vec_results.resize(static_cast<size_t>(top_k));
        }
        return vec_results;
    }

    // Reciprocal Rank Fusion over the two rankings.
    std::unordered_map<std::string, float> rrf;
    std::unordered_map<std::string, const SearchResult*> by_id;
    for (const auto& r : vec_results) {
        by_id[r.id] = &r;
    }
    {
        // BM25 ids that passed vector threshold are already in by_id; ids
        // below threshold still contribute their lexical rank.
        for (size_t rank = 0; rank < bm25_ranked.size(); ++rank) {
            rrf[bm25_ranked[rank].first] += 1.0f / (config_.rrf_k + static_cast<float>(rank) + 1.0f);
        }
    }
    for (size_t rank = 0; rank < vec_results.size(); ++rank) {
        rrf[vec_results[rank].id] += 1.0f / (config_.rrf_k + static_cast<float>(rank) + 1.0f);
    }

    // Fetch BM25-only hits from the vector DB (they have embeddings/text).
    std::vector<SearchResult> all = vec_results;
    {
        std::set<std::string> have;
        for (const auto& r : vec_results) {
            have.insert(r.id);
        }
        for (const auto& kv : bm25_ranked) {
            if (!have.count(kv.first)) {
                SearchResult extra = vector_db_.get(kv.first);
                if (!extra.id.empty()) {
                    all.push_back(extra);
                    have.insert(extra.id);
                }
            }
        }
    }
    for (const auto& r : all) {
        by_id[r.id] = &r;
    }

    std::vector<std::pair<std::string, float>> fused(rrf.begin(), rrf.end());
    std::sort(fused.begin(), fused.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (fused.size() > static_cast<size_t>(top_k)) {
        fused.resize(static_cast<size_t>(top_k));
    }

    std::vector<SearchResult> out;
    out.reserve(fused.size());
    for (const auto& kv : fused) {
        auto it = by_id.find(kv.first);
        if (it == by_id.end()) {
            continue;
        }
        SearchResult r = *it->second;
        r.score = kv.second;  // fused RRF score (higher = better)
        out.push_back(std::move(r));
    }
    return out;
}

std::string RAGRetriever::retrieve(const std::string& query_text) const
{
    return build_rag_prompt(query_text, query(query_text));
}

std::string RAGRetriever::context_block(const std::string& query_text,
                                        int top_k_override) const
{
    const auto docs = query(query_text, top_k_override);
    if (docs.empty()) {
        return {};
    }
    std::stringstream out;
    for (size_t i = 0; i < docs.size(); ++i) {
        out << "[" << (i + 1) << "] " << docs[i].text << "\n\n";
    }
    out << "[FONTI]\n";
    for (size_t i = 0; i < docs.size(); ++i) {
        out << "[" << (i + 1) << "] " << docs[i].id;
        if (docs[i].metadata.contains("doc_id")) {
            out << " (doc: " << docs[i].metadata["doc_id"].get<std::string>() << ", chunk "
                << docs[i].metadata.value("chunk_index", 0) << ")";
        }
        out << "\n";
    }
    return out.str();
}

std::string RAGRetriever::build_rag_prompt(const std::string& query,
                                           const std::vector<SearchResult>& docs) const
{
    std::stringstream context;

    for (size_t i = 0; i < docs.size(); ++i) {
        context << "[" << (i + 1) << "] ";
        context << docs[i].text << "\n\n";
    }

    std::stringstream prompt;
    prompt << "[SYSTEM] " << config_.system_prompt << "\n\n";
    prompt << "[DOCUMENTI]\n" << context.str() << "\n";
    prompt << "[DOMANDA] " << query << "\n";
    prompt << "[RISPOSTA]";

    // Sources footer: lets the caller map [n] citations back to chunk ids.
    if (!docs.empty()) {
        prompt << "\n\n[FONTI]\n";
        for (size_t i = 0; i < docs.size(); ++i) {
            prompt << "[" << (i + 1) << "] " << docs[i].id;
            if (docs[i].metadata.contains("doc_id")) {
                prompt << " (doc: " << docs[i].metadata["doc_id"].get<std::string>() << ", chunk "
                       << docs[i].metadata.value("chunk_index", 0) << ")";
            }
            prompt << "\n";
        }
    }

    return prompt.str();
}

std::vector<std::string> RAGRetriever::document_ids() const
{
    return vector_db_.ids();
}

bool RAGRetriever::save_index(const std::string& path) const
{
    return vector_db_.save(path);
}

bool RAGRetriever::load_index(const std::string& path)
{
    clear();
    if (!vector_db_.load(path)) {
        return false;
    }
    // Rebuild the BM25 index from stored chunk texts.
    std::lock_guard<std::mutex> lk(mu_);
    bm25_.clear();
    for (const auto& id : vector_db_.ids()) {
        SearchResult doc = vector_db_.get(id);
        if (!doc.id.empty()) {
            bm25_.add(id, doc.text);
        }
    }
    return true;
}

void RAGRetriever::clear()
{
    vector_db_.clear();
    std::lock_guard<std::mutex> lk(mu_);
    bm25_.clear();
}

void RAGRetriever::set_embedder(EmbedFn embedder)
{
    std::lock_guard<std::mutex> lk(mu_);
    doc_embedder_ = embedder;
    query_embedder_ = std::move(embedder);
}

void RAGRetriever::set_embedders(EmbedFn doc_embedder, EmbedFn query_embedder)
{
    std::lock_guard<std::mutex> lk(mu_);
    doc_embedder_ = std::move(doc_embedder);
    query_embedder_ = std::move(query_embedder);
}

bool RAGRetriever::has_custom_embedder() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<bool>(doc_embedder_) || static_cast<bool>(query_embedder_);
}

std::vector<float> RAGRetriever::embed_with(EmbedFn fn,
                                            const std::string& text) const
{
    if (fn) {
        std::vector<float> v = fn(text);
        // The vector DB requires exactly config_.embedding_dim components;
        // a mismatched backend would silently corrupt the index, so fall
        // back to the hash embedder instead of resizing.
        if (v.size() == config_.embedding_dim) {
            normalize_embedding(v);
            return v;
        }
    }
    return compute_embedding(text, config_.embedding_dim);
}

std::vector<float> RAGRetriever::embed_doc(const std::string& text) const
{
    EmbedFn fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn = doc_embedder_;
    }
    return embed_with(std::move(fn), text);
}

std::vector<float> RAGRetriever::embed_query(const std::string& text) const
{
    EmbedFn fn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn = query_embedder_;
    }
    return embed_with(std::move(fn), text);
}

}  // namespace rag
}  // namespace serius
