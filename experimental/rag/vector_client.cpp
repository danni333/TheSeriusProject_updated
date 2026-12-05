#include "vector_client.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace serius {
namespace rag {

namespace {

/// Index file format: magic + version + dim + count, then per document
/// u32 id_len, id bytes, u32 text_len, text bytes, u32 meta_len, meta JSON
/// bytes, dim * f32 embedding.
constexpr char kIndexMagic[8] = {'S', 'E', 'R', 'I', 'U', 'S', 'R', '1'};
constexpr uint32_t kIndexVersion = 1;

void write_u32(std::ostream& os, uint32_t v)
{
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

bool read_u32(std::istream& is, uint32_t& v)
{
    is.read(reinterpret_cast<char*>(&v), sizeof(v));
    return static_cast<bool>(is);
}

bool write_bytes(std::ostream& os, const std::string& s)
{
    write_u32(os, static_cast<uint32_t>(s.size()));
    os.write(s.data(), static_cast<std::streamsize>(s.size()));
    return static_cast<bool>(os);
}

bool read_bytes(std::istream& is, std::string& s)
{
    uint32_t len = 0;
    if (!read_u32(is, len) || len > (512u << 20)) {
        return false;
    }
    s.resize(len);
    if (len > 0) {
        is.read(s.data(), static_cast<std::streamsize>(len));
    }
    return static_cast<bool>(is);
}

}  // namespace

VectorDBClient::VectorDBClient()
    : VectorDBClient(Config{})
{
}

VectorDBClient::VectorDBClient(const Config& config)
    : config_(config)
{
}

VectorDBClient::~VectorDBClient()
{
}

float VectorDBClient::cosine_similarity(const std::vector<float>& a,
                                       const std::vector<float>& b) const
{
    if (a.size() != b.size() || a.empty()) {
        return 0.0f;
    }

    float dot = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;

    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }

    norm_a = std::sqrt(norm_a);
    norm_b = std::sqrt(norm_b);

    if (norm_a < 1e-6f || norm_b < 1e-6f) {
        return 0.0f;
    }

    return dot / (norm_a * norm_b);
}

std::vector<SearchResult> VectorDBClient::search(
    const std::vector<float>& query_embedding,
    int top_k, float threshold) const
{
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<SearchResult> results;

    // Calculate similarity for all documents
    std::vector<std::pair<size_t, float>> similarities;
    for (size_t i = 0; i < documents_.size(); ++i) {
        if (documents_[i].embedding.size() == query_embedding.size()) {
            float sim = cosine_similarity(query_embedding, documents_[i].embedding);
            if (sim >= threshold) {
                similarities.emplace_back(i, sim);
            }
        }
    }

    // Sort by similarity (descending)
    std::sort(similarities.begin(), similarities.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });

    // Take top-k
    int count = std::min(top_k, static_cast<int>(similarities.size()));
    for (int i = 0; i < count; ++i) {
        size_t idx = similarities[i].first;
        SearchResult result;
        result.id = documents_[idx].id;
        result.text = documents_[idx].text;
        result.score = similarities[i].second;
        result.metadata = documents_[idx].metadata;
        results.push_back(result);
    }

    return results;
}

void VectorDBClient::upsert(const std::string& id,
                             const std::vector<float>& embedding,
                             const std::string& text,
                             const json& metadata)
{
    std::lock_guard<std::mutex> lk(mu_);
    // Check if document already exists
    auto it = std::find_if(documents_.begin(), documents_.end(),
                          [&id](const Document& doc) { return doc.id == id; });

    if (it != documents_.end()) {
        // Update existing
        it->embedding = embedding;
        it->text = text;
        it->metadata = metadata;
    } else {
        // Insert new
        Document doc;
        doc.id = id;
        doc.embedding = embedding;
        doc.text = text;
        doc.metadata = metadata;
        documents_.push_back(std::move(doc));
    }
}

void VectorDBClient::remove(const std::string& id)
{
    std::lock_guard<std::mutex> lk(mu_);
    documents_.erase(
        std::remove_if(documents_.begin(), documents_.end(),
                      [&id](const Document& doc) { return doc.id == id; }),
        documents_.end());
}

SearchResult VectorDBClient::get(const std::string& id) const
{
    std::lock_guard<std::mutex> lk(mu_);
    auto it = std::find_if(documents_.begin(), documents_.end(),
                          [&id](const Document& doc) { return doc.id == id; });

    if (it != documents_.end()) {
        SearchResult result;
        result.id = it->id;
        result.text = it->text;
        result.score = 1.0f;  // Exact match
        result.metadata = it->metadata;
        return result;
    }

    return SearchResult{};
}

void VectorDBClient::clear()
{
    std::lock_guard<std::mutex> lk(mu_);
    documents_.clear();
}

std::vector<std::string> VectorDBClient::ids() const
{
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<std::string> out;
    out.reserve(documents_.size());
    for (const auto& d : documents_) {
        out.push_back(d.id);
    }
    return out;
}

bool VectorDBClient::save(const std::string& path) const
{
    const std::string tmp = path + ".tmp";
    {
        std::lock_guard<std::mutex> lk(mu_);
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) {
            return false;
        }
        os.write(kIndexMagic, sizeof(kIndexMagic));
        write_u32(os, kIndexVersion);
        write_u32(os, static_cast<uint32_t>(config_.dimension));
        write_u32(os, static_cast<uint32_t>(documents_.size()));
        for (const auto& d : documents_) {
            if (!write_bytes(os, d.id) || !write_bytes(os, d.text)) {
                return false;
            }
            const std::string meta = d.metadata.is_null() ? std::string("{}") : d.metadata.dump();
            if (!write_bytes(os, meta)) {
                return false;
            }
            write_u32(os, static_cast<uint32_t>(d.embedding.size()));
            if (!d.embedding.empty()) {
                os.write(reinterpret_cast<const char*>(d.embedding.data()),
                         static_cast<std::streamsize>(d.embedding.size() * sizeof(float)));
            }
        }
        os.flush();
        if (!os) {
            return false;
        }
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return false;
    }
#else
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        return false;
    }
#endif
    return true;
}

bool VectorDBClient::load(const std::string& path)
{
    std::ifstream is(path, std::ios::binary);
    if (!is) {
        return false;
    }

    char magic[8];
    is.read(magic, sizeof(magic));
    if (!is || std::memcmp(magic, kIndexMagic, sizeof(kIndexMagic)) != 0) {
        return false;
    }
    uint32_t version = 0, dim = 0, count = 0;
    if (!read_u32(is, version) || version != kIndexVersion || !read_u32(is, dim) ||
        !read_u32(is, count)) {
        return false;
    }

    std::vector<Document> loaded;
    loaded.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        Document d;
        std::string meta;
        uint32_t emb_len = 0;
        if (!read_bytes(is, d.id) || !read_bytes(is, d.text) || !read_bytes(is, meta) ||
            !read_u32(is, emb_len)) {
            return false;
        }
        if (emb_len != dim) {
            return false;
        }
        d.embedding.resize(emb_len);
        if (emb_len > 0) {
            is.read(reinterpret_cast<char*>(d.embedding.data()),
                    static_cast<std::streamsize>(emb_len * sizeof(float)));
        }
        try {
            d.metadata = json::parse(meta.empty() ? "{}" : meta);
        } catch (...) {
            d.metadata = json::object();
        }
        if (!is) {
            return false;
        }
        loaded.push_back(std::move(d));
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        config_.dimension = dim;
        documents_ = std::move(loaded);
    }
    return true;
}

}  // namespace rag
}  // namespace serius
