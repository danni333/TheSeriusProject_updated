#include "bm25.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_set>

namespace serius {
namespace rag {

namespace {

bool is_term_char(unsigned char c)
{
    return std::isalnum(c) || c == '_' || c == '-';
}

}  // namespace

std::vector<std::string> Bm25Index::tokenize(const std::string& text)
{
    std::vector<std::string> tokens;
    std::string cur;
    cur.reserve(16);
    for (unsigned char c : text) {
        if (is_term_char(c)) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) {
        tokens.push_back(std::move(cur));
    }
    return tokens;
}

void Bm25Index::recompute_avgdl()
{
    avgdl_ = docs_.empty() ? 0.0f
                           : static_cast<float>(total_len_) / static_cast<float>(docs_.size());
}

void Bm25Index::add(const std::string& id, const std::string& text)
{
    remove(id);

    Doc doc;
    doc.tokens = tokenize(text);
    doc.len = doc.tokens.size();

    std::unordered_set<std::string> unique(doc.tokens.begin(), doc.tokens.end());
    for (const auto& t : unique) {
        ++df_[t];
    }
    total_len_ += doc.len;
    docs_.emplace(id, std::move(doc));
    recompute_avgdl();
}

bool Bm25Index::remove(const std::string& id)
{
    auto it = docs_.find(id);
    if (it == docs_.end()) {
        return false;
    }
    std::unordered_set<std::string> unique(it->second.tokens.begin(), it->second.tokens.end());
    for (const auto& t : unique) {
        auto df_it = df_.find(t);
        if (df_it != df_.end() && df_it->second > 0) {
            --df_it->second;
        }
    }
    total_len_ -= it->second.len;
    docs_.erase(it);
    recompute_avgdl();
    return true;
}

size_t Bm25Index::remove_prefix(const std::string& prefix)
{
    std::vector<std::string> doomed;
    for (const auto& kv : docs_) {
        if (kv.first.compare(0, prefix.size(), prefix) == 0) {
            doomed.push_back(kv.first);
        }
    }
    for (const auto& id : doomed) {
        remove(id);
    }
    return doomed.size();
}

std::vector<std::pair<std::string, float>> Bm25Index::search(const std::string& query,
                                                           int top_k) const
{
    std::vector<std::string> qtokens = tokenize(query);
    if (qtokens.empty() || docs_.empty() || avgdl_ <= 0.0f) {
        return {};
    }

    const float N = static_cast<float>(docs_.size());
    std::vector<std::pair<std::string, float>> scored;
    scored.reserve(docs_.size());

    for (const auto& kv : docs_) {
        const Doc& doc = kv.second;
        if (doc.len == 0) {
            continue;
        }
        // term frequency within this document
        std::unordered_map<std::string, int> tf;
        for (const auto& t : doc.tokens) {
            ++tf[t];
        }
        double score = 0.0;
        for (const auto& qt : qtokens) {
            auto tf_it = tf.find(qt);
            if (tf_it == tf.end()) {
                continue;
            }
            auto df_it = df_.find(qt);
            const float df = (df_it == df_.end()) ? 0.0f : static_cast<float>(df_it->second);
            // BM25 idf with the non-negative variant (Lucene): ln(1 + (N-df+0.5)/(df+0.5))
            const double idf = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
            const double tf_part =
                (static_cast<double>(tf_it->second) * (k1 + 1.0)) /
                (static_cast<double>(tf_it->second) +
                 k1 * (1.0 - b + b * static_cast<double>(doc.len) / static_cast<double>(avgdl_)));
            score += idf * tf_part;
        }
        if (score > 0.0) {
            scored.emplace_back(kv.first, static_cast<float>(score));
        }
    }

    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (top_k > 0 && scored.size() > static_cast<size_t>(top_k)) {
        scored.resize(static_cast<size_t>(top_k));
    }
    return scored;
}

void Bm25Index::clear()
{
    docs_.clear();
    df_.clear();
    total_len_ = 0;
    avgdl_ = 0.0f;
}

}  // namespace rag
}  // namespace serius
