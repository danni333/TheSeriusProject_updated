#include "chunker.h"

#include <algorithm>
#include <cctype>

namespace serius {
namespace rag {

namespace {

/// Separators tried in order, coarsest to finest.
const char* kSeparators[] = {"\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""};
constexpr size_t kNumSeparators = sizeof(kSeparators) / sizeof(kSeparators[0]);

std::string trim(const std::string& s)
{
    size_t lo = 0;
    while (lo < s.size() && std::isspace(static_cast<unsigned char>(s[lo]))) {
        ++lo;
    }
    size_t hi = s.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(s[hi - 1]))) {
        --hi;
    }
    return s.substr(lo, hi - lo);
}

}  // namespace

TextChunker::TextChunker(Config config)
    : config_(config)
{
    if (config_.chunk_size == 0) {
        config_.chunk_size = 1200;
    }
}

size_t TextChunker::estimate_tokens(const std::string& text)
{
    if (text.empty()) {
        return 0;
    }
    return std::max<size_t>(1, text.size() / 4);
}

std::vector<std::string> TextChunker::split_recursive(const std::string& text,
                                                      size_t sep_idx) const
{
    if (text.size() <= config_.chunk_size) {
        return {text};
    }

    const std::string sep = kSeparators[sep_idx];
    if (sep.empty()) {
        // No more separators: hard-split into chunk_size pieces.
        std::vector<std::string> out;
        for (size_t pos = 0; pos < text.size(); pos += config_.chunk_size) {
            out.push_back(text.substr(pos, config_.chunk_size));
        }
        return out;
    }

    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t found = text.find(sep, pos);
        size_t end = (found == std::string::npos) ? text.size() : found + sep.size();
        std::string piece = text.substr(pos, end - pos);
        auto sub = split_recursive(piece, sep_idx + 1);
        out.insert(out.end(), sub.begin(), sub.end());
        pos = end;
    }
    return out;
}

std::vector<Chunk> TextChunker::pack(const std::vector<std::string>& pieces,
                                     const std::string& original) const
{
    std::vector<Chunk> chunks;
    std::string current;
    size_t search_from = 0;  // where to look for `current`'s start in original

    auto flush = [&]() {
        std::string t = trim(current);
        if (t.empty()) {
            return;
        }
        // Locate the trimmed text inside original for offsets.
        size_t start = original.find(t, search_from);
        if (start == std::string::npos) {
            start = search_from;
        }
        Chunk c;
        c.text = t;
        c.start = start;
        c.end = start + t.size();
        chunks.push_back(std::move(c));
        search_from = c.end;
    };

    for (const auto& piece : pieces) {
        std::string p = trim(piece);
        if (p.empty()) {
            continue;
        }
        if (current.empty()) {
            current = p;
            continue;
        }
        // +1 accounts for the space re-joined between pieces.
        if (current.size() + 1 + p.size() <= config_.chunk_size) {
            current += " ";
            current += p;
        } else {
            flush();
            // Seed the new chunk with the tail of the emitted chunk for
            // overlap context, then append the piece.
            std::string tail;
            if (chunks.back().text.size() > config_.overlap) {
                tail = chunks.back().text.substr(chunks.back().text.size() - config_.overlap);
            } else {
                tail = chunks.back().text;
            }
            current = tail + " " + p;
            if (current.size() > config_.chunk_size) {
                // Overlap + piece alone exceeds the limit: drop overlap.
                current = p;
            }
        }
    }
    flush();
    return chunks;
}

std::vector<Chunk> TextChunker::split(const std::string& text) const
{
    if (trim(text).empty()) {
        return {};
    }
    auto pieces = split_recursive(text, 0);
    return pack(pieces, text);
}

}  // namespace rag
}  // namespace serius
