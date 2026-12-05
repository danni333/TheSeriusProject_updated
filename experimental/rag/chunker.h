#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace serius {
namespace rag {

/// A text chunk produced by TextChunker.
struct Chunk {
    std::string text;
    size_t start = 0;  ///< char offset of the chunk in the source text
    size_t end = 0;    ///< char offset one past the last char
};

/// Recursive text splitter for RAG ingestion.
///
/// Splits on natural boundaries (paragraphs -> lines -> sentences -> words)
/// and recursively re-splits oversized pieces with finer separators, so
/// chunks respect structure where possible. Sizes are in characters; a
/// rough token estimate is chars/4, which is adequate for chunk sizing.
class TextChunker
{
public:
    struct Config {
        /// Target maximum chunk size in characters (~4 chars per token).
        size_t chunk_size = 1200;
        /// Characters of tail context carried into the next chunk.
        size_t overlap = 150;
    };

    explicit TextChunker(Config config = Config{});

    /// Split `text` into chunks. Returns an empty vector for empty input.
    /// Chunk texts are trimmed of leading/trailing whitespace; offsets refer
    /// to the original (untrimmed) text.
    std::vector<Chunk> split(const std::string& text) const;

    /// Approximate token count for a text (chars / 4, min 1 for non-empty).
    static size_t estimate_tokens(const std::string& text);

private:
    Config config_;

    /// Recursively split `text` so every piece fits chunk_size, trying
    /// separators[sep_idx], separators[sep_idx+1], ... in order. Pieces that
    /// still exceed chunk_size after the last separator are hard-split.
    std::vector<std::string> split_recursive(const std::string& text,
                                             size_t sep_idx) const;

    /// Pack atomic pieces into chunks of at most chunk_size chars, seeding
    /// each new chunk with up to `overlap` chars of the previous tail.
    std::vector<Chunk> pack(const std::vector<std::string>& pieces,
                            const std::string& original) const;
};

}  // namespace rag
}  // namespace serius
