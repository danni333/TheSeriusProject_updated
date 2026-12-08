#include "bpe.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>

#include "../io/gguf_loader.h"
#include "gpt2_table.h"

namespace serius {

BPETokenizer::BPETokenizer()
{
    init_basic_vocab();
}

void BPETokenizer::init_basic_vocab()
{
    vocab_.token_to_id.clear();
    vocab_.id_to_token.clear();
    vocab_.merges.clear();
    vocab_.merge_ranks.clear();
    special_tokens_.clear();
    chat_template_.clear();
    is_gpt2_byte_level_ = false;
    is_sentencepiece_ = false;

    // Special tokens occupy IDs 0-3
    vocab_.add_token("<PAD>", PAD_ID);
    vocab_.add_token("<BOS>", BOS_ID);
    vocab_.add_token("<EOS>", EOS_ID);
    vocab_.add_token("<UNK>", UNK_ID);
    // Byte-level base vocabulary: IDs 4..259 (byte value 0..255)
    for (int byte_val = 0; byte_val < 256; ++byte_val) {
        std::string single_char(1, static_cast<char>(byte_val));
        vocab_.add_token(single_char, static_cast<TokenId>(4 + byte_val));
    }
}

void BPETokenizer::train(const std::string &text, size_t target_vocab_size)
{
    std::vector<TokenId> corpus;
    for (unsigned char c_char : text) {
        corpus.push_back(4 + c_char);
    }

    size_t current_vocab_size = vocab_.size();
    while (current_vocab_size < target_vocab_size) {
        std::map<std::pair<TokenId, TokenId>, size_t> pair_counts;
        for (size_t i = 0; i + 1 < corpus.size(); ++i) {
            pair_counts[{corpus[i], corpus[i + 1]}]++;
        }

        if (pair_counts.empty()) {
            break;
        }

        auto best_pair_it =
            std::max_element(pair_counts.begin(), pair_counts.end(),
                             [](const auto &pair_a, const auto &pair_b) { return pair_a.second < pair_b.second; });

        if (best_pair_it->second < 1) {
            break;
        }

        TokenId new_token_id = static_cast<TokenId>(vocab_.size());
        auto best_pair = best_pair_it->first;

        std::string token_str = vocab_.id_to_token[best_pair.first] + vocab_.id_to_token[best_pair.second];
        vocab_.add_token(token_str, new_token_id);
        vocab_.merge_ranks[best_pair] = vocab_.merges.size();
        vocab_.merges[best_pair] = new_token_id;

        std::vector<TokenId> new_corpus;
        for (size_t i = 0; i < corpus.size(); ++i) {
            if (i + 1 < corpus.size() && corpus[i] == best_pair.first && corpus[i + 1] == best_pair.second) {
                new_corpus.push_back(new_token_id);
                i++;
            } else {
                new_corpus.push_back(corpus[i]);
            }
        }
        corpus = std::move(new_corpus);
        current_vocab_size++;
    }
}

std::vector<TokenId> BPETokenizer::encode(const std::string &text) const
{
    std::vector<TokenId> ids;
    if (text.empty()) return ids;

    auto encode_chunk = [&](const std::string &chunk) {
        if (chunk.empty()) return;

        if (is_gpt2_byte_level_) {
            for (unsigned char c : chunk) {
                const std::string &symbol = detail::BYTE_TO_GPT2_UTF8[c];
                auto vocab_it = vocab_.token_to_id.find(symbol);
                ids.push_back(vocab_it != vocab_.token_to_id.end() ? vocab_it->second : UNK_ID);
            }
            return;
        }

        std::string processed_chunk;
        if (is_sentencepiece_) {
            processed_chunk.reserve(chunk.length() + 8);
            for (char ch : chunk) {
                if (ch == ' ')
                    processed_chunk += "\xe2\x96\x81";
                else
                    processed_chunk += ch;
            }
        } else {
            processed_chunk = chunk;
        }

        for (size_t i = 0; i < processed_chunk.length();) {
            bool found = false;
            size_t max_len = std::min(processed_chunk.length() - i, static_cast<size_t>(32));
            for (size_t len = max_len; len > 0; --len) {
                std::string sub = processed_chunk.substr(i, len);
                auto vocab_it = vocab_.token_to_id.find(sub);
                if (vocab_it != vocab_.token_to_id.end()) {
                    ids.push_back(vocab_it->second);
                    i += len;
                    found = true;
                    break;
                }
            }
            if (!found) {
                ids.push_back(UNK_ID);
                i++;
            }
        }
    };

    if (special_tokens_.empty()) {
        encode_chunk(text);
        if (!is_sentencepiece_) {
            ids = merge_tokens(ids);
        }
        return ids;
    }

    size_t i = 0;
    while (i < text.length()) {
        std::string matched_sp;
        for (const auto &sp : special_tokens_) {
            if (text.compare(i, sp.length(), sp) == 0) {
                matched_sp = sp;
                break;
            }
        }

        if (!matched_sp.empty()) {
            auto it = vocab_.token_to_id.find(matched_sp);
            if (it != vocab_.token_to_id.end()) {
                ids.push_back(it->second);
            }
            i += matched_sp.length();
            continue;
        }

        size_t next_sp_pos = text.length();
        for (const auto &sp : special_tokens_) {
            size_t pos = text.find(sp, i);
            if (pos != std::string::npos && pos < next_sp_pos) {
                next_sp_pos = pos;
            }
        }

        std::string chunk = text.substr(i, next_sp_pos - i);
        encode_chunk(chunk);
        i = next_sp_pos;
    }

    if (!is_sentencepiece_) {
        ids = merge_tokens(ids);
    }
    return ids;
}

std::vector<TokenId> BPETokenizer::merge_tokens(std::vector<TokenId> ids) const
{
    if (ids.empty()) {
        return ids;
    }

    while (true) {
        std::pair<TokenId, TokenId> best_pair = {-1, -1};
        TokenId best_new_id = -1;
        size_t best_rank = std::numeric_limits<size_t>::max();

        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            const std::pair<TokenId, TokenId> pair = {ids[i], ids[i + 1]};
            auto it_merge = vocab_.merges.find(pair);
            auto it_rank = vocab_.merge_ranks.find(pair);
            if (it_merge != vocab_.merges.end() && it_rank != vocab_.merge_ranks.end()) {
                if (it_rank->second < best_rank) {
                    best_rank = it_rank->second;
                    best_new_id = it_merge->second;
                    best_pair = pair;
                }
            }
        }

        if (best_new_id == -1) {
            break;
        }

        std::vector<TokenId> new_ids;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i + 1 < ids.size() && ids[i] == best_pair.first && ids[i + 1] == best_pair.second) {
                new_ids.push_back(best_new_id);
                i++;
            } else {
                new_ids.push_back(ids[i]);
            }
        }
        ids = std::move(new_ids);
    }
    return ids;
}

std::string BPETokenizer::decode(const std::vector<TokenId> &ids) const
{
    if (is_gpt2_byte_level_) {
        const auto &inv_map = detail::get_gpt2_utf8_to_byte();
        std::string raw_bytes;
        for (TokenId token_id : ids) {
            auto it_token = vocab_.id_to_token.find(token_id);
            if (it_token != vocab_.id_to_token.end()) {
                const std::string &t = it_token->second;
                for (size_t i = 0; i < t.length();) {
                    unsigned char c = static_cast<unsigned char>(t[i]);
                    size_t char_len = 1;
                    if ((c & 0x80) == 0)
                        char_len = 1;
                    else if ((c & 0xE0) == 0xC0)
                        char_len = 2;
                    else if ((c & 0xF0) == 0xE0)
                        char_len = 3;
                    else if ((c & 0xF8) == 0xF0)
                        char_len = 4;
                    if (i + char_len > t.length()) char_len = 1;

                    std::string ch = t.substr(i, char_len);
                    auto it_inv = inv_map.find(ch);
                    if (it_inv != inv_map.end()) {
                        raw_bytes.push_back(static_cast<char>(it_inv->second));
                    } else {
                        raw_bytes.append(ch);
                    }
                    i += char_len;
                }
            }
        }
        return raw_bytes;
    }

    std::string result;
    for (TokenId token_id : ids) {
        auto it_token = vocab_.id_to_token.find(token_id);
        if (it_token != vocab_.id_to_token.end()) {
            std::string t = it_token->second;
            if (is_sentencepiece_) {
                size_t pos = 0;
                while ((pos = t.find("\xe2\x96\x81", pos)) != std::string::npos) {
                    t.replace(pos, 3, " ");
                    pos += 1;
                }
            }
            result += t;
        }
    }
    return result;
}

TokenId BPETokenizer::get_id(const std::string &token_str) const
{
    auto it_id = vocab_.token_to_id.find(token_str);
    if (it_id != vocab_.token_to_id.end()) {
        return it_id->second;
    }
    return UNK_ID;
}

std::string BPETokenizer::get_token(TokenId token_id) const
{
    auto it_token = vocab_.id_to_token.find(token_id);
    if (it_token != vocab_.id_to_token.end()) {
        return it_token->second;
    }
    return "<UNK>";
}

void BPETokenizer::save(const std::string &path_str) const
{
    nlohmann::json json_out;

    nlohmann::json vocab_array = nlohmann::json::array();
    for (const auto &vocab_entry : vocab_.token_to_id) {
        std::vector<uint8_t> token_bytes(vocab_entry.first.begin(), vocab_entry.first.end());
        vocab_array.push_back({{"t", token_bytes}, {"i", vocab_entry.second}});
    }
    json_out["vocab"] = vocab_array;

    nlohmann::json merges_json = nlohmann::json::array();
    std::vector<std::pair<size_t, std::pair<std::pair<TokenId, TokenId>, TokenId>>> ordered_merges;
    ordered_merges.reserve(vocab_.merges.size());
    for (const auto &merge_entry : vocab_.merges) {
        auto rank = vocab_.merge_ranks.find(merge_entry.first);
        if (rank != vocab_.merge_ranks.end()) {
            ordered_merges.push_back({rank->second, merge_entry});
        }
    }
    std::sort(ordered_merges.begin(), ordered_merges.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    for (const auto &entry : ordered_merges) {
        const auto &merge_entry = entry.second;
        merges_json.push_back({merge_entry.first.first, merge_entry.first.second, merge_entry.second});
    }
    json_out["merges"] = merges_json;

    std::ofstream file_out(path_str);
    file_out << json_out.dump(4);
}

void BPETokenizer::load(const std::string &path_str)
{
    std::ifstream file_in(path_str);
    if (!file_in.is_open()) {
        return;
    }

    nlohmann::json json_in;
    try {
        file_in >> json_in;
    }
    catch (...) {
        return;
    }

    vocab_.token_to_id.clear();
    vocab_.id_to_token.clear();
    vocab_.merges.clear();
    vocab_.merge_ranks.clear();
    special_tokens_.clear();
    chat_template_.clear();

    // 1. Check for our internal format
    if (json_in.contains("vocab") && json_in["vocab"].is_array()) {
        for (const auto &vocab_item : json_in["vocab"]) {
            if (vocab_item.contains("t") && vocab_item.contains("i")) {
                std::vector<uint8_t> token_bytes = vocab_item["t"].get<std::vector<uint8_t>>();
                std::string token_str(token_bytes.begin(), token_bytes.end());
                TokenId token_id = vocab_item["i"].get<TokenId>();
                vocab_.add_token(token_str, token_id);
            }
        }
        if (json_in.contains("merges") && json_in["merges"].is_array()) {
            size_t rank = 0;
            for (const auto &merge_item : json_in["merges"]) {
                if (merge_item.is_array() && merge_item.size() == 3) {
                    const std::pair<TokenId, TokenId> pair = {merge_item[0], merge_item[1]};
                    vocab_.merges[pair] = merge_item[2];
                    vocab_.merge_ranks[pair] = rank;
                }
                ++rank;
            }
        }
    }
    // 2. Check for standard LLaMA vocab.json
    else if (json_in.is_object() && !json_in.contains("model")) {
        for (auto it = json_in.begin(); it != json_in.end(); ++it) {
            vocab_.add_token(it.key(), it.value().get<TokenId>());
        }
    }
    // 3. Check for HF tokenizer.json
    else if (json_in.contains("model") && json_in["model"].contains("vocab")) {
        const auto &hf_vocab = json_in["model"]["vocab"];
        for (auto it = hf_vocab.begin(); it != hf_vocab.end(); ++it) {
            vocab_.add_token(it.key(), it.value().get<TokenId>());
        }

        if (json_in["model"].contains("merges")) {
            size_t rank = 0;
            for (const auto &merge_item : json_in["model"]["merges"]) {
                std::string s = merge_item.get<std::string>();
                size_t space_pos = s.find(' ');
                if (space_pos != std::string::npos) {
                    std::string t1 = s.substr(0, space_pos);
                    std::string t2 = s.substr(space_pos + 1);

                    auto it1 = vocab_.token_to_id.find(t1);
                    auto it2 = vocab_.token_to_id.find(t2);

                    if (it1 != vocab_.token_to_id.end() && it2 != vocab_.token_to_id.end()) {
                        std::string combined = t1 + t2;
                        auto it_c = vocab_.token_to_id.find(combined);
                        if (it_c != vocab_.token_to_id.end()) {
                            const std::pair<TokenId, TokenId> pair = {it1->second, it2->second};
                            vocab_.merges[pair] = it_c->second;
                            vocab_.merge_ranks[pair] = rank;
                        }
                    }
                }
                ++rank;
            }
        }
    }

    is_gpt2_byte_level_ = (vocab_.token_to_id.find("\xc4\xa0") != vocab_.token_to_id.end() &&
                           vocab_.token_to_id.find(" ") == vocab_.token_to_id.end());
    is_sentencepiece_ = (vocab_.token_to_id.find("\xe2\x96\x81") != vocab_.token_to_id.end());

    auto try_add_special = [&](const std::string &token) {
        if (vocab_.token_to_id.find(token) != vocab_.token_to_id.end()) {
            if (std::find(special_tokens_.begin(), special_tokens_.end(), token) == special_tokens_.end()) {
                special_tokens_.push_back(token);
            }
        }
    };

    if (json_in.contains("added_tokens") && json_in["added_tokens"].is_array()) {
        for (const auto &item : json_in["added_tokens"]) {
            if (item.contains("content")) {
                std::string content = item["content"].get<std::string>();
                if (item.contains("id") && item["id"].is_number()) {
                    vocab_.add_token(content, item["id"].get<TokenId>());
                }
                try_add_special(content);
            }
        }
    }

    try_add_special("<|im_start|>");
    try_add_special("<|im_end|>");
    try_add_special("<|endoftext|>");
    try_add_special("<s>");
    try_add_special("</s>");
    try_add_special("<unk>");
    try_add_special("<pad>");

    // Resolve bos/eos ids: HF tokenizer.json exposes them as "bos_token" /
    // "eos_token" (string, null, or {"id":N,"content":"..."}), and
    // "added_tokens" entries may carry special control tokens. Without this,
    // models like Qwen keep the LLaMA defaults (1/2) and generation never
    // stops on the real EOS.
    auto token_id_of = [&](const nlohmann::json &j) -> int {
        if (j.is_null()) return -1;
        if (j.is_number_integer() || j.is_number_unsigned()) return j.get<int>();
        if (j.is_string()) {
            auto it = vocab_.token_to_id.find(j.get<std::string>());
            return it == vocab_.token_to_id.end() ? -1 : static_cast<int>(it->second);
        }
        if (j.is_object()) {
            if (j.contains("id") && j["id"].is_number()) return j["id"].get<int>();
            if (j.contains("content") && j["content"].is_string()) {
                auto it = vocab_.token_to_id.find(j["content"].get<std::string>());
                return it == vocab_.token_to_id.end() ? -1 : static_cast<int>(it->second);
            }
        }
        return -1;
    };
    bool bos_resolved = false, eos_resolved = false;
    if (json_in.contains("bos_token")) {
        const int id = token_id_of(json_in["bos_token"]);
        if (id >= 0) {
            bos_id_ = static_cast<TokenId>(id);
            bos_resolved = true;
        }
    }
    if (json_in.contains("eos_token")) {
        const int id = token_id_of(json_in["eos_token"]);
        if (id >= 0) {
            eos_id_ = static_cast<TokenId>(id);
            eos_resolved = true;
        }
    }
    // Fallback: pick well-known EOS strings from added_tokens when the
    // explicit fields are absent (common in older tokenizer.json exports).
    if (!eos_resolved) {
        for (const char *cand : {"<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"}) {
            auto it = vocab_.token_to_id.find(cand);
            if (it != vocab_.token_to_id.end()) {
                eos_id_ = it->second;
                break;
            }
        }
    }
    if (!bos_resolved) {
        for (const char *cand : {"<|im_start|>", "<s>", "<|begin_of_text|>"}) {
            auto it = vocab_.token_to_id.find(cand);
            if (it != vocab_.token_to_id.end()) {
                bos_id_ = it->second;
                break;
            }
        }
    }

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const std::string &a, const std::string &b) { return a.length() > b.length(); });
}

void BPETokenizer::load_from_gguf(const io::GGUFTokenizerData &data)
{
    if (!data.valid) {
        return;
    }

    vocab_.token_to_id.clear();
    vocab_.id_to_token.clear();
    vocab_.merges.clear();
    vocab_.merge_ranks.clear();
    special_tokens_.clear();
    chat_template_ = data.chat_template;
    is_gpt2_byte_level_ = false;
    is_sentencepiece_ = false;
    bos_id_ = static_cast<TokenId>(data.bos_token_id);
    eos_id_ = static_cast<TokenId>(data.eos_token_id);
    if (bos_id_ >= data.tokens.size()) {
        bos_id_ = BOS_ID;
    }
    if (eos_id_ >= data.tokens.size()) {
        eos_id_ = EOS_ID;
    }

    // Build vocab from token list (index = token-id).
    // GGUF token_type: 1=normal, 3=control/special, 6=byte.
    for (size_t idx = 0; idx < data.tokens.size(); ++idx) {
        const std::string &tok = data.tokens[idx];
        TokenId tid = static_cast<TokenId>(idx);
        vocab_.add_token(tok, tid);

        // Control tokens → special_tokens list
        if (!data.token_types.empty() && idx < data.token_types.size()) {
            int32_t tt = data.token_types[idx];
            if (tt == 3 /*control*/ || tt == 4 /*user-defined*/) {
                if (std::find(special_tokens_.begin(), special_tokens_.end(), tok) == special_tokens_.end()) {
                    special_tokens_.push_back(tok);
                }
            }
        }
    }

    // The LLaMA SentencePiece vocabularies can also contain the GPT-2 byte
    // fallback marker Ġ, so prefer the declared GGUF tokenizer model over
    // token-presence heuristics.
    const bool has_sentencepiece_marker = vocab_.token_to_id.find("\xe2\x96\x81") != vocab_.token_to_id.end();
    if (data.tokenizer_model == "llama" || data.tokenizer_model == "spm" ||
        data.tokenizer_model == "sentencepiece") {
        is_gpt2_byte_level_ = false;
        is_sentencepiece_ = true;
    } else if (data.tokenizer_model == "gpt2" || data.tokenizer_model == "qwen2") {
        is_gpt2_byte_level_ =
            vocab_.token_to_id.find("\xc4\xa0") != vocab_.token_to_id.end() &&
            vocab_.token_to_id.find(" ") == vocab_.token_to_id.end();
        is_sentencepiece_ = false;
    } else {
        is_gpt2_byte_level_ = vocab_.token_to_id.find("\xc4\xa0") != vocab_.token_to_id.end() &&
                              vocab_.token_to_id.find(" ") == vocab_.token_to_id.end() &&
                              !has_sentencepiece_marker;
        is_sentencepiece_ = !is_gpt2_byte_level_ && has_sentencepiece_marker;
    }

    // Build merge table from BPE merges ("token_a token_b" pairs)
    for (size_t rank = 0; rank < data.merges.size(); ++rank) {
        const std::string &merge_str = data.merges[rank];
        size_t space = merge_str.find(' ');
        if (space == std::string::npos) {
            continue;
        }
        std::string t1 = merge_str.substr(0, space);
        std::string t2 = merge_str.substr(space + 1);
        auto it1 = vocab_.token_to_id.find(t1);
        auto it2 = vocab_.token_to_id.find(t2);
        if (it1 == vocab_.token_to_id.end() || it2 == vocab_.token_to_id.end()) {
            continue;
        }
        std::string combined = t1 + t2;
        auto itc = vocab_.token_to_id.find(combined);
        if (itc != vocab_.token_to_id.end()) {
            const std::pair<TokenId, TokenId> pair = {it1->second, it2->second};
            vocab_.merges[pair] = itc->second;
            vocab_.merge_ranks[pair] = rank;
        }
    }

    // Always register common control tokens as special
    auto try_add_special = [&](const std::string &token) {
        if (vocab_.token_to_id.find(token) != vocab_.token_to_id.end()) {
            if (std::find(special_tokens_.begin(), special_tokens_.end(), token) == special_tokens_.end()) {
                special_tokens_.push_back(token);
            }
        }
    };
    try_add_special("<|im_start|>");
    try_add_special("<|im_end|>");
    try_add_special("<|endoftext|>");
    try_add_special("<s>");
    try_add_special("</s>");
    try_add_special("<unk>");
    try_add_special("<pad>");

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const std::string &a, const std::string &b) { return a.length() > b.length(); });
}

}  // namespace serius