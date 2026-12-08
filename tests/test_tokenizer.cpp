#include <gtest/gtest.h>

#include <filesystem>

#include "io/gguf_loader.h"
#include "tokenizer/bpe.h"

namespace serius {
namespace test {

TEST(TokenizerTest, BasicInit)
{
    BPETokenizer tokenizer;
    EXPECT_EQ(tokenizer.vocab_size(), 256 + 4);
    EXPECT_EQ(tokenizer.get_token(BPETokenizer::PAD_ID), "<PAD>");
}

TEST(TokenizerTest, TrainAndEncode)
{
    BPETokenizer tokenizer;
    std::string text = "abababacacac";
    tokenizer.train(text, 265);  // Add some merges

    auto ids = tokenizer.encode("abac");
    EXPECT_FALSE(ids.empty());
    EXPECT_LT(ids.size(), 4);  // Should have merged some
    for (int id : ids) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, tokenizer.vocab_size());
    }
    // Encoding must be deterministic
    EXPECT_EQ(tokenizer.encode("abac"), ids);

    std::string decoded = tokenizer.decode(ids);
    EXPECT_EQ(decoded, "abac");
}

TEST(TokenizerTest, RoundTrip)
{
    BPETokenizer tokenizer;
    std::string text = "the quick brown fox jumps over the lazy dog";
    tokenizer.train(text, 300);

    std::string test_str = "the fox is quick";
    auto ids = tokenizer.encode(test_str);
    EXPECT_EQ(tokenizer.decode(ids), test_str);
}

TEST(TokenizerTest, SpecialTokens)
{
    BPETokenizer tokenizer;
    EXPECT_EQ(tokenizer.get_id("<PAD>"), BPETokenizer::PAD_ID);
    EXPECT_EQ(tokenizer.get_id("<BOS>"), BPETokenizer::BOS_ID);
    EXPECT_EQ(tokenizer.get_id("<EOS>"), BPETokenizer::EOS_ID);
}

TEST(TokenizerTest, KeepsChatTemplateFromGguf)
{
    io::GGUFTokenizerData data;
    data.valid = true;
    data.tokens = {"<｜begin_of_sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"};
    data.token_types = {3, 3, 3, 3};
    data.bos_token_id = 0;
    data.eos_token_id = 3;
    data.chat_template =
        "{{ bos_token }}{{ messages[0]['content'] }}<｜User｜><｜Assistant｜><｜end▁of▁sentence｜>";

    BPETokenizer tokenizer;
    tokenizer.load_from_gguf(data);

    EXPECT_EQ(tokenizer.chat_template(), data.chat_template);
    EXPECT_EQ(tokenizer.get_token(tokenizer.bos_id()), data.tokens[0]);
    EXPECT_EQ(tokenizer.get_id(data.tokens[1]), 1);
    EXPECT_EQ(tokenizer.get_id(data.tokens[2]), 2);
    EXPECT_EQ(tokenizer.get_id(data.tokens[3]), 3);
}

TEST(TokenizerTest, GgufBpeUsesMergeOrderInsteadOfTokenIds)
{
    io::GGUFTokenizerData data;
    data.valid = true;
    data.tokens = {"<unk>", "a", "b", "c", "ab", "bc", "\xc4\xa0"};
    data.merges = {"b c", "a b"};

    BPETokenizer tokenizer;
    tokenizer.load_from_gguf(data);

    EXPECT_EQ(tokenizer.encode("abc"), (std::vector<TokenId>{1, 5}));
}

TEST(TokenizerTest, LlamaGgufPrefersSentencepieceOverByteFallbackMarker)
{
    io::GGUFTokenizerData data;
    data.valid = true;
    data.tokenizer_model = "llama";
    data.tokens = {"<unk>", "user", "\n", "What", "▁is", "▁", "2", "▁plus", "?", "<start_of_turn>",
                   "<end_of_turn>", "Ġ"};
    data.token_types.resize(data.tokens.size(), 1);
    data.token_types[9] = 3;
    data.token_types[10] = 3;

    BPETokenizer tokenizer;
    tokenizer.load_from_gguf(data);

    EXPECT_EQ(tokenizer.encode("<start_of_turn>user\nWhat is 2?<end_of_turn>"),
              (std::vector<TokenId>{9, 1, 2, 3, 4, 5, 6, 8, 10}));
}

TEST(TokenizerTest, SaveLoad)
{
    BPETokenizer tokenizer;
    tokenizer.train("hello world hello", 265);

    std::string path = "test_vocab.json";
    tokenizer.save(path);

    BPETokenizer tokenizer2;
    tokenizer2.load(path);

    EXPECT_EQ(tokenizer.vocab_size(), tokenizer2.vocab_size());
    EXPECT_EQ(tokenizer.encode("hello"), tokenizer2.encode("hello"));

    std::filesystem::remove(path);
}
}  // namespace test
}  // namespace serius
