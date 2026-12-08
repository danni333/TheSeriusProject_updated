#pragma once

// Internal helpers shared between server.cpp (HTTP routes) and
// server_generation.cpp (prompt building, generation, streaming).
// Not part of the public API — do not include from outside src/server/.

#include <httplib.h>

#include <cstdint>
#include <deque>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "../infer/json_grammar.h"
#include "../infer/llama_inference.h"
#include "../infer/sampler.h"
#include "../tokenizer/bpe.h"
#include "../transformer/llama_model.h"
#include "../transformer/model.h"
#include "metrics.h"

namespace serius {
namespace server {

/// One entry of OpenAI `logprobs`: the sampled token plus its log
/// probability under the (temperature-scaled) model distribution, and the
/// `top_logprobs` most likely alternatives.
struct TokenLogprobAlt
{
    std::string token;
    std::vector<int> bytes;
    float logprob = 0.0f;
};

struct TokenLogprob
{
    std::string token;
    std::vector<int> bytes;
    float logprob = 0.0f;
    std::vector<TokenLogprobAlt> top_logprobs;
};

struct GenerationResult
{
    std::string text;
    size_t prompt_tokens = 0;
    size_t completion_tokens = 0;
    /// OpenAI-style finish reason: "stop" on EOS/stop token, "length" when
    /// max_new_tokens was reached first.
    std::string finish_reason = "stop";
    /// Per-generated-token logprobs, filled only when the request asked for
    /// them (logprobs:true). Aligned with the generated tokens, not bytes.
    std::vector<TokenLogprob> logprobs;
};

std::string extract_user_prompt(const nlohmann::json &body);
std::string build_chat_prompt(const nlohmann::json &body, bool chatml);

/// Parse the OpenAI "stop" field (string or array of strings); sets
/// types_ok=false on wrong JSON types.
std::vector<std::string> parse_stop_field(const nlohmann::json &body, bool &types_ok);

/// True when tokenized `prompt` + `max_new` exceeds the model's declared
/// context window (max_position_embeddings). False when the window is
/// unknown (0). Lets routes reject oversized requests with a 400 instead of
/// growing the KV cache without bound.
bool prompt_exceeds_context(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                            size_t max_new);

core::Tensor prefill_llama(const model::LLaMAModel &model, const std::vector<TokenId> &ids, infer::KVCache &cache,
                           std::vector<TokenId> *kv_ids);

nlohmann::json logprob_entry_to_json(const TokenLogprob &e);

// Shared generation helpers (implemented in server_generation.cpp), also
// used by the continuous-batching scheduler.
std::string sanitize_utf8(const std::string &s);
size_t find_stop_seq(const std::string &text, const std::vector<std::string> &stops);
bool is_stop_token(const BPETokenizer &tokenizer, int next_id, const std::string &tok_str);
void apply_openai_penalties(core::Tensor &logits, const std::vector<float> &counts, float frequency_penalty,
                            float presence_penalty);
int sample_next_token(const infer::Sampler &sampler, core::Tensor &logits, const std::vector<float> *counts,
                      float frequency_penalty, float presence_penalty, infer::JsonSchemaDecoder *grammar = nullptr);
TokenLogprob make_logprob_entry(const core::Tensor &logits, int chosen, int top_k, float temperature,
                                BPETokenizer &tokenizer);

/// OpenAI `response_format` support. json_object/json_schema are enforced
/// by JsonSchemaDecoder grammar-constrained decoding when a schema is
/// available (json_object -> {"type":"object"}), with the prompt hint +
/// output validation + one retry kept as a safety net. Schemas outside
/// the supported subset degrade to the permissive mask — never to a
/// rejection of valid output.
struct ResponseFormat
{
    enum class Kind { None, JsonObject, JsonSchema };
    Kind kind = Kind::None;
    std::string hint;
    /// Compiled grammar input: {"type":"object"} for json_object, the
    /// inner "schema" object for json_schema (null when absent/invalid).
    nlohmann::json schema = nullptr;
};

/// Parse the `response_format` request field. Returns false and fills `err`
/// on an unsupported/invalid type.
bool parse_response_format(const nlohmann::json &body, ResponseFormat &out, std::string &err);

/// Apply the JSON hint to a chat request body: injects a system message
/// when the transcript renders as ChatML, appends the hint to the rendered
/// prompt otherwise. `body` is not modified.
std::string prompt_with_response_format(const nlohmann::json &body, bool chatml, const ResponseFormat &rf);

/// True when `text` is usable JSON output: parses successfully (after
/// stripping markdown fences); for json_object it must be a JSON object.
bool json_output_valid(const std::string &text, bool require_object);

/// Prompt suffix asking the model to correct a non-JSON previous answer.
std::string json_retry_suffix(bool chatml);

struct CompletionBatchSpec
{
    std::string prompt;
    std::string fallback_prompt;
    std::string requested_model;
    std::string req_id;
    size_t max_new = 0;
    float temp = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    uint64_t seed = 0;
    std::vector<std::string> stop;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int top_logprobs = -1;
    bool prepend_bos = true;
    bool is_chatml = false;
    bool include_usage = false;
    uint64_t timeout_ms = 0;
    int n_choices = 1;
    ResponseFormat response_format;
};

/// Incremental SSE formatter for chat.completion.chunk streams: owns the
/// stop-sequence holdback, UTF-8 emit buffering and per-token logprob
/// alignment that used to live inside stream_llama. Shared by the
/// synchronous path and the continuous-batching scheduler so both emit
/// byte-identical chunks.
class ChatSseFormatter
{
   public:
    ChatSseFormatter(std::string req_id, std::string model_name, std::vector<std::string> stop, bool include_usage,
                     bool want_logprobs, int choice_index = 0, bool emit_done = true);

    /// The opening role-assistant chunk.
    std::string intro() const;

    /// Feed one ACCEPTED generated token (EOS/stop tokens are filtered by
    /// the caller). `lp` is its logprob entry or nullptr. Returns the SSE
    /// chunk to emit now ("" when holdback/UTF-8 buffering withheld it).
    /// Sets stopped() when a stop sequence truncated the output.
    std::string feed(const std::string &tok_str, const TokenLogprob *lp);

    bool stopped() const { return stopped_; }
    size_t completion_tokens() const { return completion_tokens_; }

    /// Flush held-back text, then emit finish chunk + optional usage chunk
    /// + [DONE]. Returns the concatenated SSE payload.
    std::string finish(const char *finish_reason, size_t prompt_tokens);

   private:
    /// Wrap `text` (already emitted bytes) into a delta chunk, attaching
    /// any logprob entries fully covered by it. "" when text is empty.
    std::string delta_chunk(const std::string &text);

    std::string req_id_;
    std::string model_name_;
    int64_t created_ = 0;
    std::vector<std::string> stop_;
    size_t holdback_ = 0;
    bool include_usage_ = false;
    bool want_logprobs_ = false;
    int choice_index_ = 0;
    bool emit_done_ = true;
    std::string pending_;
    std::deque<std::pair<std::string, TokenLogprob>> lp_pending_;
    size_t completion_tokens_ = 0;
    bool stopped_ = false;
};

GenerationResult generate_llama(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                                size_t max_new_tokens, const infer::Sampler &sampler, infer::KVCache &cache,
                                InferenceMetrics *metrics, std::vector<TokenId> *kv_ids = nullptr,
                                bool prepend_bos = true, const std::vector<std::string> &stop = {},
                                float frequency_penalty = 0.0f, float presence_penalty = 0.0f, int top_logprobs = -1,
                                const nlohmann::json *json_schema = nullptr);

void stream_llama(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                  size_t max_new_tokens, const infer::Sampler &sampler, infer::KVCache &cache,
                  const std::string &req_id, const std::string &model_name, httplib::DataSink &sink,
                  InferenceMetrics *metrics, std::vector<TokenId> *kv_ids = nullptr, bool prepend_bos = true,
                  const std::vector<std::string> &stop = {}, bool include_usage = false, float frequency_penalty = 0.0f,
                  float presence_penalty = 0.0f, int top_logprobs = -1, const nlohmann::json *json_schema = nullptr,
                  int choice_index = 0, bool emit_done = true, size_t *out_prompt_tokens = nullptr,
                  size_t *out_completion_tokens = nullptr);

GenerationResult generate_transformer(const model::TransformerModel &model, BPETokenizer &tokenizer,
                                      const std::string &prompt, size_t max_new_tokens, const infer::Sampler &sampler,
                                      InferenceMetrics *metrics);

void stream_transformer(const model::TransformerModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                        size_t max_new_tokens, const infer::Sampler &sampler, const std::string &req_id,
                        const std::string &model_name, httplib::DataSink &sink, InferenceMetrics *metrics);

GenerationResult fallback_generation(const std::string &prompt);

void stream_fallback(const std::string &content, const std::string &req_id, const std::string &model_name,
                     httplib::DataSink &sink);

}  // namespace server
}  // namespace serius
