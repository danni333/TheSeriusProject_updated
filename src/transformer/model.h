#pragma once

#include <vector>

#include "../autograd/node.h"
#include "block.h"
#include "layernorm.h"
#include "positional.h"

namespace serius {
namespace model {

using core::Tensor;
using core::autograd::Node;

struct MoEConfig
{
    bool enabled = false;
    size_t num_experts = 0;
    size_t top_k = 0;
    size_t shared_experts = 1;
    float load_balance_alpha = 0.01f;
    bool load_balance = true;
};

struct ModelConfig
{
    static constexpr size_t DEFAULT_VOCAB_SIZE = 32000;
    static constexpr size_t DEFAULT_D_MODEL = 512;
    static constexpr size_t DEFAULT_N_HEADS = 8;
    static constexpr size_t DEFAULT_N_LAYERS = 6;
    static constexpr size_t DEFAULT_D_FF = 2048;
    static constexpr size_t DEFAULT_MAX_SEQ_LEN = 512;

    size_t vocab_size = DEFAULT_VOCAB_SIZE;
    size_t d_model = DEFAULT_D_MODEL;
    size_t n_heads = DEFAULT_N_HEADS;
    size_t n_kv_heads = DEFAULT_N_HEADS;  // KV heads (for GQA), defaults to n_heads
    size_t head_dim = 0;                  // 0 = d_model / n_heads
    size_t n_layers = DEFAULT_N_LAYERS;
    size_t d_ff = DEFAULT_D_FF;
    size_t max_seq_len = DEFAULT_MAX_SEQ_LEN;
    size_t rope_dimension_count = 0;  // 0 = full head_dim
    float rope_theta = 10000.0f;
    float rms_norm_eps = 1e-5f;

    // Architecture family (parsed from GGUF general.architecture).
    // Mirrors serius::model::ModelArchitecture in llama_model.h.
    int architecture = 0;          // 0=kLlama, 1=kGemma, 2=kMistral, 3=kPhi, 4=kMoE
    size_t sliding_window_size = 0;   // 0 = full context attention
    float attention_softcap = 0.0f;   // 0 = disabled (Gemma ~30.0)
    float logit_softcap = 0.0f;       // 0 = disabled (Gemma ~30.0)
    float embedding_scale = 1.0f;     // Gemma scales embeddings by sqrt(d_model)
    float norm_weight_offset = 0.0f; // Gemma RMSNorm applies (1 + weight)
    bool partial_rotary = false;      // Phi: RoPE only on a subset of dims
    bool layernorm = false;           // true -> LayerNorm (with beta) vs RMSNorm
    bool moe_enabled = false;
    size_t num_experts = 0;
    size_t top_k = 0;
    size_t moe_expert_intermediate_size = 0;
    size_t moe_shared_intermediate_size = 0;
    size_t shared_experts = 1;
    float load_balance_alpha = 0.01f;
    bool load_balance = true;
    MoEConfig moe;

    bool has_moe() const { return moe_enabled && num_experts > 0 && top_k > 0 && top_k <= num_experts; }

    void normalize_moe()
    {
        if (moe.enabled && !moe_enabled) {
            moe_enabled = true;
        }
        if (num_experts == 0 && moe.num_experts > 0) {
            num_experts = moe.num_experts;
        }
        if (top_k == 0 && moe.top_k > 0) {
            top_k = moe.top_k;
        }
        if (shared_experts == 1 && moe.shared_experts != 1) {
            shared_experts = moe.shared_experts;
        }
        if (load_balance_alpha == 0.01f && moe.load_balance_alpha != 0.01f) {
            load_balance_alpha = moe.load_balance_alpha;
        }
        if (load_balance && !moe.load_balance) {
            load_balance = false;
        }

        moe.enabled = moe_enabled;
        moe.num_experts = num_experts;
        moe.top_k = top_k;
        moe.shared_experts = shared_experts;
        moe.load_balance_alpha = load_balance_alpha;
        moe.load_balance = load_balance;
    }
};

class PagedKVCache;

class TransformerModel
{
   public:
    explicit TransformerModel(const ModelConfig &config);
    ~TransformerModel();

    /// Forward pass
    /// Input: token indices as flat array of size seq_len (stored in a Node of shape {seq_len})
    /// Returns: logits of shape (seq_len, vocab_size) as Node*
    Node *forward(Node *token_ids, std::vector<PagedKVCache *> *caches = nullptr) const;

    /// Retrieve all trainable parameters
    std::vector<Node *> parameters() const;

    // Parameters
    Node *embedding;  // (vocab_size, d_model)
    std::vector<TransformerBlock *> blocks;
    LayerNorm *final_norm;
    Node *output_proj;  // (d_model, vocab_size)

   private:
    ModelConfig config_;

    struct EmbeddingDims
    {
        bool is_batched;
        size_t batch_size;
        size_t seq_len;
    };

    Node *embedding_lookup(Node *token_ids) const;
    void do_copy_embedding(const Tensor &ids, const EmbeddingDims &dims, Tensor &hidden_data) const;
    void do_embedding_backward(Node *token_ids, const EmbeddingDims &dims, Node *hidden) const;
};

}  // namespace model
}  // namespace serius
