#pragma once

#include <memory>
#include <string>
#include <vector>

#include "../autograd/node.h"
#include "../distributed/context.h"
#include "../quant/quant_weight.h"
#include "positional.h"

namespace serius {
namespace model {

constexpr size_t DEFAULT_VOCAB_SIZE = 32000;
constexpr size_t DEFAULT_HIDDEN_SIZE = 2048;
constexpr size_t DEFAULT_NUM_HEADS = 32;
constexpr size_t DEFAULT_NUM_LAYERS = 22;
constexpr size_t DEFAULT_INTERMEDIATE_SIZE = 5632;
constexpr size_t DEFAULT_MAX_POS = 2048;
constexpr float EPSILON_DEFAULT = 1e-5F;
constexpr float ROPE_THETA_DEFAULT = 10000.0F;

enum class ModelArchitecture
{
    kLlama,   // LLaMA 2/3, Qwen2/2.5
    kGemma,   // Gemma: GeLU MLP
    kMistral, // Mistral: sliding-window attention
    kPhi,     // Phi-3: fused QKV/MLP weights and configurable rotary dimensions
    kMoE,     // Mixtral/Qwen-MoE/DeepSeek: routed expert MLP
    kGemma2,  // Gemma 2: GeGLU, dual residual norms and alternating attention windows
};

/// LLaMA/HuggingFace config (config.json from HF).
struct LLamaConfig
{
    size_t vocab_size = DEFAULT_VOCAB_SIZE;
    size_t hidden_size = DEFAULT_HIDDEN_SIZE;
    size_t num_attention_heads = DEFAULT_NUM_HEADS;
    size_t num_key_value_heads = DEFAULT_NUM_HEADS;  // GQA if < num_attention_heads
    size_t num_hidden_layers = DEFAULT_NUM_LAYERS;
    size_t intermediate_size = DEFAULT_INTERMEDIATE_SIZE;
    size_t head_dim = 0;  // 0 = hidden_size / num_attention_heads
    size_t max_position_embeddings = DEFAULT_MAX_POS;
    size_t rotary_dimension_count = 0;  // 0 = full head_dim
    float rms_norm_eps = EPSILON_DEFAULT;
    float rope_theta = ROPE_THETA_DEFAULT;

    ModelArchitecture architecture = ModelArchitecture::kLlama;
    size_t sliding_window_size = 0;   // 0 = attention su tutto il contesto
    float attention_softcap = 0.0f;   // 0 = disabilitato (Gemma ~30.0)
    float logit_softcap = 0.0f;       // 0 = disabilitato (Gemma ~30.0)
    float embedding_scale = 1.0f;     // Gemma scala gli embedding per sqrt(d_model)
    float norm_weight_offset = 0.0f;  // Gemma RMSNorm applies (1 + weight)
    bool partial_rotary = false;      // Phi: RoPE solo su un sotto-insieme di dimensioni
    bool layernorm = false;           // true → LayerNorm (con beta) invece di RMSNorm
    bool moe_enabled = false;
    size_t num_experts = 0;
    size_t moe_top_k = 0;
    size_t moe_expert_intermediate_size = 0;
    size_t moe_shared_intermediate_size = 0;
};

inline size_t attention_head_dim(const LLamaConfig &config)
{
    return config.head_dim > 0
               ? config.head_dim
               : (config.num_attention_heads > 0 ? config.hidden_size / config.num_attention_heads : 0);
}

/// One LLaMA decoder layer: RMSNorm, Q/K/V/O attention, RMSNorm, MLP (gate/up/down + SiLU).
class LLaMABlock
{
   public:
    LLaMABlock(const LLamaConfig &config,
               const distributed::DistributedTopology &topology = distributed::DistributedTopology::single_node(),
               bool defer_dense_params = false, size_t layer_idx = 0);
    ~LLaMABlock();

    core::autograd::Node *forward(core::autograd::Node *input, size_t pos_offset = 0) const;

    void set_device(hal::DeviceType device) const;

    size_t hidden_size() const { return hidden_size_; }
    size_t n_heads() const { return n_heads_; }
    size_t n_kv_heads() const { return n_kv_heads_; }
    size_t head_dim() const { return head_dim_; }
    const distributed::DistributedTopology &topology() const { return topology_; }

    std::unique_ptr<core::autograd::Node> input_layernorm_weight;
    std::unique_ptr<core::autograd::Node> q_proj;
    std::unique_ptr<core::autograd::Node> k_proj;
    std::unique_ptr<core::autograd::Node> v_proj;
    /// Optional Q/K/V projection biases (Qwen2/Qwen2.5, some CodeLlama).
    /// Zero-filled for architectures without attention bias.
    std::unique_ptr<core::autograd::Node> q_bias;
    std::unique_ptr<core::autograd::Node> k_bias;
    std::unique_ptr<core::autograd::Node> v_bias;
    std::unique_ptr<core::autograd::Node> o_proj;
    std::unique_ptr<core::autograd::Node> post_attention_layernorm_weight;
    std::unique_ptr<core::autograd::Node> pre_feedforward_layernorm_weight;
    std::unique_ptr<core::autograd::Node> post_feedforward_layernorm_weight;
    std::unique_ptr<core::autograd::Node> gate_proj;
    std::unique_ptr<core::autograd::Node> up_proj;
    std::unique_ptr<core::autograd::Node> down_proj;

    /// Optional packed-quantized copies of the projection weights, populated
    /// by the GGUF loader. Used by the M==1 decode path (matvec_q); the FP32
    /// Node params above remain the source of truth for training/prefill.
    quant::QuantWeight q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
    quant::QuantWeight moe_router_w;
    std::vector<quant::QuantWeight> moe_gate_exps_w;
    std::vector<quant::QuantWeight> moe_up_exps_w;
    std::vector<quant::QuantWeight> moe_down_exps_w;
    core::Tensor moe_router_dense;
    core::Tensor moe_gate_exps_dense;
    core::Tensor moe_up_exps_dense;
    core::Tensor moe_down_exps_dense;
    core::Tensor moe_shared_gate;
    /// Fused q|k|v and gate|up row-concatenated weights (same type/in/row_bytes)
    /// for fewer, larger GEMV calls in the decode path.
    quant::QuantWeight qkv_w, gate_up_w;

    /// Dense FP16 fused weights [in, out_q+out_k+out_v] and [in, gate+up] kept
    /// on GPU for the single-token decode path (fewer, larger cuBLAS calls).
    /// Populated by the chat CLI; empty tensors fall back to separate matmuls.
    core::Tensor qkv_fused;
    core::Tensor gate_up_fused;

   private:
    size_t hidden_size_;
    size_t n_heads_;
    size_t n_kv_heads_;
    size_t head_dim_;
    float rms_norm_eps_;
    float rope_theta_;
    ModelArchitecture architecture_;
    size_t sliding_window_size_;
    float attention_softcap_;
    float logit_softcap_;
    float embedding_scale_;
    bool partial_rotary_;
    bool layernorm_;
    float norm_weight_offset_;
    size_t rotary_dimension_count_;
    size_t layer_idx_;
    distributed::DistributedTopology topology_;
};

/// Full LLaMA model compatible with HuggingFace LLaMA/LLaMA2/TinyLlama.
class LLaMAModel
{
   public:
    /// defer_dense_params: allocate the big projection params empty — the
    /// GGUF packed-only loader fills the packed QuantWeights instead, so the
    /// ~4 B/param FP32 copies are never needed. Inference-only; do NOT use
    /// for training or dense (safetensors) weight loads.
    explicit LLaMAModel(const LLamaConfig &config,
                        const distributed::DistributedTopology &topology =
                            distributed::DistributedTopology::single_node(),
                        bool defer_dense_params = false);
    ~LLaMAModel();

    /// Forward: token_ids (shape [seq_len]) -> logits [seq_len, vocab_size].
    core::autograd::Node *forward(core::autograd::Node *token_ids) const;

    void set_device(hal::DeviceType device) const;

    const LLamaConfig &config() const { return config_; }
    const distributed::DistributedTopology &topology() const { return topology_; }
    core::autograd::Node *embed_tokens() { return embed_tokens_.get(); }
    core::autograd::Node *norm_weight() { return norm_weight_.get(); }
    core::autograd::Node *lm_head() { return lm_head_.get(); }
    core::autograd::Node *embed_tokens() const { return embed_tokens_.get(); }
    core::autograd::Node *norm_weight() const { return norm_weight_.get(); }
    core::autograd::Node *lm_head() const { return lm_head_.get(); }
    const std::vector<std::unique_ptr<LLaMABlock>> &layers() const { return layers_; }

    core::autograd::Node *embed_tokens_raw() const { return embed_tokens_.get(); }

    /// Transposed lm_head [vocab, hidden] for fast row-major GEMV inference.
    /// Empty until populated by the weight loader; inference falls back to
    /// the regular matmul path when unset.
    core::Tensor &lm_head_t() { return lm_head_t_; }
    const core::Tensor *lm_head_t() const { return lm_head_t_.size() > 0 ? &lm_head_t_ : nullptr; }

    /// Optional packed-quantized lm_head [vocab rows x hidden cols] for the
    /// fast decode GEMV. Populated by the GGUF loader when available.
    quant::QuantWeight &lm_head_q() { return lm_head_q_; }
    const quant::QuantWeight *lm_head_q() const { return lm_head_q_.valid() ? &lm_head_q_ : nullptr; }

    /// Optional FP32 lm_head [hidden, vocab] kept on GPU for high-precision
    /// logits when the rest of the model runs in a reduced precision.
    core::Tensor &lm_head_fp32() { return lm_head_fp32_; }
    const core::Tensor *lm_head_fp32() const { return lm_head_fp32_.size() > 0 ? &lm_head_fp32_ : nullptr; }

    /// Optional FP16 lm_head [vocab, hidden] (transposed) for the cuBLAS
    /// mixed-precision logits GEMV.
    core::Tensor &lm_head_fp16_t() { return lm_head_fp16_t_; }
    const core::Tensor *lm_head_fp16_t() const { return lm_head_fp16_t_.size() > 0 ? &lm_head_fp16_t_ : nullptr; }

   private:
    LLamaConfig config_;
    distributed::DistributedTopology topology_;
    std::unique_ptr<core::autograd::Node> embed_tokens_;
    std::vector<std::unique_ptr<LLaMABlock>> layers_;
    std::unique_ptr<core::autograd::Node> norm_weight_;
    std::unique_ptr<core::autograd::Node> lm_head_;
    core::Tensor lm_head_t_;
    core::Tensor lm_head_fp32_;
    core::Tensor lm_head_fp16_t_;
    quant::QuantWeight lm_head_q_;
};

}  // namespace model
}  // namespace serius
