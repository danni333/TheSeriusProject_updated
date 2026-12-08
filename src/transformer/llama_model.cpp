#include "llama_model.h"

#include <cmath>
#include <string>
#include <vector>

#include "../autograd/ops.h"
#include "../attention/sliding_window.h"

namespace serius {
namespace model {

using core::Tensor;
using core::autograd::Node;

namespace {
constexpr float ATTENTION_MASK_VAL = -1e9F;
}  // namespace

using core::autograd::ops::add;
using core::autograd::ops::contiguous;
using core::autograd::ops::fused_masked_softmax;
using core::autograd::ops::gelu;
using core::autograd::ops::matmul;
using core::autograd::ops::mul_scalar;
using core::autograd::ops::reshape;
using core::autograd::ops::rmsnorm;
using core::autograd::ops::rope;
using core::autograd::ops::silu;
using core::autograd::ops::transpose;

namespace {

/**
 * @brief Creates a parameter node with zeros.
 */
std::unique_ptr<Node> make_param(const std::vector<size_t> &shape, const std::string &param_name,
                                 bool defer_alloc = false)
{
    // defer_alloc: leave the tensor empty — used by packed-only GGUF loads
    // where the dense FP32 projection copy is never needed (decode runs on
    // the packed QuantWeight). Saves ~4 B/param of peak host RAM, which is
    // what makes >~6B models loadable on 24 GB machines.
    Tensor tensor_data = defer_alloc ? Tensor() : Tensor(shape);
    if (!defer_alloc) {
        tensor_data.zeros();
    }
    // Inference-only model: skip the grad buffer Node would otherwise
    // allocate at param size — it doubles host RAM for zero benefit
    // (LLaMAModel is never trained through the autograd Trainer).
    auto param_node = std::make_unique<Node>(std::move(tensor_data), false);
    param_node->name = param_name;
    return param_node;
}

}  // namespace

// --- LLaMABlock ---

LLaMABlock::LLaMABlock(const LLamaConfig &config, const distributed::DistributedTopology &topology,
                       bool defer_dense_params, size_t layer_idx)
    : hidden_size_(config.hidden_size),
      n_heads_(config.num_attention_heads),
      n_kv_heads_(config.num_key_value_heads),
      head_dim_(attention_head_dim(config)),
      rms_norm_eps_(config.rms_norm_eps),
      rope_theta_(config.rope_theta),
      architecture_(config.architecture),
      sliding_window_size_(config.sliding_window_size),
      attention_softcap_(config.attention_softcap),
      logit_softcap_(config.logit_softcap),
      embedding_scale_(config.embedding_scale),
      partial_rotary_(config.partial_rotary),
      layernorm_(config.layernorm),
      norm_weight_offset_(config.norm_weight_offset),
      rotary_dimension_count_(config.rotary_dimension_count),
      layer_idx_(layer_idx),
      topology_(topology)
{
    const size_t tp_size = static_cast<size_t>(topology_.tp_size);
    const size_t local_n_heads = n_heads_ / tp_size;
    const size_t local_n_kv_heads = n_kv_heads_ / tp_size;
    const size_t local_n_q = local_n_heads * head_dim_;
    const size_t local_n_kv = local_n_kv_heads * head_dim_;
    const size_t shared_intermediate_size =
        config.moe_enabled && config.moe_shared_intermediate_size > 0
            ? config.moe_shared_intermediate_size
            : config.intermediate_size;
    const size_t local_inter = shared_intermediate_size / tp_size;

    input_layernorm_weight = make_param({hidden_size_}, "input_layernorm");
    q_proj = make_param({hidden_size_, local_n_q}, "q_proj", defer_dense_params);
    k_proj = make_param({hidden_size_, local_n_kv}, "k_proj", defer_dense_params);
    v_proj = make_param({hidden_size_, local_n_kv}, "v_proj", defer_dense_params);
    q_bias = make_param({local_n_q}, "q_bias");
    k_bias = make_param({local_n_kv}, "k_bias");
    v_bias = make_param({local_n_kv}, "v_bias");
    o_proj = make_param({local_n_q, hidden_size_}, "o_proj", defer_dense_params);
    post_attention_layernorm_weight = make_param({hidden_size_}, "post_attention_layernorm");
    pre_feedforward_layernorm_weight = make_param({hidden_size_}, "pre_feedforward_layernorm");
    post_feedforward_layernorm_weight = make_param({hidden_size_}, "post_feedforward_layernorm");
    gate_proj = make_param({hidden_size_, local_inter}, "gate_proj", defer_dense_params);
    up_proj = make_param({hidden_size_, local_inter}, "up_proj", defer_dense_params);
    down_proj = make_param({local_inter, hidden_size_}, "down_proj", defer_dense_params);
}

LLaMABlock::~LLaMABlock() = default;

Node *LLaMABlock::forward(Node *input, size_t pos_offset) const
{
    using namespace core::autograd::ops;
    const size_t seq_len = input->data.shape()[0];

    // Pre-attention norm (Gemma/Mistral/Phi/LLaMA all use RMSNorm)
    Node *normed = rmsnorm(input, input_layernorm_weight.get(), rms_norm_eps_, norm_weight_offset_);
    Node *query_node = matmul(normed, q_proj.get());
    Node *key_node = matmul(normed, k_proj.get());
    Node *value_node = matmul(normed, v_proj.get());
    if (q_bias) {
        query_node = add(query_node, q_bias.get());
    }
    if (k_bias) {
        key_node = add(key_node, k_bias.get());
    }
    if (v_bias) {
        value_node = add(value_node, v_bias.get());
    }

    RoPEResult rope_out = rope(query_node, key_node, head_dim_, rope_theta_, pos_offset);
    query_node = rope_out.queries;
    key_node = rope_out.keys;

    Node *query_rs = reshape(query_node, {seq_len, n_heads_, head_dim_});
    Node *key_rs = reshape(key_node, {seq_len, n_kv_heads_, head_dim_});
    Node *value_rs = reshape(value_node, {seq_len, n_kv_heads_, head_dim_});
    query_rs = contiguous(transpose(query_rs, 0, 1));
    key_rs = contiguous(transpose(key_rs, 0, 1));
    value_rs = contiguous(transpose(value_rs, 0, 1));

    if (n_kv_heads_ < n_heads_) {
        const size_t num_rep = n_heads_ / n_kv_heads_;
        Tensor k_expanded({n_heads_, seq_len, head_dim_});
        Tensor v_expanded({n_heads_, seq_len, head_dim_});
        for (size_t head_idx = 0; head_idx < n_heads_; ++head_idx) {
            const size_t src_idx = head_idx / num_rep;
            for (size_t seq_idx = 0; seq_idx < seq_len; ++seq_idx) {
                for (size_t dim_idx = 0; dim_idx < head_dim_; ++dim_idx) {
                    k_expanded.at(head_idx, seq_idx, dim_idx) = key_rs->data.at(src_idx, seq_idx, dim_idx);
                    v_expanded.at(head_idx, seq_idx, dim_idx) = value_rs->data.at(src_idx, seq_idx, dim_idx);
                }
            }
        }
        delete key_rs;
        delete value_rs;
        key_rs = new Node(std::move(k_expanded));
        value_rs = new Node(std::move(v_expanded));
    }

    Node *key_transposed = transpose(key_rs, 1, 2);
    Node *scores = matmul(query_rs, key_transposed);
    const float attention_scale = 1.0F / std::sqrt(static_cast<float>(head_dim_));

    // Causal mask; sliding-window mask for Mistral/Gemma sliding layers
    const size_t window_size =
        architecture_ == ModelArchitecture::kGemma2 && (layer_idx_ % 2 != 0) ? 0 : sliding_window_size_;
    core::Tensor causal_mask({seq_len, seq_len});
    for (size_t r_idx = 0; r_idx < seq_len; ++r_idx) {
        const size_t window_start = attention::sliding_window_start(r_idx, window_size);
        for (size_t c_idx = 0; c_idx < seq_len; ++c_idx) {
            bool causal = c_idx > r_idx;
            bool sliding = c_idx < window_start;
            causal_mask.at(r_idx, c_idx) = (causal || sliding) ? ATTENTION_MASK_VAL : 0.0F;
        }
    }
    Node *probs = fused_masked_softmax(scores, causal_mask, attention_scale);
    Node *context = matmul(probs, value_rs);
    context = contiguous(transpose(context, 0, 1));
    context = reshape(context, {seq_len, n_heads_ * head_dim_});
    Node *attn_out = matmul(context, o_proj.get());
    if (architecture_ == ModelArchitecture::kGemma2) {
        attn_out = rmsnorm(attn_out, post_attention_layernorm_weight.get(), rms_norm_eps_, norm_weight_offset_);
    }
    Node *res1 = add(input, attn_out);

    Node *normed2 = architecture_ == ModelArchitecture::kGemma2
                        ? rmsnorm(res1, pre_feedforward_layernorm_weight.get(), rms_norm_eps_, norm_weight_offset_)
                        : rmsnorm(res1, post_attention_layernorm_weight.get(), rms_norm_eps_, norm_weight_offset_);

    // MLP: Gemma uses a non-gated GeLU MLP; LLaMA/Mistral/Phi use gated SwiGLU (SiLU).
    if (architecture_ == ModelArchitecture::kGemma) {
        Node *up_node = matmul(normed2, up_proj.get());
        up_node = gelu(up_node);
        Node *mlp_out = matmul(up_node, down_proj.get());
        return add(res1, mlp_out);
    }

    Node *gate = matmul(normed2, gate_proj.get());
    Node *up_node = matmul(normed2, up_proj.get());
    gate = architecture_ == ModelArchitecture::kGemma2 ? gelu(gate) : silu(gate);
    Tensor gate_up_t(gate->data.shape());
    for (size_t i = 0; i < gate->data.size(); ++i) {
        gate_up_t[i] = gate->data[i] * up_node->data[i];
    }
    Node *gate_up = new Node(std::move(gate_up_t));
    gate_up->requires_grad = false;
    Node *mlp_out = matmul(gate_up, down_proj.get());
    if (architecture_ == ModelArchitecture::kGemma2) {
        mlp_out = rmsnorm(mlp_out, post_feedforward_layernorm_weight.get(), rms_norm_eps_, norm_weight_offset_);
    }
    return add(res1, mlp_out);
}

void LLaMABlock::set_device(hal::DeviceType device) const
{
    input_layernorm_weight->data.set_device(device);
    q_proj->data.set_device(device);
    k_proj->data.set_device(device);
    v_proj->data.set_device(device);
    if (q_bias) {
        q_bias->data.set_device(device);
    }
    if (k_bias) {
        k_bias->data.set_device(device);
    }
    if (v_bias) {
        v_bias->data.set_device(device);
    }
    o_proj->data.set_device(device);
    post_attention_layernorm_weight->data.set_device(device);
    pre_feedforward_layernorm_weight->data.set_device(device);
    post_feedforward_layernorm_weight->data.set_device(device);
    gate_proj->data.set_device(device);
    up_proj->data.set_device(device);
    down_proj->data.set_device(device);
}

// --- LLaMAModel ---

LLaMAModel::LLaMAModel(const LLamaConfig &config, const distributed::DistributedTopology &topology,
                       bool defer_dense_params)
    : config_(config), topology_(topology), embed_tokens_(nullptr), norm_weight_(nullptr), lm_head_(nullptr)
{
    const size_t pp_size = static_cast<size_t>(topology.pp_size);
    const size_t pp_rank = static_cast<size_t>(topology.pp_rank);
    const size_t layers_per_stage = config.num_hidden_layers / pp_size;

    const size_t start_layer = pp_rank * layers_per_stage;
    size_t end_layer = start_layer + layers_per_stage;
    if (pp_rank == pp_size - 1) {  // Final stage takes any remainder
        end_layer = config.num_hidden_layers;
    }

    if (pp_rank == 0) {
        embed_tokens_ = make_param({config.vocab_size, config.hidden_size}, "embed_tokens");
    }

    // Only instantiate blocks assigned to this pipeline stage
    for (size_t i = start_layer; i < end_layer; ++i) {
        layers_.push_back(std::make_unique<LLaMABlock>(config, topology, defer_dense_params, i));
    }

    if (pp_rank == pp_size - 1) {
        norm_weight_ = make_param({config.hidden_size}, "norm");
        lm_head_ = make_param({config.hidden_size, config.vocab_size}, "lm_head");  // (d_model, vocab)
    }
}

LLaMAModel::~LLaMAModel() = default;

core::autograd::Node *LLaMAModel::forward(core::autograd::Node *token_ids) const
{
    // Auto-grad pipeline parallelism is not officially supported by this test forward layer yet.
    // Use llama_forward_inference for real usage.
    using namespace core::autograd::ops;

    // Fallback logic for single stage to keep tests passing:
    const core::Tensor &ids_tensor = token_ids->data;
    const size_t seq_len = ids_tensor.size();
    core::Tensor hidden_states({seq_len, config_.hidden_size});
    if (embed_tokens_ != nullptr) {
        for (size_t i = 0; i < seq_len; ++i) {
            size_t token_id_idx = static_cast<size_t>(ids_tensor[i]);
            if (token_id_idx >= config_.vocab_size) {
                token_id_idx = 0;
            }
            for (size_t j = 0; j < config_.hidden_size; ++j) {
                hidden_states.at(i, j) = embed_tokens_->data.at(token_id_idx, j);
            }
        }
    }

    Node *hidden_node = new Node(std::move(hidden_states));
    hidden_node->requires_grad = false;
    if (config_.embedding_scale != 1.0f) {
        hidden_node = mul_scalar(hidden_node, config_.embedding_scale);
    }
    for (size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
        hidden_node = layers_[layer_idx]->forward(hidden_node, 0);
    }

    if (norm_weight_ != nullptr && lm_head_ != nullptr) {
        hidden_node = rmsnorm(hidden_node, norm_weight_.get(), config_.rms_norm_eps, config_.norm_weight_offset);
        return matmul(hidden_node, lm_head_.get());
    }
    return hidden_node;
}

void LLaMAModel::set_device(hal::DeviceType device) const
{
    if (embed_tokens_ != nullptr) {
        embed_tokens_->data.set_device(device);
    }
    for (const auto &layer : layers_) {
        layer->set_device(device);
    }
    if (norm_weight_ != nullptr) {
        norm_weight_->data.set_device(device);
    }
    if (lm_head_ != nullptr) {
        lm_head_->data.set_device(device);
    }
}

}  // namespace model
}  // namespace serius
