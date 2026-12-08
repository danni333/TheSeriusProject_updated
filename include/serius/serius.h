#ifndef SERIUS_C_API_H
#define SERIUS_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(SERIUS_C_BUILDING)
#    define SERIUS_API __declspec(dllexport)
#  elif defined(SERIUS_C_STATIC)
#    define SERIUS_API
#  else
#    define SERIUS_API __declspec(dllimport)
#  endif
#else
#  if defined(SERIUS_C_BUILDING)
#    define SERIUS_API __attribute__((visibility("default")))
#  else
#    define SERIUS_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct serius_model serius_model_t;
typedef struct serius_context serius_context_t;

enum serius_gpu_mode
{
    SERIUS_GPU_AUTO = 0,
    SERIUS_GPU_CPU = 1,
    SERIUS_GPU_CUDA = 2
};

typedef struct serius_model_params
{
    uint32_t struct_size;
    int32_t gpu_mode;      /* enum serius_gpu_mode */
    int32_t gpu_layers;    /* -1 = auto fit, 0 = off, >0 = force N leading layers */
    const char *quant_tag; /* optional GGUF quant tag for hf:// models (NULL = auto) */
} serius_model_params;

typedef struct serius_generate_params
{
    uint32_t struct_size;
    uint32_t max_tokens;
    float temperature;
    int32_t top_k;
    float top_p;
    uint64_t seed; /* 0 = random */
    float frequency_penalty;
    float presence_penalty;
    const char *const *stop_sequences;
    uint32_t num_stop_sequences;
    const char *json_schema; /* optional JSON Schema string (NULL = off) */
    int32_t prepend_bos;     /* -1 = auto (false for ChatML), 0 = false, 1 = true */
} serius_generate_params;

/* Streaming token callback. Return 0 to continue, non-zero to abort generation early. */
typedef int (*serius_token_callback_t)(const char *token_piece, void *user_data);

SERIUS_API const char *serius_version(void);
SERIUS_API const char *serius_last_error(void);

SERIUS_API serius_model_params serius_model_params_default(void);
SERIUS_API serius_generate_params serius_generate_params_default(void);

/* Load a LLaMA/Qwen model from a .gguf file, model directory, config.json, or hf://repo_id.
 * Returns NULL on error (check serius_last_error()). */
SERIUS_API serius_model_t *serius_model_load(const char *path_or_hf, const serius_model_params *params);
SERIUS_API void serius_model_free(serius_model_t *model);

SERIUS_API int32_t serius_model_vocab_size(const serius_model_t *model);
SERIUS_API size_t serius_model_context_length(const serius_model_t *model);
SERIUS_API size_t serius_model_hidden_size(const serius_model_t *model);
SERIUS_API int32_t serius_model_is_chatml(const serius_model_t *model);

/* Create an inference context (owns KV cache + prefix state) for a loaded model.
 * Multiple contexts can share one model; each context is independent. */
SERIUS_API serius_context_t *serius_context_create(serius_model_t *model);
SERIUS_API void serius_context_free(serius_context_t *ctx);
SERIUS_API void serius_context_reset(serius_context_t *ctx);

/* Tokenize UTF-8 text. If out_tokens is NULL or max_tokens <= 0, returns the
 * required token count without writing. Returns -1 on error. */
SERIUS_API int32_t serius_tokenize(serius_model_t *model, const char *text, int32_t add_bos, int32_t *out_tokens,
                                   int32_t max_tokens);

/* Detokenize token IDs to UTF-8. Returns total byte length (excluding NUL),
 * or -1 on error. Copies up to buf_size - 1 bytes when out_buf != NULL && buf_size > 0. */
SERIUS_API int32_t serius_detokenize(serius_model_t *model, const int32_t *tokens, int32_t num_tokens, char *out_buf,
                                     int32_t buf_size);

/* Generate text from a raw prompt. Returns a heap-allocated NUL-terminated string
 * owned by caller (free with serius_free_string), or NULL on error. */
SERIUS_API char *serius_generate_alloc(serius_context_t *ctx, const char *prompt, const serius_generate_params *params,
                                       serius_token_callback_t on_token, void *user_data);

/* Generate an assistant reply from OpenAI-format JSON messages (e.g.
 * [{"role":"user","content":"Hello"}]). Reuses KV prefix across turns in ctx.
 * Returns a heap-allocated NUL-terminated string (free with serius_free_string), or NULL on error. */
SERIUS_API char *serius_chat_alloc(serius_context_t *ctx, const char *messages_json,
                                   const serius_generate_params *params, serius_token_callback_t on_token,
                                   void *user_data);

/* Buffer-based variants (snprintf semantics: returns full byte length excluding NUL, or -1 on error). */
SERIUS_API int32_t serius_generate(serius_context_t *ctx, const char *prompt, const serius_generate_params *params,
                                   char *out_buf, int32_t buf_size, serius_token_callback_t on_token, void *user_data);
SERIUS_API int32_t serius_chat(serius_context_t *ctx, const char *messages_json, const serius_generate_params *params,
                               char *out_buf, int32_t buf_size, serius_token_callback_t on_token, void *user_data);

/* Compute mean-pooled token embedding vector. Returns embedding dimension
 * (hidden_size), or -1 on error. If out_vec is NULL or max_dim <= 0, returns required dim. */
SERIUS_API int32_t serius_embed(serius_model_t *model, const char *text, float *out_vec, int32_t max_dim);

SERIUS_API void serius_free_string(char *ptr);

#ifdef __cplusplus
}
#endif

#endif /* SERIUS_C_API_H */
