add_library(serius_core
    memory/memory_pool.cpp
    memory/dnc.cpp
    memory/compressor.cpp
    memory/persistent.cpp
    tensor/tensor.cpp
    blas/elementwise.cpp
    blas/matmul_scalar.cpp
    blas/dispatch.cpp
    blas/matmul_avx2.cpp
    blas/matmul_avx512.cpp
    blas/matvec_quant.cpp
    common/spin_pool.cpp
    autograd/node.cpp
    autograd/engine.cpp
    autograd/ops_basic.cpp
    autograd/ops_rope.cpp
    autograd/ops_norm.cpp
    finetune/sft_loader.cpp
    finetune/sft_trainer.cpp
    transformer/layernorm.cpp
    transformer/positional.cpp
    transformer/attention.cpp
    transformer/ffn.cpp
    transformer/kv_cache.cpp
    transformer/paged_kv_cache.cpp
    transformer/block.cpp
    transformer/model.cpp
    attention/flash_attn.cpp
    attention/sliding_window.cpp
    attention/sparse_attention.cpp
    attention/sparsity_mask.cpp
    cache/prefix_cache.cpp
    tokenizer/bpe.cpp
    data/dataloader.cpp
    optim/adamw.cpp
    optim/lr_schedule.cpp
    optim/graph_compiler.cpp
    train/checkpoint.cpp
    train/trainer.cpp
    hal/cpu_backend.cpp
    quant/conversions.cpp
    quant/int4.cpp
    quant/dequant_matmul.cpp
    quant/fp8.cpp
    quant/awq.cpp
    quant/gptq.cpp
    debug/tensor_logger.cpp
    io/config_loader.cpp
    io/gguf_loader.cpp
    io/gguf_export.cpp
    io/gguf_writer.cpp
    io/simple_weights_loader.cpp
    io/safetensors_loader.cpp
    io/hf_llama_loader.cpp
    io/safetensors.cpp
    io/safetensors_writer.cpp
    io/sharding.cpp
    hub/downloader.cpp
    init/weight_init.cpp
    stability/grad_clip.cpp
    stability/loss_scaler.cpp
    stability/ema.cpp
    lora/lora_linear.cpp
    lora/lora_adapter.cpp
    transformer/llama_model.cpp
    transformer/qwen_model.cpp
    moe/router.cpp
    moe/expert.cpp
    moe/moe_layer.cpp
    moe/load_balance.cpp
    infer/sampler.cpp
    infer/activation_hook.cpp
    infer/json_grammar.cpp
    infer/llama_inference.cpp
    infer/llama_inference_cuda.cpp
    infer/llama_gpu_offload.cpp
    safety/guardrails.cpp
    safety/toxicity.cpp
    safety/sanitizer.cpp
    debug/nan_debugger.cpp
    distributed/local_comm.cpp
    distributed/bootstrap.cpp
    distributed/data_parallel.cpp
    distributed/pipeline.cpp
    distributed/tensor_parallel.cpp
    tools/registry.cpp
    tools/parser.cpp
    mcp/client.cpp
    mcp/transport_stdio.cpp
    mcp/transport_http.cpp
    mcp/guard.cpp
    mcp/scrubber.cpp
    mcp/audit.cpp
    mcp/server.cpp
    server/metrics.cpp
    server/logging.cpp
    data/minhash.cpp
    data/lsh.cpp
    data/dedup.cpp
    data/synthetic.cpp
    safety/red_team.cpp
    safety/bias_scorer.cpp
    cli/args_parser.cpp
    cli/cli.cpp
    bench/latency.cpp
    bench/throughput.cpp
    bench/memory.cpp
    bench/report.cpp
    stress/stress_runner.cpp
    stress/worker.cpp
    stress/leak_detector.cpp
    stress/report.cpp
    infer/speculative.cpp
)

if(SERIUS_EXPERIMENTAL_INFERENCE)
    target_sources(serius_core PRIVATE
        ../experimental/inference/sampler.cpp
        ../experimental/inference/generate.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_RAG)
    target_sources(serius_core PRIVATE
        ../experimental/rag/vector_client.cpp
        ../experimental/rag/embeddings.cpp
        ../experimental/rag/chunker.cpp
        ../experimental/rag/bm25.cpp
        ../experimental/rag/retriever.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_AGENT)
    target_sources(serius_core PRIVATE
        ../experimental/agent/action_parser.cpp
        ../experimental/agent/context_manager.cpp
        ../experimental/agent/react.cpp
        ../experimental/agent/llama_model_adapter.cpp
        ../experimental/agent/specialist.cpp
        ../experimental/agent/supervisor.cpp
        ../experimental/agent/consensus.cpp
        ../experimental/agent/planner.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_AUTOOPT)
    target_sources(serius_core PRIVATE
        ../experimental/autoopt/git_manager.cpp
        ../experimental/autoopt/hot_swap.cpp
        ../experimental/autoopt/llm_client.cpp
        ../experimental/autoopt/refactorer.cpp
        ../experimental/autoopt/sandbox.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_NEURO)
    target_sources(serius_core PRIVATE
        ../experimental/neuro/lif_neuron.cpp
        ../experimental/neuro/spiking_layer.cpp
        ../experimental/neuro/event_engine.cpp
        ../experimental/neuro/encoder.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_LIQUID)
    target_sources(serius_core PRIVATE
        ../experimental/liquid/neural_ode.cpp
        ../experimental/liquid/ltc.cpp
        ../experimental/liquid/adaptive.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_WORLD)
    target_sources(serius_core PRIVATE
        ../experimental/world/world_model.cpp
        ../experimental/world/imagination.cpp
        ../experimental/world/jepa.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_QUANTUM)
    target_sources(serius_core PRIVATE
        ../experimental/quantum/state.cpp
        ../experimental/quantum/circuit.cpp
        ../experimental/quantum/vqe.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_SSM)
    target_sources(serius_core PRIVATE
        ../experimental/ssm/ssm_block.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_AUTOML)
    target_sources(serius_core PRIVATE
        ../experimental/automl/auto_tune.cpp
        ../experimental/automl/pruner.cpp
        ../experimental/automl/tune_cache.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_MULTIMODAL)
    target_sources(serius_core PRIVATE
        ../experimental/vision/patch_embed.cpp
        ../experimental/vision/vision_encoder.cpp
        ../experimental/audio/mel.cpp
        ../experimental/audio/audio_encoder.cpp
        ../experimental/multimodal/cross_attention.cpp
        ../experimental/multimodal/input_builder.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_INTERPRET)
    target_sources(serius_core PRIVATE
        ../experimental/interpret/attention_capture.cpp
        ../experimental/interpret/activation_probe.cpp
        ../experimental/interpret/inference_capture.cpp
        ../experimental/interpret/logit_lens.cpp
        ../experimental/interpret/export.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_RLHF)
    target_sources(serius_core PRIVATE
        ../experimental/rlhf/reward_model.cpp
        ../experimental/rlhf/ppo.cpp
        ../experimental/rlhf/ppo_trainer.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_GROUNDING)
    target_sources(serius_core PRIVATE
        ../experimental/grounding/self_consistency.cpp
        ../experimental/grounding/citation_engine.cpp
        ../experimental/grounding/confidence.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_EVAL)
    target_sources(serius_core PRIVATE
        ../experimental/eval/eval_suite.cpp
        ../experimental/eval/perplexity.cpp
        ../experimental/eval/perplexity_runner.cpp
        ../experimental/eval/metrics.cpp
        ../experimental/eval/report.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_REASONING)
    target_sources(serius_core PRIVATE
        ../experimental/reasoning/cot.cpp
        ../experimental/reasoning/mcts.cpp
        ../experimental/reasoning/verifier.cpp
        ../experimental/reasoning/budget.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_FEDERATED)
    target_sources(serius_core PRIVATE
        ../experimental/federated/dp_noise.cpp
        ../experimental/federated/aggregator.cpp
        ../experimental/federated/user_adapter.cpp
    )
endif()

if(SERIUS_EXPERIMENTAL_KNOWLEDGE)
    target_sources(serius_core PRIVATE
        ../experimental/knowledge/semantic_hash.cpp
        ../experimental/knowledge/knowledge_fn.cpp
        ../experimental/knowledge/fact_extractor.cpp
        ../experimental/knowledge/knowledge_base.cpp
    )
endif()

# Expose enabled experimental flags to consumers (cli, tests) via #ifdef.
foreach(_exp_flag NEURO LIQUID WORLD QUANTUM SSM AUTOML MULTIMODAL INTERPRET
                   RLHF GROUNDING EVAL REASONING FEDERATED KNOWLEDGE
                   INFERENCE RAG AGENT AUTOOPT)
    if(SERIUS_EXPERIMENTAL_${_exp_flag})
        target_compile_definitions(serius_core PUBLIC SERIUS_EXPERIMENTAL_${_exp_flag}=1)
    endif()
endforeach()

if(SERIUS_USE_CUDA)
    target_sources(serius_core PRIVATE
        hal/cuda_backend.cu
        hal/fused_kernels.cu
        blas/matmul_cuda.cu
        quant/dequant_matmul.cu
        quant/quant_kernels.cu
        attention/flash_attn_cuda.cu
        attention/block_sparse.cu
    )
    target_compile_definitions(serius_core PRIVATE SERIUS_USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_include_directories(serius_core PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(serius_core PUBLIC CUDA::cublas)
endif()

if(SERIUS_USE_NCCL)
    target_sources(serius_core PRIVATE
        distributed/nccl_comm.cpp
    )
    target_link_libraries(serius_core PUBLIC nccl)
endif()

if(SERIUS_USE_MPI)
    target_sources(serius_core PRIVATE
        distributed/mpi_comm.cpp
    )
    target_link_libraries(serius_core PUBLIC MPI::MPI_CXX)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(serius_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Set specific compiler flags for SIMD files
if(MSVC)
    target_compile_options(serius_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/WX>
        $<$<COMPILE_LANGUAGE:CXX>:/FS>
    )
    set_source_files_properties(blas/matmul_avx2.cpp infer/llama_inference.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX2")
    set_source_files_properties(blas/matmul_avx512.cpp blas/matvec_quant.cpp PROPERTIES COMPILE_FLAGS "/arch:AVX512")
else()
    target_compile_options(serius_core PRIVATE 
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Werror=return-type>
    )
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i.86")
        set_source_files_properties(blas/matmul_avx2.cpp infer/llama_inference.cpp PROPERTIES COMPILE_FLAGS "-mavx2 -mfma")
        set_source_files_properties(blas/matmul_avx512.cpp PROPERTIES COMPILE_FLAGS "-mavx512f -mfma")
        # matvec_quant uses BW/DQ/VL/VNNI intrinsics (maddubs, extracti32x8, cvt, vpdpbusd)
        # beyond plain AVX512F — GCC requires the extension flags explicitly.
        set_source_files_properties(blas/matvec_quant.cpp PROPERTIES COMPILE_FLAGS "-mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mfma")
    endif()
endif()
target_include_directories(serius_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# Sorgenti dei moduli sperimentali/didattici in ../experimental/ (opt-in via
# SERIUS_EXPERIMENTAL_*). Include dir esposta ai consumatori (cli, tests).
target_include_directories(serius_core PUBLIC ${CMAKE_SOURCE_DIR}/experimental)
target_link_libraries(serius_core PUBLIC spdlog::spdlog nlohmann_json::nlohmann_json httplib::httplib ${CMAKE_DL_LIBS})

# --- Server library ---
add_library(serius_server STATIC server/server.cpp server/server_generation.cpp server/server_ws.cpp server/static_files.cpp server/gen_scheduler.cpp)
target_link_libraries(serius_server PUBLIC serius_core httplib::httplib)
target_include_directories(serius_server PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# --- Hub components (Phase 65) ---
add_subdirectory(hub)

# --- CLI executable (serve, chat, doctor, import, bench, stress) ---
add_executable(serius cli/serius_cli.cpp
    cli/cmd_chat.cpp
    cli/llama_loader.cpp
    cli/cmd_serve.cpp
    cli/cmd_doctor.cpp
    cli/cmd_import.cpp
    cli/cmd_convert.cpp
    cli/cmd_generate.cpp
    cli/cmd_bench.cpp
    cli/cmd_stress.cpp
    cli/cmd_mcp.cpp)
target_link_libraries(serius PRIVATE serius_core serius_server hub)
target_include_directories(serius PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# --- Native C API shared library (FFI for C/Python/Go/Rust) ---
add_library(serius_c SHARED
    c_api/serius_c.cpp
    cli/llama_loader.cpp
)
target_link_libraries(serius_c PRIVATE serius_core serius_server hub)
target_include_directories(serius_c
    PUBLIC ${CMAKE_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)
set_target_properties(serius_c PROPERTIES
    OUTPUT_NAME "serius_c"
    WINDOWS_EXPORT_ALL_SYMBOLS OFF
)

if(SERIUS_EXPERIMENTAL_EVAL)
    target_sources(serius PRIVATE cli/cmd_eval.cpp)
endif()
if(SERIUS_EXPERIMENTAL_INTERPRET)
    target_sources(serius PRIVATE cli/cmd_inspect.cpp)
endif()
if(SERIUS_EXPERIMENTAL_REASONING)
    target_sources(serius PRIVATE cli/cmd_think.cpp)
endif()
if(SERIUS_EXPERIMENTAL_RAG)
    target_sources(serius PRIVATE cli/cmd_rag.cpp)
endif()