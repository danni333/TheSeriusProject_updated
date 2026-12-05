#include <gtest/gtest.h>
#include "bench/latency.h"
#include "bench/throughput.h"
#include "bench/memory.h"
#include "bench/report.h"

namespace serius {
namespace bench {

TEST(BenchLatency, BenchSingleBasic)
{
    // "dummy_model.gguf" does not exist: bench_single documents the
    // fallback as "metrics left at 0". Assert the fallback exactly —
    // any nonzero/garbage value means the failure path silently produces
    // fake-looking numbers.
    LatencyResult result = bench_single("dummy_model.gguf", "Hello world", 256);

    EXPECT_EQ(result.prompt_tokens, 0);
    EXPECT_EQ(result.generated_tokens, 0);
    EXPECT_FLOAT_EQ(result.ttft_ms, 0.0f);
    EXPECT_FLOAT_EQ(result.decode_tps, 0.0f);
    EXPECT_FLOAT_EQ(result.prefill_tps, 0.0f);
    EXPECT_FLOAT_EQ(result.total_ms, 0.0f);
}

TEST(BenchLatency, LatencyResultFields)
{
    LatencyResult result;
    result.ttft_ms = 150.0f;
    result.decode_tps = 80.0f;
    result.prefill_tps = 2000.0f;
    result.prompt_tokens = 100;
    result.generated_tokens = 256;
    result.total_ms = 1500.0f;

    EXPECT_FLOAT_EQ(result.ttft_ms, 150.0f);
    EXPECT_FLOAT_EQ(result.decode_tps, 80.0f);
    EXPECT_FLOAT_EQ(result.prefill_tps, 2000.0f);
    EXPECT_EQ(result.prompt_tokens, 100);
    EXPECT_EQ(result.generated_tokens, 256);
    EXPECT_FLOAT_EQ(result.total_ms, 1500.0f);
}

TEST(BenchThroughput, BenchThroughputBasic)
{
    std::vector<std::string> prompts = {
        "Hello world",
        "What is AI?",
        "Explain quantum computing"
    };

    ThroughputResult result = bench_throughput("dummy_model.gguf", prompts, 2, 3, 256);

    // Bookkeeping is exact even when no model loads: requests are counted
    // up-front, tokens/latencies stay empty.
    EXPECT_EQ(result.concurrent_users, 2);
    EXPECT_EQ(result.total_requests, 6);
    EXPECT_EQ(result.total_tokens, 0);
    EXPECT_FLOAT_EQ(result.avg_latency_ms, 0.0f);
    EXPECT_FLOAT_EQ(result.p99_latency_ms, 0.0f);
    EXPECT_GE(result.requests_per_sec, 0.0f);
    EXPECT_FLOAT_EQ(result.total_tokens_per_sec, 0.0f);
}

TEST(BenchThroughput, ThroughputResultFields)
{
    ThroughputResult result;
    result.requests_per_sec = 10.5f;
    result.total_tokens_per_sec = 500.0f;
    result.avg_latency_ms = 200.0f;
    result.p99_latency_ms = 300.0f;
    result.concurrent_users = 4;
    result.total_requests = 40;
    result.total_tokens = 1000;

    EXPECT_FLOAT_EQ(result.requests_per_sec, 10.5f);
    EXPECT_FLOAT_EQ(result.total_tokens_per_sec, 500.0f);
    EXPECT_FLOAT_EQ(result.avg_latency_ms, 200.0f);
    EXPECT_FLOAT_EQ(result.p99_latency_ms, 300.0f);
    EXPECT_EQ(result.concurrent_users, 4);
    EXPECT_EQ(result.total_requests, 40);
    EXPECT_EQ(result.total_tokens, 1000);
}

TEST(BenchMemory, ProfileMemoryBasic)
{
    // Unresolvable path -> documented "7B FP32" fallback estimates.
    // Assert the exact constants so the fallback branch is really tested.
    MemoryProfile profile = profile_memory("dummy_model.gguf", 512, 1);

    const uint64_t GB = 1024ull * 1024ull * 1024ull;
    EXPECT_EQ(profile.vram_model_bytes, 28ull * GB);
    EXPECT_EQ(profile.vram_kv_cache_bytes, 1ull * GB);
    EXPECT_EQ(profile.vram_activations_bytes, 512ull * 1024ull * 1024ull);
    EXPECT_EQ(profile.vram_peak_bytes,
              profile.vram_model_bytes + profile.vram_kv_cache_bytes + profile.vram_activations_bytes);
    EXPECT_EQ(profile.ram_peak_bytes, 32ull * GB);
}

TEST(BenchMemory, MemoryProfileFields)
{
    MemoryProfile profile;
    profile.vram_model_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    profile.vram_kv_cache_bytes = 512ull * 1024ull * 1024ull;
    profile.vram_activations_bytes = 256ull * 1024ull * 1024ull;
    profile.vram_peak_bytes = 5ull * 1024ull * 1024ull * 1024ull;
    profile.ram_peak_bytes = 2ull * 1024ull * 1024ull * 1024ull;

    EXPECT_EQ(profile.vram_model_bytes, 4ull * 1024ull * 1024ull * 1024ull);
    EXPECT_EQ(profile.vram_kv_cache_bytes, 512ull * 1024ull * 1024ull);
    EXPECT_EQ(profile.vram_activations_bytes, 256ull * 1024ull * 1024ull);
    EXPECT_EQ(profile.vram_peak_bytes, 5ull * 1024ull * 1024ull * 1024ull);
    EXPECT_EQ(profile.ram_peak_bytes, 2ull * 1024ull * 1024ull * 1024ull);
}

TEST(BenchReport, GenerateReportJSON)
{
    LatencyResult latency;
    latency.ttft_ms = 150.0f;
    latency.decode_tps = 80.0f;
    latency.prefill_tps = 2000.0f;
    latency.prompt_tokens = 100;
    latency.generated_tokens = 256;
    latency.total_ms = 1500.0f;

    ThroughputResult throughput;
    throughput.requests_per_sec = 10.0f;
    throughput.total_tokens_per_sec = 500.0f;
    throughput.avg_latency_ms = 200.0f;
    throughput.p99_latency_ms = 300.0f;
    throughput.concurrent_users = 4;
    throughput.total_requests = 40;
    throughput.total_tokens = 1000;

    MemoryProfile memory;
    memory.vram_model_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    memory.vram_kv_cache_bytes = 512ull * 1024ull * 1024ull;
    memory.vram_activations_bytes = 256ull * 1024ull * 1024ull;
    memory.vram_peak_bytes = 5ull * 1024ull * 1024ull * 1024ull;
    memory.ram_peak_bytes = 2ull * 1024ull * 1024ull * 1024ull;

    std::string json_report = generate_report(latency, throughput, memory, ReportFormat::JSON);

    EXPECT_FALSE(json_report.empty());
    EXPECT_NE(json_report.find("\"latency\""), std::string::npos);
    EXPECT_NE(json_report.find("\"throughput\""), std::string::npos);
    EXPECT_NE(json_report.find("\"memory\""), std::string::npos);
    // Values must actually be serialized, not just the keys.
    EXPECT_NE(json_report.find("\"ttft_ms\": 150.0"), std::string::npos);
    EXPECT_NE(json_report.find("\"decode_tps\": 80.0"), std::string::npos);
    EXPECT_NE(json_report.find("\"requests_per_sec\": 10.0"), std::string::npos);
}

TEST(BenchReport, GenerateReportMarkdown)
{
    LatencyResult latency;
    latency.ttft_ms = 150.0f;
    latency.decode_tps = 80.0f;
    latency.prefill_tps = 2000.0f;
    latency.prompt_tokens = 100;
    latency.generated_tokens = 256;
    latency.total_ms = 1500.0f;

    ThroughputResult throughput;
    throughput.requests_per_sec = 10.0f;
    throughput.total_tokens_per_sec = 500.0f;
    throughput.avg_latency_ms = 200.0f;
    throughput.p99_latency_ms = 300.0f;
    throughput.concurrent_users = 4;
    throughput.total_requests = 40;
    throughput.total_tokens = 1000;

    MemoryProfile memory;
    memory.vram_model_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    memory.vram_kv_cache_bytes = 512ull * 1024ull * 1024ull;
    memory.vram_activations_bytes = 256ull * 1024ull * 1024ull;
    memory.vram_peak_bytes = 5ull * 1024ull * 1024ull * 1024ull;
    memory.ram_peak_bytes = 2ull * 1024ull * 1024ull * 1024ull;

    std::string md_report = generate_report(latency, throughput, memory, ReportFormat::MARKDOWN);

    EXPECT_FALSE(md_report.empty());
    EXPECT_NE(md_report.find("# Benchmark Report"), std::string::npos);
    EXPECT_NE(md_report.find("## Latency Metrics"), std::string::npos);
    EXPECT_NE(md_report.find("## Throughput Metrics"), std::string::npos);
    EXPECT_NE(md_report.find("## Memory Profile"), std::string::npos);
    // Rendered values, not just section headers.
    EXPECT_NE(md_report.find("| Time to First Token | 150.00 ms |"), std::string::npos);
    EXPECT_NE(md_report.find("| Decode TPS | 80.00 tok/s |"), std::string::npos);
}

TEST(BenchReport, GenerateReportCSV)
{
    LatencyResult latency;
    latency.ttft_ms = 150.0f;
    latency.decode_tps = 80.0f;
    latency.prefill_tps = 2000.0f;
    latency.prompt_tokens = 100;
    latency.generated_tokens = 256;
    latency.total_ms = 1500.0f;

    ThroughputResult throughput;
    throughput.requests_per_sec = 10.0f;
    throughput.total_tokens_per_sec = 500.0f;
    throughput.avg_latency_ms = 200.0f;
    throughput.p99_latency_ms = 300.0f;
    throughput.concurrent_users = 4;
    throughput.total_requests = 40;
    throughput.total_tokens = 1000;

    MemoryProfile memory;
    memory.vram_model_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    memory.vram_kv_cache_bytes = 512ull * 1024ull * 1024ull;
    memory.vram_activations_bytes = 256ull * 1024ull * 1024ull;
    memory.vram_peak_bytes = 5ull * 1024ull * 1024ull * 1024ull;
    memory.ram_peak_bytes = 2ull * 1024ull * 1024ull * 1024ull;

    std::string csv_report = generate_report(latency, throughput, memory, ReportFormat::CSV);

    EXPECT_FALSE(csv_report.empty());
    EXPECT_NE(csv_report.find("metric,value"), std::string::npos);
    EXPECT_NE(csv_report.find("ttft_ms,150"), std::string::npos);
    EXPECT_NE(csv_report.find("decode_tps,80"), std::string::npos);
    EXPECT_NE(csv_report.find("requests_per_sec,10"), std::string::npos);
}

}  // namespace bench
}  // namespace serius
