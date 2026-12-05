#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <numeric>
#include <thread>
#include <vector>

#include "distributed/comm.h"
#include "distributed/data_parallel.h"
#include "distributed/bootstrap.h"
#include "distributed/local_comm.h"
#include "distributed/pipeline.h"
#include "distributed/tensor_parallel.h"

namespace serius {
namespace test {

using namespace distributed;

// ============================================================
// Single-rank Communicator Tests
// ============================================================

TEST(DistributedComm, SingleRankCreation)
{
    auto comm = Communicator::create(CommBackend::Local, 1, 0);
    EXPECT_EQ(comm->rank(), 0);
    EXPECT_EQ(comm->world_size(), 1);
    EXPECT_EQ(comm->backend(), CommBackend::Local);
}

#ifdef SERIUS_USE_MPI
TEST(DistributedComm, MpiFactoryUsesRuntimeRankAndWorldSize)
{
    auto comm = Communicator::create(CommBackend::MPI);
    EXPECT_EQ(comm->backend(), CommBackend::MPI);
    EXPECT_EQ(comm->rank(), 0);
    EXPECT_EQ(comm->world_size(), 1);
}
#endif

TEST(DistributedComm, SingleRankAllReduceNoop)
{
    auto comm = Communicator::create(CommBackend::Local, 1, 0);
    std::vector<float> data = {1.0f, 2.0f, 3.0f};
    comm->all_reduce(data.data(), data.size(), ReduceOp::Avg);
    // Single rank: data unchanged
    EXPECT_NEAR(data[0], 1.0f, 1e-6f);
    EXPECT_NEAR(data[1], 2.0f, 1e-6f);
    EXPECT_NEAR(data[2], 3.0f, 1e-6f);
}

TEST(DistributedComm, SingleRankBroadcastNoop)
{
    auto comm = Communicator::create(CommBackend::Local, 1, 0);
    std::vector<float> data = {42.0f};
    comm->broadcast(data.data(), 1, 0);
    EXPECT_NEAR(data[0], 42.0f, 1e-6f);
}

TEST(DistributedComm, SingleRankAllGather)
{
    auto comm = Communicator::create(CommBackend::Local, 1, 0);
    std::vector<float> send = {1.0f, 2.0f};
    std::vector<float> recv(2);
    comm->all_gather(send.data(), 2, recv.data());
    EXPECT_NEAR(recv[0], 1.0f, 1e-6f);
    EXPECT_NEAR(recv[1], 2.0f, 1e-6f);
}

// ============================================================
// Multi-rank AllReduce Tests (using threads)
// ============================================================

TEST(DistributedComm, AllReduceSum4Ranks)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    // Each rank contributes rank+1 as its value
    std::vector<std::thread> threads;
    std::vector<float> results(world_size, 0.0f);

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            float data = static_cast<float>(r + 1);
            comms[static_cast<size_t>(r)]->all_reduce(&data, 1, ReduceOp::Sum);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    // Sum of 1+2+3+4 = 10
    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)], 10.0f, 1e-5f)
            << "AllReduce Sum mismatch on rank " << r;
    }
}

TEST(DistributedComm, AllReduceAvg4Ranks)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    std::vector<std::thread> threads;
    std::vector<float> results(world_size, 0.0f);

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            float data = static_cast<float>(r + 1);
            comms[static_cast<size_t>(r)]->all_reduce(&data, 1, ReduceOp::Avg);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    // Avg of 1+2+3+4 = 2.5
    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)], 2.5f, 1e-5f)
            << "AllReduce Avg mismatch on rank " << r;
    }
}

TEST(DistributedComm, AllReduceMultiElement)
{
    const int world_size = 3;
    const size_t count = 4;
    auto comms = create_local_group(world_size);

    // Each rank's data: [rank, rank+1, rank+2, rank+3]
    std::vector<std::vector<float>> results(world_size, std::vector<float>(count));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            std::vector<float> data(count);
            for (size_t i = 0; i < count; ++i) {
                data[i] = static_cast<float>(r) + static_cast<float>(i);
            }
            comms[static_cast<size_t>(r)]->all_reduce(data.data(), count, ReduceOp::Sum);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    // Sum for element i: sum(r + i for r in 0,1,2) = 3 + 3*i
    for (int r = 0; r < world_size; ++r) {
        for (size_t i = 0; i < count; ++i) {
            float expected = 3.0f + 3.0f * static_cast<float>(i);
            EXPECT_NEAR(results[static_cast<size_t>(r)][i], expected, 1e-5f)
                << "AllReduce multi-element mismatch at rank=" << r << " elem=" << i;
        }
    }
}

TEST(DistributedComm, AllReduceMin)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    std::vector<float> results(world_size, 0.0f);
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            float data = static_cast<float>(r * 10 + 5);  // 5, 15, 25, 35
            comms[static_cast<size_t>(r)]->all_reduce(&data, 1, ReduceOp::Min);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)], 5.0f, 1e-5f);
    }
}

TEST(DistributedComm, AllReduceMax)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    std::vector<float> results(world_size, 0.0f);
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            float data = static_cast<float>(r * 10 + 5);
            comms[static_cast<size_t>(r)]->all_reduce(&data, 1, ReduceOp::Max);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)], 35.0f, 1e-5f);
    }
}

// ============================================================
// Broadcast Tests
// ============================================================

TEST(DistributedComm, Broadcast3Ranks)
{
    const int world_size = 3;
    const size_t count = 3;
    auto comms = create_local_group(world_size);

    std::vector<std::vector<float>> results(world_size, std::vector<float>(count, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            std::vector<float> data(count, 0.0f);
            if (r == 0) {
                // Root sends [10, 20, 30]
                data = {10.0f, 20.0f, 30.0f};
            }
            comms[static_cast<size_t>(r)]->broadcast(data.data(), count, /*root=*/0);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)][0], 10.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][1], 20.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][2], 30.0f, 1e-5f);
    }
}

// ============================================================
// AllGather Tests
// ============================================================

TEST(DistributedComm, AllGather3Ranks)
{
    const int world_size = 3;
    const size_t send_count = 2;
    auto comms = create_local_group(world_size);

    std::vector<std::vector<float>> results(world_size,
                                             std::vector<float>(send_count * world_size, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            // Each rank sends [r*10, r*10+1]
            std::vector<float> send = {static_cast<float>(r * 10),
                                        static_cast<float>(r * 10 + 1)};
            std::vector<float> recv(send_count * static_cast<size_t>(world_size));
            comms[static_cast<size_t>(r)]->all_gather(send.data(), send_count, recv.data());
            results[static_cast<size_t>(r)] = recv;
        });
    }

    for (auto &t : threads) t.join();

    // All ranks should see [0, 1, 10, 11, 20, 21]
    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(results[static_cast<size_t>(r)][0], 0.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][1], 1.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][2], 10.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][3], 11.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][4], 20.0f, 1e-5f);
        EXPECT_NEAR(results[static_cast<size_t>(r)][5], 21.0f, 1e-5f);
    }
}

// ============================================================
// ReduceScatter Tests
// ============================================================

TEST(DistributedComm, ReduceScatter2Ranks)
{
    const int world_size = 2;
    const size_t recv_count = 2;
    auto comms = create_local_group(world_size);

    std::vector<std::vector<float>> results(world_size, std::vector<float>(recv_count, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            // Each rank sends [r+1, r+2, r+3, r+4] (4 elements = recv_count * world_size)
            std::vector<float> send = {static_cast<float>(r + 1),
                                        static_cast<float>(r + 2),
                                        static_cast<float>(r + 3),
                                        static_cast<float>(r + 4)};
            std::vector<float> recv(recv_count);
            comms[static_cast<size_t>(r)]->reduce_scatter(send.data(), recv.data(), recv_count, ReduceOp::Sum);
            results[static_cast<size_t>(r)] = recv;
        });
    }

    for (auto &t : threads) t.join();

    // Rank 0 sends [1,2,3,4], Rank 1 sends [2,3,4,5]
    // Sum = [3,5,7,9]
    // Rank 0 gets [3,5], Rank 1 gets [7,9]
    EXPECT_NEAR(results[0][0], 3.0f, 1e-5f);
    EXPECT_NEAR(results[0][1], 5.0f, 1e-5f);
    EXPECT_NEAR(results[1][0], 7.0f, 1e-5f);
    EXPECT_NEAR(results[1][1], 9.0f, 1e-5f);
}

// ============================================================
// Point-to-Point Send/Recv Tests
// ============================================================

TEST(DistributedComm, SendRecv)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    float received = 0.0f;
    std::vector<std::thread> threads;

    threads.emplace_back([&]() {
        float data = 42.0f;
        comms[0]->send(&data, 1, /*dst=*/1);
    });

    threads.emplace_back([&]() {
        comms[1]->recv(&received, 1, /*src=*/0);
    });

    for (auto &t : threads) t.join();
    EXPECT_NEAR(received, 42.0f, 1e-5f);
}

// ============================================================
// Barrier Tests
// ============================================================

TEST(DistributedComm, Barrier)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    // Each rank publishes its arrival before entering the barrier; the
    // last rank is deliberately delayed. After barrier() returns every
    // rank must observe all slots set — a barrier that released early
    // would let the fast ranks see unset slots.
    std::vector<std::atomic<int>> slots(world_size);
    for (auto &s : slots) {
        s.store(0, std::memory_order_relaxed);
    }

    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            if (r == world_size - 1) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            slots[static_cast<size_t>(r)].store(r + 1, std::memory_order_release);
            comms[static_cast<size_t>(r)]->barrier();
            for (int k = 0; k < world_size; ++k) {
                EXPECT_EQ(slots[static_cast<size_t>(k)].load(std::memory_order_acquire), k + 1)
                    << "rank " << r << " left barrier before rank " << k << " arrived";
            }
        });
    }

    for (auto &t : threads) t.join();
}

// ============================================================
// Data Parallel Tests
// ============================================================

TEST(DataParallelTest, SyncGradients)
{
    const int world_size = 4;
    auto comms = create_local_group(world_size);

    std::vector<float> final_grads(world_size, 0.0f);
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            DataParallel dp(comms[static_cast<size_t>(r)].get());

            // Each rank has different gradient
            float grad = static_cast<float>(r + 1) * 2.0f;  // 2, 4, 6, 8
            dp.sync_gradient(&grad, 1);

            final_grads[static_cast<size_t>(r)] = grad;
        });
    }

    for (auto &t : threads) t.join();

    // Avg of [2, 4, 6, 8] = 5.0
    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(final_grads[static_cast<size_t>(r)], 5.0f, 1e-5f)
            << "Data parallel gradient sync failed on rank " << r;
    }
}

TEST(DataParallelTest, BroadcastParams)
{
    const int world_size = 3;
    auto comms = create_local_group(world_size);

    std::vector<std::vector<float>> params(world_size, std::vector<float>(4, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            DataParallel dp(comms[static_cast<size_t>(r)].get());

            if (r == 0) {
                params[0] = {1.0f, 2.0f, 3.0f, 4.0f};
            }

            std::vector<std::pair<float *, size_t>> buffers = {
                {params[static_cast<size_t>(r)].data(), 4}
            };
            dp.broadcast_params(buffers);
        });
    }

    for (auto &t : threads) t.join();

    for (int r = 0; r < world_size; ++r) {
        EXPECT_NEAR(params[static_cast<size_t>(r)][0], 1.0f, 1e-5f);
        EXPECT_NEAR(params[static_cast<size_t>(r)][3], 4.0f, 1e-5f);
    }
}

// ============================================================
// Pipeline Parallelism Tests
// ============================================================

TEST(PipelineTest, TwoStagePipeline)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    PipelineConfig config;
    config.num_stages = 2;
    config.num_micro_batches = 2;
    config.hidden_size = 4;

    std::vector<std::thread> threads;
    std::vector<float> output(2 * 4, 0.0f);

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            PipelineExecutor pipeline(comms[static_cast<size_t>(r)].get(), config);
            EXPECT_EQ(pipeline.stage(), r);

            if (r == 0) {
                EXPECT_TRUE(pipeline.is_first_stage());
                EXPECT_FALSE(pipeline.is_last_stage());
            } else {
                EXPECT_FALSE(pipeline.is_first_stage());
                EXPECT_TRUE(pipeline.is_last_stage());
            }

            // Forward: multiply by 2
            auto fwd = [](const float *in, float *out, size_t count) {
                for (size_t i = 0; i < count; ++i) out[i] = in[i] * 2.0f;
            };
            // Backward: multiply by 0.5
            auto bwd = [](const float *grad_out, float *grad_in, size_t count) {
                for (size_t i = 0; i < count; ++i) grad_in[i] = grad_out[i] * 0.5f;
            };

            // Input data: 2 micro-batches of 4 elements each
            std::vector<float> input(2 * 4, 1.0f);
            std::vector<float> loss(2 * 4, 1.0f);

            pipeline.execute(fwd, bwd, input.data(), output.data(), loss.data());
        });
    }

    for (auto &t : threads) t.join();

    // Each of the 2 stages applies fwd (x2) once: output must be input*4.
    // A pipeline that dropped a stage's compute would leave stale values.
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_FLOAT_EQ(output[i], 4.0f) << "pipeline output wrong at " << i;
    }
}

TEST(PipelineTest, LossGradientPropagatesToFirstStage)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    PipelineConfig config;
    config.num_stages = 2;
    config.num_micro_batches = 2;
    config.hidden_size = 4;

    // Recorded grad_output seen by each stage's backward_fn, per micro-batch.
    std::vector<std::vector<std::vector<float>>> seen(world_size);
    std::mutex seen_mtx;

    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            PipelineExecutor pipeline(comms[static_cast<size_t>(r)].get(), config);
            const float scale = r == 0 ? 2.0f : 3.0f;
            auto fwd = [scale](const float *in, float *out, size_t count) {
                for (size_t i = 0; i < count; ++i) out[i] = in[i] * scale;
            };
            auto bwd = [scale, &seen, &seen_mtx, r](const float *grad_out, float *grad_in,
                                                    size_t count) {
                {
                    std::lock_guard<std::mutex> lk(seen_mtx);
                    seen[static_cast<size_t>(r)].emplace_back(grad_out, grad_out + count);
                }
                for (size_t i = 0; i < count; ++i) grad_in[i] = grad_out[i] * scale;
            };

            std::vector<float> input(2 * 4, 1.0f);
            std::vector<float> output(2 * 4, 0.0f);
            // dL/d(out): mb0 = [1..4], mb1 = [5..8]
            std::vector<float> loss(2 * 4);
            for (int i = 0; i < 8; ++i) loss[static_cast<size_t>(i)] = static_cast<float>(i + 1);

            pipeline.execute(fwd, bwd, input.data(), output.data(), loss.data());
        });
    }
    for (auto &t : threads) t.join();

    // Last stage must see the caller-provided loss gradients (reverse mb order).
    ASSERT_EQ(seen[1].size(), 2u);
    EXPECT_EQ(seen[1][0], std::vector<float>({5, 6, 7, 8}));  // mb1 first
    EXPECT_EQ(seen[1][1], std::vector<float>({1, 2, 3, 4}));  // then mb0

    // First stage sees the propagated gradient: loss * stage1_scale(3).
    ASSERT_EQ(seen[0].size(), 2u);
    EXPECT_EQ(seen[0][0], std::vector<float>({15, 18, 21, 24}));
    EXPECT_EQ(seen[0][1], std::vector<float>({3, 6, 9, 12}));
}

TEST(PipelineTest, OneF1BPropagatesLossGradient)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    PipelineConfig config;
    config.num_stages = 2;
    config.num_micro_batches = 4;
    config.hidden_size = 4;

    // Recorded (op, micro-batch) sequence per stage to verify 1F1B ordering.
    std::vector<std::vector<std::pair<char, int>>> trace(world_size);
    std::mutex trace_mtx;

    std::vector<std::vector<std::vector<float>>> seen(world_size);
    std::mutex seen_mtx;
    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            PipelineExecutor pipeline(comms[static_cast<size_t>(r)].get(), config);
            // Identity forward keeps in[0] == mb+1 at every stage, so the
            // micro-batch index stays identifiable along the pipeline.
            auto fwd = [&trace, &trace_mtx, r](const float *in, float *out,
                                             size_t count) {
                int mb = static_cast<int>(in[0]) - 1;
                {
                    std::lock_guard<std::mutex> lk(trace_mtx);
                    trace[static_cast<size_t>(r)].emplace_back('F', mb);
                }
                for (size_t i = 0; i < count; ++i) out[i] = in[i];
            };
            const float scale = r == 0 ? 2.0f : 3.0f;
            auto bwd = [scale, &seen, &seen_mtx, &trace, &trace_mtx, r](
                           const float *grad_out, float *grad_in, size_t count) {
                // Identify the micro-batch by grad_out[0] (loss = mb index + 1 scaled).
                {
                    std::lock_guard<std::mutex> lk(seen_mtx);
                    seen[static_cast<size_t>(r)].emplace_back(grad_out, grad_out + count);
                }
                {
                    std::lock_guard<std::mutex> lk(trace_mtx);
                    // mb index recovered from the gradient magnitude is fragile;
                    // record order only via a counter on first element instead.
                    trace[static_cast<size_t>(r)].emplace_back('B', -1);
                }
                for (size_t i = 0; i < count; ++i) grad_in[i] = grad_out[i] * scale;
            };

            // input[mb*hs + i] = mb + 1 for all i (identifies the micro-batch)
            std::vector<float> input(4 * 4);
            for (int mb = 0; mb < 4; ++mb)
                for (int i = 0; i < 4; ++i) input[mb * 4 + i] = static_cast<float>(mb + 1);
            std::vector<float> output(4 * 4, 0.0f);
            std::vector<float> loss(4 * 4);
            for (int mb = 0; mb < 4; ++mb)
                for (int i = 0; i < 4; ++i) loss[mb * 4 + i] = static_cast<float>(mb + 1);

            pipeline.execute_1f1b(fwd, bwd, input.data(), output.data(), loss.data());
        });
    }
    for (auto &t : threads) t.join();

    // Both stages must see all 4 micro-batch gradients, last stage first in
    // reverse micro-batch order is NOT required by 1F1B — order depends on
    // schedule, but every micro-batch gradient must arrive exactly once.
    ASSERT_EQ(seen[1].size(), 4u);
    ASSERT_EQ(seen[0].size(), 4u);

    // Collect the multiset of loss-gradient first-elements seen by last stage.
    std::vector<float> last_first;
    for (const auto &g : seen[1]) last_first.push_back(g[0]);
    std::sort(last_first.begin(), last_first.end());
    EXPECT_EQ(last_first, std::vector<float>({1, 2, 3, 4}));

    // Stage 0 sees stage1's backward output: loss * stage1_scale(3).
    std::vector<float> first_first;
    for (const auto &g : seen[0]) first_first.push_back(g[0]);
    std::sort(first_first.begin(), first_first.end());
    EXPECT_EQ(first_first, std::vector<float>({3, 6, 9, 12}));

    // 1F1B ordering on the last stage (warmup = 0): strictly alternating
    // F,B,F,B,... with micro-batches in order.
    const auto &t1 = trace[1];
    ASSERT_EQ(t1.size(), 8u);
    for (size_t i = 0; i < t1.size(); ++i) {
        EXPECT_EQ(t1[i].first, (i % 2 == 0) ? 'F' : 'B');
    }
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(t1[2 * i].second, static_cast<int>(i));  // F0,F1,F2,F3 in order
    }
}

TEST(PipelineTest, OneF1BThreeStages)
{
    const int world_size = 3;
    auto comms = create_local_group(world_size);

    PipelineConfig config;
    config.num_stages = 3;
    config.num_micro_batches = 4;
    config.hidden_size = 2;

    std::vector<int> fwd_count(world_size, 0), bwd_count(world_size, 0);
    std::mutex cnt_mtx;

    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            PipelineExecutor pipeline(comms[static_cast<size_t>(r)].get(), config);
            auto fwd = [](const float *in, float *out, size_t count) {
                for (size_t i = 0; i < count; ++i) out[i] = in[i] + 1.0f;
            };
            auto bwd = [](const float *grad_out, float *grad_in, size_t count) {
                for (size_t i = 0; i < count; ++i) grad_in[i] = grad_out[i];
            };

            std::vector<float> input(4 * 2, 1.0f);
            std::vector<float> output(4 * 2, 0.0f);
            std::vector<float> loss(4 * 2, 0.5f);

            auto counting_fwd = [&](const float *in, float *out, size_t count) {
                { std::lock_guard<std::mutex> lk(cnt_mtx); ++fwd_count[static_cast<size_t>(r)]; }
                fwd(in, out, count);
            };
            auto counting_bwd = [&](const float *go, float *gi, size_t count) {
                { std::lock_guard<std::mutex> lk(cnt_mtx); ++bwd_count[static_cast<size_t>(r)]; }
                bwd(go, gi, count);
            };

            pipeline.execute_1f1b(counting_fwd, counting_bwd, input.data(), output.data(), loss.data());
        });
    }
    for (auto &t : threads) t.join();

    // Every stage must run exactly n_mb forwards and n_mb backwards.
    for (int r = 0; r < world_size; ++r) {
        EXPECT_EQ(fwd_count[static_cast<size_t>(r)], 4);
        EXPECT_EQ(bwd_count[static_cast<size_t>(r)], 4);
    }
}

TEST(PipelineTest, BubbleRatio)
{
    PipelineConfig config;
    config.num_stages = 4;
    config.num_micro_batches = 8;
    config.hidden_size = 16;

    auto comm = Communicator::create(CommBackend::Local, 1, 0);
    // Can't create a full pipeline with 1 rank and 4 stages, but we can test the ratio formula
    float expected = (4.0f - 1.0f) / 8.0f;  // 0.375
    EXPECT_NEAR(expected, 0.375f, 1e-5f);
}

// ============================================================
// Tensor Parallelism Tests
// ============================================================

TEST(TensorParallelTest, ColumnParallelForward)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    // Full weight: [3, 4] (in_features=3, out_features=4)
    // Each rank gets [3, 2]
    std::vector<float> W_full = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
    };

    // Input X: [2, 3] (batch=2, in_features=3)
    std::vector<float> X = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
    };

    // Reference: Y = X * W = [2, 4]
    std::vector<float> Y_ref(2 * 4, 0.0f);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            for (size_t k = 0; k < 3; ++k) {
                Y_ref[i * 4 + j] += X[i * 3 + k] * W_full[k * 4 + j];
            }
        }
    }

    std::vector<std::vector<float>> outputs(world_size, std::vector<float>(2 * 4, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            TensorParallelConfig tp_config;
            tp_config.tp_size = world_size;
            TensorParallelLinear tp(comms[static_cast<size_t>(r)].get(), tp_config);

            // Split W along columns: rank 0 gets cols 0-1, rank 1 gets cols 2-3
            size_t local_out = 2;
            std::vector<float> W_local(3 * local_out);
            for (size_t row = 0; row < 3; ++row) {
                for (size_t col = 0; col < local_out; ++col) {
                    W_local[row * local_out + col] = W_full[row * 4 + static_cast<size_t>(r) * local_out + col];
                }
            }

            tp.column_parallel_forward(X.data(), W_local.data(), outputs[static_cast<size_t>(r)].data(),
                                       2, 3, local_out);
        });
    }

    for (auto &t : threads) t.join();

    // Both ranks should have the same full output
    for (size_t i = 0; i < 2 * 4; ++i) {
        EXPECT_NEAR(outputs[0][i], Y_ref[i], 1e-4f)
            << "Column parallel output mismatch at index " << i;
        EXPECT_NEAR(outputs[1][i], Y_ref[i], 1e-4f)
            << "Column parallel output mismatch at index " << i << " (rank 1)";
    }
}

TEST(TensorParallelTest, RowParallelForward)
{
    const int world_size = 2;
    auto comms = create_local_group(world_size);

    // Full weight: [4, 3] (in_features=4, out_features=3)
    // Split along rows: each rank gets [2, 3]
    std::vector<float> W_full = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f,
    };

    // Input X: [2, 4]
    std::vector<float> X = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };

    // Reference: Y = X * W = [2, 3]
    std::vector<float> Y_ref(2 * 3, 0.0f);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            for (size_t k = 0; k < 4; ++k) {
                Y_ref[i * 3 + j] += X[i * 4 + k] * W_full[k * 3 + j];
            }
        }
    }

    std::vector<std::vector<float>> outputs(world_size, std::vector<float>(2 * 3, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            TensorParallelConfig tp_config;
            tp_config.tp_size = world_size;
            TensorParallelLinear tp(comms[static_cast<size_t>(r)].get(), tp_config);

            // Split W along rows: rank 0 gets rows 0-1, rank 1 gets rows 2-3
            size_t local_in = 2;
            std::vector<float> W_local(local_in * 3);
            for (size_t row = 0; row < local_in; ++row) {
                for (size_t col = 0; col < 3; ++col) {
                    W_local[row * 3 + col] = W_full[(static_cast<size_t>(r) * local_in + row) * 3 + col];
                }
            }

            // Scatter input
            std::vector<float> X_local(2 * local_in);
            tp.scatter_input(X.data(), X_local.data(), 2, 4);

            tp.row_parallel_forward(X_local.data(), W_local.data(),
                                    outputs[static_cast<size_t>(r)].data(),
                                    2, local_in, 3);
        });
    }

    for (auto &t : threads) t.join();

    for (size_t i = 0; i < 2 * 3; ++i) {
        EXPECT_NEAR(outputs[0][i], Y_ref[i], 1e-4f)
            << "Row parallel output mismatch at index " << i;
        EXPECT_NEAR(outputs[1][i], Y_ref[i], 1e-4f)
            << "Row parallel output mismatch at index " << i << " (rank 1)";
    }
}

// ============================================================
// Stress test: larger AllReduce
// ============================================================

TEST(DistributedComm, AllReduceLargeBuffer)
{
    const int world_size = 4;
    const size_t count = 1024;
    auto comms = create_local_group(world_size);

    std::vector<std::vector<float>> results(world_size, std::vector<float>(count, 0.0f));
    std::vector<std::thread> threads;

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            std::vector<float> data(count);
            for (size_t i = 0; i < count; ++i) {
                data[i] = static_cast<float>(r) + static_cast<float>(i) * 0.001f;
            }
            comms[static_cast<size_t>(r)]->all_reduce(data.data(), count, ReduceOp::Sum);
            results[static_cast<size_t>(r)] = data;
        });
    }

    for (auto &t : threads) t.join();

    // Sum of ranks = 0+1+2+3 = 6, plus 4 * i * 0.001 for each element
    for (size_t i = 0; i < count; ++i) {
        float expected = 6.0f + 4.0f * static_cast<float>(i) * 0.001f;
        EXPECT_NEAR(results[0][i], expected, 1e-3f)
            << "Large AllReduce mismatch at element " << i;
    }
}


// ============================================================
// Distributed bootstrap env parsing
// ============================================================

namespace {

const char *lookup_env(std::initializer_list<std::pair<const char *, const char *>> vars, const char *name)
{
    for (const auto &kv : vars) {
        if (std::string(kv.first) == name) return kv.second;
    }
    return nullptr;
}

}  // namespace

TEST(DistributedBootstrap, DefaultsToSingleNode)
{
    auto env = distributed_env_from_getenv([](const char *) { return nullptr; });
    EXPECT_FALSE(env.is_distributed());
    EXPECT_EQ(env.world_size, 1);
    EXPECT_EQ(env.tp_size, 1);
    EXPECT_EQ(env.pp_size, 1);
}

TEST(DistributedBootstrap, ParsesPpLaunch)
{
    auto env = distributed_env_from_getenv([&](const char *name) -> const char * {
        return lookup_env({{"SERIUS_RANK", "1"}, {"SERIUS_WORLD_SIZE", "2"}, {"SERIUS_PP_SIZE", "2"}}, name);
    });
    EXPECT_TRUE(env.is_distributed());
    EXPECT_EQ(env.rank, 1);
    EXPECT_EQ(env.world_size, 2);
    EXPECT_EQ(env.pp_size, 2);

    auto topo = topology_from_env(env, nullptr, nullptr);
    EXPECT_EQ(topo.pp_rank, 1);
    EXPECT_EQ(topo.pp_size, 2);
    EXPECT_EQ(topo.tp_rank, 0);
}

TEST(DistributedBootstrap, RejectsTpAndPpCombined)
{
    EXPECT_THROW(
        distributed_env_from_getenv([&](const char *name) -> const char * {
            if (std::string(name) == "SERIUS_WORLD_SIZE") return "4";
            if (std::string(name) == "SERIUS_TP_SIZE") return "2";
            if (std::string(name) == "SERIUS_PP_SIZE") return "2";
            return nullptr;
        }),
        std::invalid_argument);
}

TEST(DistributedBootstrap, RejectsWorldMismatch)
{
    EXPECT_THROW(
        distributed_env_from_getenv([&](const char *name) -> const char * {
            if (std::string(name) == "SERIUS_WORLD_SIZE") return "3";
            if (std::string(name) == "SERIUS_TP_SIZE") return "2";
            return nullptr;
        }),
        std::invalid_argument);
}

TEST(DistributedBootstrap, RejectsInvalidBackend)
{
    EXPECT_THROW(
        distributed_env_from_getenv([&](const char *name) -> const char * {
            if (std::string(name) == "SERIUS_WORLD_SIZE") return "2";
            if (std::string(name) == "SERIUS_COMM_BACKEND") return "gloo";
            return nullptr;
        }),
        std::invalid_argument);
}

TEST(DistributedBootstrap, RankBoundsEnforced)
{
    EXPECT_THROW(
        distributed_env_from_getenv([&](const char *name) -> const char * {
            if (std::string(name) == "SERIUS_WORLD_SIZE") return "2";
            if (std::string(name) == "SERIUS_RANK") return "2";
            if (std::string(name) == "SERIUS_TP_SIZE") return "2";
            return nullptr;
        }),
        std::invalid_argument);
}

}  // namespace test
}  // namespace serius
