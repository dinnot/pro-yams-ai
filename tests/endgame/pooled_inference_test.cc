// ---------------------------------------------------------------------------
// pooled_forward must agree with per-row evaluation for every (row stride,
// model width) pair we actually use.
//
// Rows are always written at Traits::kTensorSize; a checkpoint may consume a
// narrower prefix. Building the Torch view at input_size instead reads a
// contiguous block and mis-aligns every row after the first. That shipped in
// endgame_gen_2v2 and invalidated every 2v2 corpus -- row 0 stayed correct, so
// single-row checks and encoder-equivalence tests all passed.
//
// Artifact-independent on purpose: randomly initialised models, no checkpoints,
// so this runs in CI and cannot be skipped for lack of a trained net. The
// earlier version of this check was a manual tool, and it also tested SP3 twice
// because its "checkpoint width" and "forced V1 prefix" were both 2126.
// ---------------------------------------------------------------------------
#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

// The construction that caused the incident, kept so the tests can prove they
// still detect it rather than passing vacuously.
void buggy_forward(ProYamsNet& model, torch::Device device, const float* rows,
                   int count, int width, std::vector<float>& out) {
    out.assign(static_cast<size_t>(count), 0.0f);
    if (count <= 0) return;
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(const_cast<float*>(rows), {count, width}, torch::kFloat32);
    auto r = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    const float* p = r.template data_ptr<float>();
    for (int i = 0; i < count; ++i) out[static_cast<size_t>(i)] = p[i];
}

ModelConfig make_config(int input_size) {
    ModelConfig cfg;
    cfg.input_size = input_size;
    cfg.hidden_layers = 2;
    cfg.hidden_width = 32;      // small: this tests plumbing, not learning
    cfg.architecture = "mlp";
    cfg.output_activation = "sigmoid";
    cfg.loss_function = "bce";
    return cfg;
}

// `stride` floats per row, only the first `width` of which the model consumes.
std::vector<float> random_rows(int count, int stride, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> d(0.0f, 1.0f);
    std::vector<float> rows(static_cast<size_t>(count) * stride);
    for (float& v : rows) v = d(rng);
    return rows;
}

template <typename Traits>
void expect_pooled_matches_per_row(int width, int count, uint64_t seed) {
    ModelTrainer holder(make_config(width), torch::Device(torch::kCPU));
    holder.model_mut().eval();
    const auto rows = random_rows(count, Traits::kTensorSize, seed);

    std::vector<float> batched;
    endgame_tool::pooled_forward<Traits>(holder.model_mut(), torch::Device(torch::kCPU),
                                         rows.data(), count, width, batched);
    ASSERT_EQ(batched.size(), static_cast<size_t>(count));

    for (int i = 0; i < count; ++i) {
        std::vector<float> one;
        endgame_tool::pooled_forward<Traits>(
            holder.model_mut(), torch::Device(torch::kCPU),
            rows.data() + static_cast<size_t>(i) * Traits::kTensorSize, 1, width, one);
        EXPECT_NEAR(one[0], batched[static_cast<size_t>(i)], 1e-5)
            << "row " << i << " of " << count << " at width " << width
            << " (stride " << Traits::kTensorSize << ")";
    }
}

}  // namespace

TEST(PooledInference, Yams2v2NarrowPrefixMatchesPerRow) {
    // The exact configuration that was broken: 2126 consumed of a 2174 stride.
    expect_pooled_matches_per_row<Yams2v2>(Yams2v2::kTensorSizeV1, 64, 11);
}

TEST(PooledInference, Yams2v2FullWidthMatchesPerRow) {
    expect_pooled_matches_per_row<Yams2v2>(Yams2v2::kTensorSize, 64, 22);
}

TEST(PooledInference, Yams1v1NarrowPrefixMatchesPerRow) {
    expect_pooled_matches_per_row<Yams1v1>(Yams1v1::kTensorSizeV1, 64, 33);
}

TEST(PooledInference, Yams1v1FullWidthMatchesPerRow) {
    expect_pooled_matches_per_row<Yams1v1>(Yams1v1::kTensorSize, 64, 44);
}

// Power check: without this, the tests above could pass because the helper and
// the reference share a fault rather than because the helper is right.
TEST(PooledInference, BuggyConstructionIsDetected) {
    const int width = Yams2v2::kTensorSizeV1;
    const int count = 64;
    ModelTrainer holder(make_config(width), torch::Device(torch::kCPU));
    holder.model_mut().eval();
    const auto rows = random_rows(count, Yams2v2::kTensorSize, 55);

    std::vector<float> good, bad;
    endgame_tool::pooled_forward<Yams2v2>(holder.model_mut(), torch::Device(torch::kCPU),
                                          rows.data(), count, width, good);
    buggy_forward(holder.model_mut(), torch::Device(torch::kCPU), rows.data(), count, width, bad);

    int differ = 0;
    for (int i = 0; i < count; ++i) {
        if (std::fabs(good[static_cast<size_t>(i)] - bad[static_cast<size_t>(i)]) > 1e-5) ++differ;
    }
    // Row 0 always agrees; essentially everything after it must not.
    EXPECT_GT(differ, count / 2)
        << "the buggy construction was not detected, so these tests are blind";
}

TEST(PooledInference, RejectsWidthDisagreeingWithModel) {
    ModelTrainer holder(make_config(Yams2v2::kTensorSizeV1), torch::Device(torch::kCPU));
    const auto rows = random_rows(4, Yams2v2::kTensorSize, 66);
    std::vector<float> out;
    EXPECT_THROW(endgame_tool::pooled_forward<Yams2v2>(
                     holder.model_mut(), torch::Device(torch::kCPU), rows.data(), 4,
                     Yams2v2::kTensorSize, out),
                 std::runtime_error);
    EXPECT_THROW(endgame_tool::pooled_forward<Yams2v2>(
                     holder.model_mut(), torch::Device(torch::kCPU), rows.data(), 4, 0, out),
                 std::runtime_error);
}

#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
TEST(PooledInference, V6BuildAcceptsV4AndRejectsSiblingV5) {
    // V4 (1340) is a valid prefix of V6 (1424) and must be accepted.
    expect_pooled_matches_per_row<Yams1v1>(Yams1v1::kTensorSizeV4, 16, 77);

    // V5 (1356, turn flexibility) is an incompatible sibling branch off V4
    // and must be rejected rather than silently fed Group P features.
    {
        ModelConfig v5_cfg = make_config(Yams1v1::kTensorSizeV5);
        v5_cfg.tensor_version = kTensorVersionV5;
        ModelTrainer holder(v5_cfg, torch::Device(torch::kCPU));
        holder.model_mut().eval();
        const auto rows = random_rows(4, Yams1v1::kTensorSize, 88);
        std::vector<float> out;
        EXPECT_THROW(endgame_tool::pooled_forward<Yams1v1>(
                         holder.model_mut(), torch::Device(torch::kCPU),
                         rows.data(), 4, Yams1v1::kTensorSizeV5, out),
                     std::runtime_error);
    }

    // Same contract in versioned_nn_play_turn<Yams1v1>: V4 works, V5 throws.
    PrecomputedTables tables;
    init_precomputed_tables(tables);
    SolverBuffers buffers{};
    SolverConfig greedy{};
    std::vector<float> tensor_buf(
        static_cast<size_t>(kMaxAfterstateRequests) * Yams1v1::kTensorSize);

    {
        ModelConfig v4_cfg = make_config(Yams1v1::kTensorSizeV4);
        v4_cfg.tensor_version = kTensorVersionV4;
        ModelTrainer holder(v4_cfg, torch::Device(torch::kCPU));
        holder.model_mut().eval();
        GameStateT<Yams1v1> state;
        GameContextT<Yams1v1> ctx;
        RNG rng(101);
        init_game<Yams1v1>(state, ctx, rng);
        EXPECT_NO_THROW(versioned_nn_play_turn<Yams1v1>(
            holder.model_mut(), torch::Device(torch::kCPU),
            state, ctx, tables, buffers, tensor_buf, greedy, rng));
    }

    {
        ModelConfig v5_cfg = make_config(Yams1v1::kTensorSizeV5);
        v5_cfg.tensor_version = kTensorVersionV5;
        ModelTrainer holder(v5_cfg, torch::Device(torch::kCPU));
        holder.model_mut().eval();
        GameStateT<Yams1v1> state;
        GameContextT<Yams1v1> ctx;
        RNG rng(102);
        init_game<Yams1v1>(state, ctx, rng);
        EXPECT_THROW(versioned_nn_play_turn<Yams1v1>(
                         holder.model_mut(), torch::Device(torch::kCPU),
                         state, ctx, tables, buffers, tensor_buf, greedy, rng),
                     std::runtime_error);
    }
}
#endif
