// Tests for append-only checkpoint widening in ModelTrainer::load_weights.
//
// A tensor version bump appends feature groups, so a checkpoint trained on the
// older layout has a narrower input layer than the current model. Warm-starting
// across that bump is only useful if it is LOSSLESS: the widened network must
// compute exactly what the checkpoint did on the shared prefix, so a run
// resumed this way starts at precisely the old strength rather than somewhere
// near it. These tests pin that property rather than merely "it loaded".

#include <filesystem>
#include <string>

#include <gtest/gtest.h>
#include <torch/torch.h>

#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "engine/game_traits.h"
#include "model/trainer.h"

namespace {

constexpr int kOldInput = 986;   // V1
constexpr int kNewInput = 1010;  // V2 (Group G)

ModelConfig make_cfg(int input_size) {
    ModelConfig cfg;
    cfg.input_size       = input_size;
    cfg.hidden_layers    = 3;
    cfg.hidden_width     = 32;   // small: these tests are about shapes, not scale
    cfg.architecture     = "mlp";
    cfg.output_activation = "sigmoid";
    cfg.loss_function    = "bce";
    return cfg;
}

std::string temp_stem(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / "pro_yams_widen_test";
    std::filesystem::create_directories(dir);
    return (dir / name).string();
}

}  // namespace

// The core guarantee: on inputs whose appended columns are zero, the widened
// model reproduces the narrow model's output exactly.
TEST(WidenInput, WarmStartIsFunctionIdentical) {
    const torch::Device cpu(torch::kCPU);
    const std::string stem = temp_stem("identical");

    ModelTrainer narrow(make_cfg(kOldInput), cpu);
    narrow.save_checkpoint(stem, /*training_step=*/1234, /*temperature=*/0.5,
                           /*epsilon=*/0.0);

    torch::manual_seed(7);
    auto x_old = torch::randn({16, kOldInput});
    auto x_new = torch::zeros({16, kNewInput});
    x_new.narrow(1, 0, kOldInput).copy_(x_old);

    torch::Tensor expected;
    {
        torch::NoGradGuard g;
        narrow.model_mut().eval();
        expected = narrow.model_mut().forward(x_old);
    }

    ModelTrainer wide(make_cfg(kNewInput), cpu);
    ASSERT_NO_THROW(wide.load_weights(stem));

    torch::Tensor actual;
    {
        torch::NoGradGuard g;
        wide.model_mut().eval();
        actual = wide.model_mut().forward(x_new);
    }

    EXPECT_TRUE(torch::allclose(expected, actual, /*rtol=*/1e-5, /*atol=*/1e-6))
        << "max abs diff = "
        << (expected - actual).abs().max().item<double>();

    std::filesystem::remove(stem + ".model");
    std::filesystem::remove(stem + ".optimizer");
}

// The appended columns must start at exactly zero — that is what makes the
// warm start lossless, and it is easy to break by forgetting to clear them.
TEST(WidenInput, AppendedColumnsAreZeroed) {
    const torch::Device cpu(torch::kCPU);
    const std::string stem = temp_stem("zeroed");

    ModelTrainer narrow(make_cfg(kOldInput), cpu);
    narrow.save_checkpoint(stem, 0, 0.0, 0.0);

    ModelTrainer wide(make_cfg(kNewInput), cpu);
    ASSERT_NO_THROW(wide.load_weights(stem));

    auto params = wide.model_mut().named_parameters();
    torch::Tensor* w = params.find("hidden_blocks.0.weight");
    ASSERT_NE(w, nullptr);
    ASSERT_EQ(w->size(1), kNewInput);

    auto appended = w->narrow(1, kOldInput, kNewInput - kOldInput);
    EXPECT_EQ(appended.abs().sum().item<double>(), 0.0);

    // ...and the shared prefix must NOT be zero, i.e. real weights arrived.
    auto prefix = w->narrow(1, 0, kOldInput);
    EXPECT_GT(prefix.abs().sum().item<double>(), 0.0);

    std::filesystem::remove(stem + ".model");
    std::filesystem::remove(stem + ".optimizer");
}

// Narrowing has no meaning under an append-only layout and must be refused
// rather than silently truncating a model.
TEST(WidenInput, NarrowingIsRejected) {
    const torch::Device cpu(torch::kCPU);
    const std::string stem = temp_stem("narrowing");

    ModelTrainer wide(make_cfg(kNewInput), cpu);
    wide.save_checkpoint(stem, 0, 0.0, 0.0);

    ModelTrainer narrow(make_cfg(kOldInput), cpu);
    EXPECT_THROW(narrow.load_weights(stem), std::runtime_error);

    std::filesystem::remove(stem + ".model");
    std::filesystem::remove(stem + ".optimizer");
}

// End-to-end on the real production checkpoint. The synthetic tests above use
// a 32-wide toy net; this pins the property on selfplay10 itself, which is the
// checkpoint Run A actually warm-starts from. Skipped when the checkpoint is
// absent so the suite still runs on a fresh clone.
TEST(WidenInput, RealSelfplay10CheckpointWidensLosslessly) {
    const std::string stem =
        "checkpoints/mlp-256/selfplay10/checkpoint_step_500000";
    if (!std::filesystem::exists(stem + ".model")) {
        GTEST_SKIP() << "selfplay10 checkpoint not present";
    }

    const torch::Device cpu(torch::kCPU);
    ModelConfig src_cfg = ModelTrainer::config_from_checkpoint(stem);
    ASSERT_GT(src_cfg.input_size, 0);
    ASSERT_LT(src_cfg.input_size, Yams1v1::kTensorSize)
        << "expected an older-version checkpoint to widen";

    ModelConfig wide_cfg = src_cfg;
    wide_cfg.input_size = Yams1v1::kTensorSize;

    ModelTrainer narrow(src_cfg, cpu);
    ASSERT_NO_THROW(narrow.load_weights(stem));
    ModelTrainer wide(wide_cfg, cpu);
    ASSERT_NO_THROW(wide.load_weights(stem));

    torch::manual_seed(3);
    auto x_old = torch::randn({32, src_cfg.input_size});
    auto x_new = torch::zeros({32, wide_cfg.input_size});
    x_new.narrow(1, 0, src_cfg.input_size).copy_(x_old);

    torch::NoGradGuard g;
    narrow.model_mut().eval();
    wide.model_mut().eval();
    auto diff = (narrow.model_mut().forward(x_old) -
                 wide.model_mut().forward(x_new)).abs().max().item<double>();
    EXPECT_LT(diff, 1e-6) << "max |output diff| = " << diff;
}

// Same-width loads must keep taking the ordinary path.
TEST(WidenInput, EqualWidthStillLoads) {
    const torch::Device cpu(torch::kCPU);
    const std::string stem = temp_stem("equal");

    ModelTrainer a(make_cfg(kNewInput), cpu);
    a.save_checkpoint(stem, 0, 0.0, 0.0);

    torch::manual_seed(11);
    auto x = torch::randn({8, kNewInput});
    torch::Tensor expected;
    {
        torch::NoGradGuard g;
        a.model_mut().eval();
        expected = a.model_mut().forward(x);
    }

    ModelTrainer b(make_cfg(kNewInput), cpu);
    ASSERT_NO_THROW(b.load_weights(stem));
    torch::Tensor actual;
    {
        torch::NoGradGuard g;
        b.model_mut().eval();
        actual = b.model_mut().forward(x);
    }
    EXPECT_TRUE(torch::allclose(expected, actual, 1e-5, 1e-6));

    std::filesystem::remove(stem + ".model");
    std::filesystem::remove(stem + ".optimizer");
}
