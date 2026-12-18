#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "engine/board_init.h"
#include "engine/constants.h"
#include "engine/game_flow.h"
#include "engine/placement.h"
#include "engine/rng.h"
#include "engine/tensor.h"
#include "solver/dp_tables.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {

// RAII guard to set PRO_YAMS_NO_DP temporarily and restore any prior value
// (or unset it) on scope exit so other tests in the binary are unaffected.
class EnvVarGuard {
public:
    EnvVarGuard(const char* name, const char* value) : name_(name) {
        if (const char* prev = std::getenv(name_)) {
            had_prev_ = true;
            prev_ = prev;
        }
        ::setenv(name_, value, 1);
    }

    ~EnvVarGuard() {
        if (had_prev_) {
            ::setenv(name_, prev_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }

    EnvVarGuard(const EnvVarGuard&) = delete;
    EnvVarGuard& operator=(const EnvVarGuard&) = delete;

private:
    const char* name_;
    bool had_prev_ = false;
    std::string prev_;
};

struct StubDistilledConfig {
    float upper_ev = 0.0f;
    float middle_ev = 0.0f;
    float lower_ev = 0.0f;
    float upper_var = 0.0f;
    float middle_var = 0.0f;
    float lower_var = 0.0f;
    float upper_prob = 0.25f;
    float middle_prob = 0.25f;
    float lower_prob = 0.25f;
};

class StubDistilledVarianceBackend final : public DPDistilledBackend {
public:
    explicit StubDistilledVarianceBackend(StubDistilledConfig cfg) : cfg_(cfg) {}

    float upper_prob(Variant, const int8_t[6], int, int) const override {
        return cfg_.upper_prob;
    }
    float upper_ev(Variant, const int8_t[6], int, int) const override {
        return cfg_.upper_ev;
    }
    float middle_prob(Variant, const int8_t[3], int) const override {
        return cfg_.middle_prob;
    }
    float middle_ev(Variant, const int8_t[3], int) const override {
        return cfg_.middle_ev;
    }
    float lower_prob(Variant, const int8_t[5], int) const override {
        return cfg_.lower_prob;
    }
    float lower_ev(Variant, const int8_t[5], int) const override {
        return cfg_.lower_ev;
    }

    bool supports_variance() const override { return true; }
    float upper_var(Variant, const int8_t[6], int, int) const override {
        return cfg_.upper_var;
    }
    float middle_var(Variant, const int8_t[3], int) const override {
        return cfg_.middle_var;
    }
    float lower_var(Variant, const int8_t[5], int) const override {
        return cfg_.lower_var;
    }

private:
    StubDistilledConfig cfg_;
};

PrecomputedTables make_tables_with_stub(const StubDistilledConfig& cfg) {
    PrecomputedTables tables;
    {
        EnvVarGuard no_dp_guard("PRO_YAMS_NO_DP", "1");
        init_precomputed_tables(tables);
    }
    tables.dp_tables.distilled = std::make_unique<StubDistilledVarianceBackend>(cfg);
    return tables;
}

void init_scratched_free_column_state(GameStateT<Yams1v1>& gs,
                                      GameContextT<Yams1v1>& ctx) {
    RNG rng(12345);
    init_game<Yams1v1>(gs, ctx, rng);
    gs.board.current_player = 0;
    gs.rolls_left = 0;

    for (int row = 0; row < kNumRows; ++row) {
        apply_placement<Yams1v1>(/*player=*/0, kColFree, row, /*score=*/0,
                                 gs.board, ctx);
    }
}

void expect_all_finite(const std::vector<float>& tensor, const char* label) {
    for (std::size_t i = 0; i < tensor.size(); ++i) {
        EXPECT_TRUE(std::isfinite(tensor[i]))
            << label << " produced non-finite value at index " << i
            << ": " << tensor[i];
    }
}

void verify_single_and_batch_finite(const StubDistilledConfig& cfg) {
    const PrecomputedTables tables = make_tables_with_stub(cfg);

    GameStateT<Yams1v1> gs;
    GameContextT<Yams1v1> ctx;
    init_scratched_free_column_state(gs, ctx);

    ASSERT_EQ(ctx.upper_sum[0][kColFree], 0);
    for (int row = 0; row < kNumRows; ++row) {
        ASSERT_EQ(gs.board.cells[0][kColFree][row], 0);
    }

    SolverBuffers buffers;
    solver_get_requests<Yams1v1>(gs, ctx, tables, buffers);
    ASSERT_GT(buffers.request_count, 0);

    std::vector<float> single_out(static_cast<std::size_t>(Yams1v1::kTensorSize), 0.0f);
    ASSERT_NO_THROW(generate_tensor<Yams1v1>(
        gs.board, ctx, gs.board.current_player, tables, single_out.data()));
    expect_all_finite(single_out, "generate_tensor<Yams1v1>");

    const int n = buffers.request_count;
    std::vector<float> batch_out(
        static_cast<std::size_t>(n) * static_cast<std::size_t>(Yams1v1::kTensorSize),
        0.0f);
    ASSERT_NO_THROW(generate_tensor_batch<Yams1v1>(
        gs.board, ctx, gs.board.current_player,
        buffers.requests, n, tables, batch_out.data()));
    expect_all_finite(batch_out, "generate_tensor_batch<Yams1v1>");
}

}  // namespace

TEST(TensorDistilledRiskTest, ZeroEvWithPositiveVarianceIsFinite) {
    StubDistilledConfig cfg;
    cfg.upper_ev = 0.0f;
    cfg.middle_ev = 0.0f;
    cfg.lower_ev = 0.0f;
    cfg.upper_var = 25.0f;
    cfg.middle_var = 4.0f;
    cfg.lower_var = 9.0f;
    verify_single_and_batch_finite(cfg);
}

TEST(TensorDistilledRiskTest, SentinelNegativeEvWithPositiveVarianceIsFinite) {
    StubDistilledConfig cfg;
    cfg.upper_ev = -1.0e30f;
    cfg.middle_ev = -1.0e30f;
    cfg.lower_ev = -1.0e30f;
    cfg.upper_var = 25.0f;
    cfg.middle_var = 4.0f;
    cfg.lower_var = 9.0f;
    verify_single_and_batch_finite(cfg);
}

TEST(TensorDistilledRiskTest, MixedSentinelAndSmallNegativeEvWithPositiveVarianceIsFinite) {
    StubDistilledConfig cfg;
    cfg.upper_ev = -1.0e30f;
    cfg.middle_ev = -5.0f;
    cfg.lower_ev = -1.0e30f;
    cfg.upper_var = 25.0f;
    cfg.middle_var = 4.0f;
    cfg.lower_var = 9.0f;
    verify_single_and_batch_finite(cfg);
}
