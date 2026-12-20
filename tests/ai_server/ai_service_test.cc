#include "ai_server/ai_service.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "engine/constants.h"
#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "solver/dp_tables.h"
#include "solver/precomputed_tables.h"

namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* prev = std::getenv(name)) {
            had_prev_ = true;
            prev_value_ = prev;
        }
        ::setenv(name, value, 1);
    }

    ~ScopedEnvVar() {
        if (had_prev_) {
            ::setenv(name_.c_str(), prev_value_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    std::string name_;
    bool had_prev_ = false;
    std::string prev_value_;
};

class ThrowingDPBackend final : public DPDistilledBackend {
public:
    explicit ThrowingDPBackend(std::function<void()> throw_fn)
        : throw_fn_(std::move(throw_fn)) {}

    float upper_prob(Variant, const int8_t[6], int, int) const override {
        throw_fn_();
        return 0.0f;
    }

    float upper_ev(Variant, const int8_t[6], int, int) const override {
        throw_fn_();
        return 0.0f;
    }

    float middle_prob(Variant, const int8_t[3], int) const override {
        throw_fn_();
        return 0.0f;
    }

    float middle_ev(Variant, const int8_t[3], int) const override {
        throw_fn_();
        return 0.0f;
    }

    float lower_prob(Variant, const int8_t[5], int) const override {
        throw_fn_();
        return 0.0f;
    }

    float lower_ev(Variant, const int8_t[5], int) const override {
        throw_fn_();
        return 0.0f;
    }

    bool supports_variance() const override { return true; }

    float upper_var(Variant, const int8_t[6], int, int) const override {
        throw_fn_();
        return 0.0f;
    }

    float middle_var(Variant, const int8_t[3], int) const override {
        throw_fn_();
        return 0.0f;
    }

    float lower_var(Variant, const int8_t[5], int) const override {
        throw_fn_();
        return 0.0f;
    }

private:
    std::function<void()> throw_fn_;
};

std::unique_ptr<PrecomputedTables> make_tables_with_throwing_dp(
    std::function<void()> throw_fn) {
    auto tables = std::make_unique<PrecomputedTables>();
    {
        ScopedEnvVar no_dp("PRO_YAMS_NO_DP", "1");
        init_precomputed_tables(*tables);
    }
    tables->dp_tables.distilled =
        std::make_unique<ThrowingDPBackend>(std::move(throw_fn));
    return tables;
}

std::unique_ptr<InferenceEngine> make_dummy_engine(int input_size) {
    ModelConfig cfg;
    cfg.game_variant = 1;
    cfg.input_size = input_size;
    cfg.hidden_layers = 1;
    cfg.hidden_width = 8;
    auto model = std::make_shared<ProYamsNet>(cfg);
    auto engine = std::make_unique<InferenceEngine>(model, torch::Device(torch::kCPU));
    engine->set_dummy_mode(true);
    return engine;
}

proyams::ai::ActionRequest make_valid_1v1_request() {
    proyams::ai::ActionRequest req;
    req.set_variant(proyams::ai::ONE_V_ONE);
    for (int i = 0; i < Yams1v1::kNumPlayers * kNumColumns * kNumRows; ++i) {
        req.add_cells(-1);
    }
    for (int c = 0; c < kNumColumns; ++c) {
        req.add_coefficients(kCoefficients[c]);
    }
    req.set_current_player(0);
    for (int8_t d : {1, 2, 3, 4, 5}) {
        req.add_dice(d);
    }
    req.set_rolls_left(2);
    return req;
}

}  // namespace

TEST(YamsAIServiceTest, GetActionReturnsInternalOnInvalidArgumentException) {
    auto tables = make_tables_with_throwing_dp([]() {
        throw std::invalid_argument("invalid nonnegative raw-score moments");
    });
    auto engine = make_dummy_engine(Yams1v1::kTensorSize);
    YamsAIServiceImpl<Yams1v1> service(*tables, *engine);

    const auto req = make_valid_1v1_request();
    proyams::ai::ActionResponse resp;

    const grpc::Status status = service.GetAction(nullptr, &req, &resp);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_NE(status.error_message().find("invalid nonnegative raw-score moments"),
              std::string::npos)
        << "actual error_message: " << status.error_message();
}

TEST(YamsAIServiceTest, GetActionReturnsInternalOnRuntimeError) {
    auto tables = make_tables_with_throwing_dp([]() {
        throw std::runtime_error("simulated DP failure");
    });
    auto engine = make_dummy_engine(Yams1v1::kTensorSize);
    YamsAIServiceImpl<Yams1v1> service(*tables, *engine);

    const auto req = make_valid_1v1_request();
    proyams::ai::ActionResponse resp;

    const grpc::Status status = service.GetAction(nullptr, &req, &resp);
    EXPECT_EQ(status.error_code(), grpc::StatusCode::INTERNAL);
    EXPECT_NE(status.error_message().find("simulated DP failure"),
              std::string::npos)
        << "actual error_message: " << status.error_message();
}
