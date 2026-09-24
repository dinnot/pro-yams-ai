#include <gtest/gtest.h>
#include <limits>
#include <filesystem>
#include <fstream>
#include <chrono>
#include "config/config_validator.h"

static AppConfig corrected_config() {
    AppConfig cfg;
    cfg.mode = "train";
    auto& t = cfg.training;
    t.td_mode = TDMode::kMCControl;
    t.initial_temperature = t.min_temperature = t.temperature_decay_start_value = 0.0;
    t.initial_heuristic_weight = 0.0;
    t.use_duel_margin_maximization = false;
    t.model.output_activation = "sigmoid";
    t.model.loss_function = "mse";
    return cfg;
}

TEST(ConfigValidator, CorrectedMCAcceptsOnlySupportedGreedyRegressionRecipe) {
    const auto valid = corrected_config();
    ASSERT_TRUE(validate_config(valid).ok);
    auto c = valid; c.training.initial_temperature = .001;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.temperature_decay_start_value = .001;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.model.loss_function = "bce";
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.initial_heuristic_weight = .1;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.use_pbrs = true;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.use_duel_margin_maximization = true;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.initial_epsilon = .1;
    EXPECT_FALSE(validate_config(c).ok);
    c = valid; c.training.td_mode = TDMode::kTDLambda;
    EXPECT_FALSE(validate_config(c).ok);  // Existing modes retain positive-temperature validation.
}

TEST(ConfigValidator, CounterfactualStartsRequireCorrectedGreedy1v1AndFiniteSettings) {
    auto valid=corrected_config();valid.training.counterfactual_start_probability=.5;
    valid.training.counterfactual_root_copies=20;ASSERT_TRUE(validate_config(valid).ok);
    auto cfg=valid;cfg.training.counterfactual_start_probability=-.1;EXPECT_FALSE(validate_config(cfg).ok);
    cfg=valid;cfg.training.counterfactual_start_probability=1.1;EXPECT_FALSE(validate_config(cfg).ok);
    cfg=valid;cfg.training.counterfactual_max_value_gap=std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(validate_config(cfg).ok);
    cfg=valid;cfg.training.counterfactual_root_copies=0;EXPECT_FALSE(validate_config(cfg).ok);
    cfg=valid;cfg.training.td_mode=TDMode::kMC;cfg.training.initial_temperature=cfg.training.min_temperature=.001;
    EXPECT_FALSE(validate_config(cfg).ok);
}

TEST(ConfigValidator, AuxiliaryDuelWeightRequiresSupportedFiniteTrainingRecipe) {
    auto cfg = corrected_config();
    cfg.training.td_mode = TDMode::kTDLambda;
    cfg.training.initial_temperature = cfg.training.min_temperature =
        cfg.training.temperature_decay_start_value = .001;
    cfg.training.model.output_activation="sigmoid";
    cfg.training.model.loss_function="bce";
    ASSERT_TRUE(validate_config(cfg).ok);
    cfg.training.model.auxiliary_duel_weight=.25;
#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
    EXPECT_TRUE(validate_config(cfg).ok);
#else
    EXPECT_FALSE(validate_config(cfg).ok);
#endif
    cfg.training.model.auxiliary_duel_weight=-1;
    EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.model.auxiliary_duel_weight=std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.model.auxiliary_duel_weight=.25;
    cfg.training.model.loss_function="mse";
    EXPECT_FALSE(validate_config(cfg).ok);
}

TEST(ConfigValidator, ColumnResidualRequiresCompleteV4InputsAndNoAuxiliaryHead) {
    auto cfg=corrected_config();
    cfg.training.model.architecture="column_residual";
    cfg.training.model.tensor_version=4;cfg.training.model.input_size=1340;
#ifdef PRO_YAMS_DP_DUEL_EXPERIMENT
    EXPECT_TRUE(validate_config(cfg).ok);
#else
    EXPECT_FALSE(validate_config(cfg).ok);
#endif
    cfg.training.model.tensor_version=1;cfg.training.model.input_size=986;
    EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.model.tensor_version=4;cfg.training.model.input_size=1340;
    cfg.training.model.auxiliary_duel_weight=.25;
    EXPECT_FALSE(validate_config(cfg).ok);
}

TEST(ConfigValidator, DistributionalMarginsRequireTheirMatchedTargetAndModel) {
    auto cfg=corrected_config();
    cfg.training.td_mode=TDMode::kMarginMC;
    cfg.training.initial_temperature=cfg.training.min_temperature=cfg.training.temperature_decay_start_value=.001;
    cfg.training.model.architecture="margin_distribution";cfg.training.model.loss_function="margin_ce";
    cfg.training.model.tensor_version=4;cfg.training.model.input_size=1340;
#ifdef PRO_YAMS_DP_DUEL_EXPERIMENT
    EXPECT_TRUE(validate_config(cfg).ok);
#else
    EXPECT_FALSE(validate_config(cfg).ok);
#endif
    cfg.training.td_mode=TDMode::kMC;EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.td_mode=TDMode::kMarginMC;cfg.training.use_pbrs=true;EXPECT_FALSE(validate_config(cfg).ok);
}

TEST(ConfigValidator, ExplicitFixedOpponentRequiresAnEnabledExistingModel) {
    auto cfg=corrected_config();
    auto stem=(std::filesystem::temp_directory_path()/("fixed_opp_validation_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    cfg.training.fixed_opponent_checkpoint=stem;
    cfg.training.past_opponent_probability=1;
    EXPECT_FALSE(validate_config(cfg).ok);
    std::ofstream(stem+".model")<<"fixture: loading validation is the trainer's responsibility";
    EXPECT_TRUE(validate_config(cfg).ok);
    cfg.training.past_opponent_probability=0;EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.past_opponent_probability=1.1;EXPECT_FALSE(validate_config(cfg).ok);
    cfg.training.past_opponent_probability=std::numeric_limits<double>::quiet_NaN();EXPECT_FALSE(validate_config(cfg).ok);
    std::filesystem::remove(stem+".model");
}
