#include <chrono>
#include <filesystem>
#include <gtest/gtest.h>
#include "config/config_loader.h"
#include "config/config_printer.h"

TEST(ConfigPrinter, PreservesCorrectedMCTargetModeAndGreedyTemperatures) {
    AppConfig cfg;
    cfg.training.td_mode = TDMode::kMCControl;
    cfg.training.initial_temperature = cfg.training.min_temperature = 0.0;
    const auto path = std::filesystem::temp_directory_path() / ("yams_mc_control_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".yaml");
    save_config(cfg, path.string());
    const auto restored = load_config(path.string());
    std::filesystem::remove(path);
    EXPECT_EQ(restored.training.td_mode, TDMode::kMCControl);
    EXPECT_DOUBLE_EQ(restored.training.initial_temperature, 0.0);
    EXPECT_DOUBLE_EQ(restored.training.min_temperature, 0.0);
}

TEST(ConfigPrinter, PreservesPinnedTrainingAndStudentTensorVersions) {
    AppConfig cfg;
    cfg.training.model.tensor_version = 1;
    cfg.training.model.input_size = Yams1v1::kTensorSizeV1;
    cfg.distil.student_model.tensor_version = 2;
    cfg.distil.student_model.input_size = Yams1v1::kTensorSizeV2;
    const auto name = "yams_tensor_versions_"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+".yaml";
    const auto path = std::filesystem::temp_directory_path()/name;
    save_config(cfg, path.string());
    const auto restored = load_config(path.string());
    std::filesystem::remove(path);
    EXPECT_EQ(restored.training.model.tensor_version, 1);
    EXPECT_EQ(restored.training.model.input_size, Yams1v1::kTensorSizeV1);
    EXPECT_EQ(restored.distil.student_model.tensor_version, 2);
    EXPECT_EQ(restored.distil.student_model.input_size, Yams1v1::kTensorSizeV2);
}

TEST(ConfigPrinter, PreservesAuxiliaryDuelWeight) {
    AppConfig cfg;cfg.training.model.auxiliary_duel_weight=.25;
    const auto path=std::filesystem::temp_directory_path()/("yams_aux_config_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".yaml");
    save_config(cfg,path.string());
    const auto restored=load_config(path.string());std::filesystem::remove(path);
    EXPECT_DOUBLE_EQ(restored.training.model.auxiliary_duel_weight,.25);
}

TEST(ConfigPrinter, PreservesMarginDistributionTrainingScheme) {
    AppConfig cfg;cfg.training.td_mode=TDMode::kMarginMC;
    cfg.training.model.architecture="margin_distribution";
    cfg.training.model.loss_function="margin_ce";
    cfg.training.model.tensor_version=4;cfg.training.model.input_size=1340;
    const auto path=std::filesystem::temp_directory_path()/("yams_margin_config_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".yaml");
    save_config(cfg,path.string());auto restored=load_config(path.string());std::filesystem::remove(path);
    EXPECT_EQ(restored.training.td_mode,TDMode::kMarginMC);
    EXPECT_EQ(restored.training.model.architecture,"margin_distribution");
    EXPECT_EQ(restored.training.model.loss_function,"margin_ce");
    EXPECT_EQ(restored.training.model.tensor_version,4);
}

TEST(ConfigPrinter, PreservesExplicitFixedOpponentStem) {
    AppConfig cfg;cfg.training.fixed_opponent_checkpoint="checkpoints/strong_fixed/parent";
    cfg.training.past_opponent_probability=1;
    const auto path=std::filesystem::temp_directory_path()/("yams_fixed_opponent_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".yaml");
    save_config(cfg,path.string());auto restored=load_config(path.string());std::filesystem::remove(path);
    EXPECT_EQ(restored.training.fixed_opponent_checkpoint,cfg.training.fixed_opponent_checkpoint);
    EXPECT_DOUBLE_EQ(restored.training.past_opponent_probability,1);
}

TEST(ConfigPrinter, PreservesCounterfactualStartRecipe) {
    AppConfig cfg;cfg.training.counterfactual_start_probability=.5;
    cfg.training.counterfactual_max_value_gap=.012;cfg.training.counterfactual_root_copies=20;
    const auto path=std::filesystem::temp_directory_path()/("yams_counterfactual_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".yaml");
    save_config(cfg,path.string());auto restored=load_config(path.string());std::filesystem::remove(path);
    EXPECT_DOUBLE_EQ(restored.training.counterfactual_start_probability,.5);
    EXPECT_DOUBLE_EQ(restored.training.counterfactual_max_value_gap,.012);
    EXPECT_EQ(restored.training.counterfactual_root_copies,20);
}
