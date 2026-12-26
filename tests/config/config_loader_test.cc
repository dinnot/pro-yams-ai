#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>
#include "config/config_loader.h"
#include "config/config_printer.h"
#include "config/config_validator.h"

TEST(ConfigLoader, TrainingSeedRoutesFromCLIRegardlessOfArgumentOrder) {
    AppConfig cfg;
    EXPECT_FALSE(cfg.training.seed.has_value());
    std::vector<std::string> args={"test","--seed","3280000000","--mode","train"};
    std::vector<char*> argv;for(auto& a:args)argv.push_back(a.data());
    apply_cli_overrides(cfg,argv.size(),argv.data());
    ASSERT_TRUE(cfg.training.seed.has_value());
    EXPECT_EQ(*cfg.training.seed,3280000000ULL);
    EXPECT_EQ(cfg.seed,3280000000ULL);
}

TEST(ConfigLoader, TrainingSeedIncludingZeroSurvivesSavedResumeConfig) {
    for(auto value:{0ULL,3280000000ULL}) {
        AppConfig cfg;cfg.mode="train";cfg.training.seed=value;
        auto path=std::filesystem::temp_directory_path()/("training_seed_"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".yaml");
        save_config(cfg,path.string());auto restored=load_config(path.string());
        std::filesystem::remove(path);
        ASSERT_TRUE(restored.training.seed.has_value());EXPECT_EQ(*restored.training.seed,value);
    }
}

TEST(ConfigLoader, EvaluationSeedDoesNotEnableTrainingSeed) {
    AppConfig cfg;
    std::vector<std::string> args={"test","--mode","eval","--seed","77"};
    std::vector<char*> argv;for(auto& a:args)argv.push_back(a.data());
    apply_cli_overrides(cfg,argv.size(),argv.data());
    EXPECT_EQ(cfg.seed,77);EXPECT_FALSE(cfg.training.seed.has_value());
}

TEST(ConfigLoader, PartialResumeOverlayPreservesSeedAndModelSettings) {
    const auto directory = std::filesystem::temp_directory_path() /
        ("resume_overlay_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(directory);
    AppConfig saved;
    saved.mode = "train";
    saved.training.seed = 3280000000ULL;
    saved.training.model.hidden_width = 384;
    saved.training.initial_temperature = 1e-9;
    saved.training.model.tensor_version = 1;
    saved.distil.student_model.tensor_version = 1;
    save_config(saved, (directory / "config.yaml").string());
    const auto overlay = directory / "partial.yaml";
    std::ofstream(overlay) << "num_steps: 3\ntraining:\n  checkpoint_dir: resumed_output\ndistil:\n  max_steps: 4\n";
    std::vector<std::string> args = {"test", "--resume", directory.string(), "--config", overlay.string()};
    std::vector<char*> argv;
    for (auto& argument : args) argv.push_back(argument.data());
    const auto restored = load_config(argv.size(), argv.data());
    std::filesystem::remove_all(directory);
    EXPECT_EQ(restored.training.seed, saved.training.seed);
    EXPECT_EQ(restored.training.model.hidden_width, 384);
    EXPECT_EQ(restored.training.model.tensor_version, 1);
    EXPECT_EQ(restored.training.model.input_size, Yams1v1::kTensorSizeV1);
    EXPECT_EQ(restored.distil.student_model.tensor_version, 1);
    EXPECT_EQ(restored.distil.max_steps, 4);
    EXPECT_DOUBLE_EQ(restored.training.initial_temperature, 1e-9);
    EXPECT_EQ(restored.num_steps, 3);
    EXPECT_EQ(restored.training.checkpoint_dir, "resumed_output");
    EXPECT_EQ(restored.resume_path, directory.string());
}

TEST(ConfigLoader, GameVariant2v2SetsTensorVersionAndPassesValidation) {
    for (const std::string& mode : {"train", "distil"}) {
        AppConfig cfg = default_config();
        std::vector<std::string> args = {"test", "--mode", mode, "--game_variant", "2v2"};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        apply_cli_overrides(cfg, static_cast<int>(argv.size()), argv.data());

        const ModelConfig& m = (mode == "distil") ? cfg.distil.student_model : cfg.training.model;
        EXPECT_EQ(m.game_variant, kGameVariant2v2) << "mode=" << mode;
        EXPECT_EQ(m.tensor_version, latest_tensor_version_for_game(2)) << "mode=" << mode;
        EXPECT_EQ(m.input_size, Yams2v2::kTensorSize) << "mode=" << mode;

        const auto validation = validate_config(cfg);
        EXPECT_TRUE(validation.ok)
            << "mode=" << mode << " error="
            << (validation.errors.empty() ? "" : validation.errors.front());

        // Switching back to 1v1 restores 1v1's latest tensor version and width.
        std::vector<std::string> back_args = {"test", "--mode", mode, "--game_variant", "1v1"};
        std::vector<char*> back_argv;
        for (auto& a : back_args) back_argv.push_back(a.data());
        apply_cli_overrides(cfg, static_cast<int>(back_argv.size()), back_argv.data());

        EXPECT_EQ(m.game_variant, kGameVariant1v1) << "mode=" << mode;
        EXPECT_EQ(m.tensor_version, latest_tensor_version_for_game(kGameVariant1v1)) << "mode=" << mode;
        EXPECT_EQ(m.input_size, Yams1v1::kTensorSize) << "mode=" << mode;
        EXPECT_TRUE(validate_config(cfg).ok) << "mode=" << mode;
    }
}
