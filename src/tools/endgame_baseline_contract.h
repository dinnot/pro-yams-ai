#pragma once

#include <stdexcept>
#include <type_traits>
#include <string>
#include <optional>

#include <yaml-cpp/yaml.h>

#include "engine/game_traits.h"
#include "model/model_config.h"

namespace endgame_tool {

struct BaselineContract {
    int input_size = 0;
    int hidden_layers = 0;
    int hidden_width = 0;
    std::string architecture;
    std::string output_activation;
    std::string loss_function;
    bool use_duel_margin_maximization = true;
    std::optional<bool> lucky_yams;
};

inline BaselineContract load_baseline_contract(const std::string& path) {
    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception& error) {
        throw std::runtime_error("cannot read baseline YAML '" + path + "': " +
                                 error.what());
    }
    const YAML::Node training = root["training"];
    const YAML::Node model = training ? training["model"] : YAML::Node{};
    if (!training || !model || !model["input_size"] ||
        !model["hidden_layers"] || !model["hidden_width"] ||
        !model["architecture"] || !model["output_activation"] ||
        !model["loss_function"] || !training["use_duel_margin_maximization"]) {
        throw std::runtime_error(
            "baseline YAML must explicitly record architecture and target semantics");
    }
    BaselineContract contract;
    contract.input_size = model["input_size"].as<int>();
    contract.hidden_layers = model["hidden_layers"].as<int>();
    contract.hidden_width = model["hidden_width"].as<int>();
    contract.architecture = model["architecture"].as<std::string>();
    contract.output_activation = model["output_activation"].as<std::string>();
    contract.loss_function = model["loss_function"].as<std::string>();
    contract.use_duel_margin_maximization =
        training["use_duel_margin_maximization"].as<bool>();
    if (training["yams_first_roll_bonus"]) {
        contract.lucky_yams = training["yams_first_roll_bonus"].as<bool>();
    }
    return contract;
}

// Templated on the traits so the 2v2 tools can validate their own baselines.
// Defaulted to Yams1v1 so every existing call site is unchanged.
template <typename Traits>
constexpr int expected_game_variant() {
    return std::is_same_v<Traits, Yams1v1> ? kGameVariant1v1 : kGameVariant2v2;
}

template <typename Traits = Yams1v1>
inline BaselineContract validate_baseline_contract(
    const std::string& path, const ModelConfig& checkpoint) {
    const BaselineContract contract = load_baseline_contract(path);
    if (checkpoint.game_variant != expected_game_variant<Traits>() ||
        contract.input_size != checkpoint.input_size ||
        contract.hidden_layers != checkpoint.hidden_layers ||
        contract.hidden_width != checkpoint.hidden_width ||
        contract.architecture != checkpoint.architecture ||
        !is_compatible_tensor_layout<Traits>(checkpoint.tensor_version,
                                             checkpoint.input_size)) {
        throw std::runtime_error(
            "baseline YAML does not match checkpoint metadata: yaml=" +
            std::to_string(contract.input_size) + "/" +
            std::to_string(contract.hidden_layers) + "x" +
            std::to_string(contract.hidden_width) + "/" + contract.architecture +
            ", checkpoint=" + std::to_string(checkpoint.input_size) + "/" +
            std::to_string(checkpoint.hidden_layers) + "x" +
            std::to_string(checkpoint.hidden_width) + "/" +
            checkpoint.architecture);
    }
    if (contract.output_activation != "sigmoid" ||
        checkpoint.output_activation != "sigmoid" ||
        contract.loss_function != "bce" ||
        contract.use_duel_margin_maximization) {
        throw std::runtime_error(
            "baseline YAML must explicitly confirm sigmoid/BCE win probabilities");
    }
    return contract;
}

}  // namespace endgame_tool
