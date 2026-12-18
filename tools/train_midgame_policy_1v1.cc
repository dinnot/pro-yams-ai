// Direct paired-policy improvement with a KL constraint to the frozen parent.
// Root means and ordinary-position values preserve the scalar evaluation scale.
// This custom midgame objective does not change the standard self-play pipeline.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <torch/torch.h>
#include <nlohmann/json.hpp>
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "model/trainer.h"

using Json = nlohmann::json;
namespace fs = std::filesystem;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Json read_json(const fs::path& path) {
    std::ifstream f(path); Json j; f >> j; return j;
}

std::vector<float> read_states(const fs::path& path, size_t count) {
    require(fs::file_size(path) == count*sizeof(float), "wrong state file size: " + path.string());
    std::vector<float> values(count);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(values.data()), values.size()*sizeof(float));
    require(bool(f), "cannot read state data");
    for (float v : values) if (!std::isfinite(v)) throw std::runtime_error("nonfinite feature");
    return values;
}

void save_json(const fs::path& path, const Json& j) {
    std::ofstream f(path); f << j.dump(2) << '\n'; f.close();
    require(bool(f), "cannot write " + path.string());
}

Json evaluate_branch_fit(ProYamsNet& model, const torch::Tensor& states, const Json& branch, int step) {
    torch::NoGradGuard ng;
    const bool was_training = model.is_training();
    model.eval();
    auto values = model.forward(states).to(torch::kCPU).contiguous().view({-1});
    const float* predictions = values.data_ptr<float>();
    double relative = 0, root_mean = 0;
    size_t offset = 0;
    for (const auto& root : branch.at("results")) {
        const auto& actions = root.at("actions");
        require(actions.size() >= 2, "validation root needs alternatives");
        double p_mean = 0, q_mean = 0;
        for (size_t a = 0; a < actions.size(); ++a) {
            const double q = actions[a].at("adjusted_score");
            require(offset+a < static_cast<size_t>(values.numel()) && std::isfinite(q) &&
                    std::isfinite(predictions[offset+a]), "invalid validation value");
            p_mean += predictions[offset+a]/actions.size();
            q_mean += q/actions.size();
        }
        root_mean += (p_mean-q_mean)*(p_mean-q_mean);
        for (size_t a = 0; a < actions.size(); ++a) {
            const double error = (predictions[offset+a]-p_mean) -
                                 (actions[a].at("adjusted_score").get<double>()-q_mean);
            relative += error*error/actions.size();
        }
        offset += actions.size();
    }
    require(offset == static_cast<size_t>(values.numel()) && offset > 0, "validation row count mismatch");
    model.train(was_training);
    const double roots = branch.at("results").size();
    return {{"step", step}, {"relative_mse", relative/roots}, {"root_mean_mse", root_mean/roots}};
}

int main(int argc, char** argv) try {
    std::string branch_report, anchor_data, parent, out, device_name = "cuda", validation_report;
    std::set<int> save_steps{500};
    int steps = 2000, roots_per_batch = 64, anchor_batch = 4096;
    double lr = 1e-5;
    uint64_t seed = 2320000000;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { require(++i < argc, "missing value for " + a); return argv[i]; };
        if (a == "--branch-report") branch_report = next();
        else if (a == "--anchor-data") anchor_data = next();
        else if (a == "--parent") parent = next();
        else if (a == "--out") out = next();
        else if (a == "--device") device_name = next();
        else if (a == "--steps") steps = std::stoi(next());
        else if (a == "--roots-per-batch") roots_per_batch = std::stoi(next());
        else if (a == "--anchor-batch") anchor_batch = std::stoi(next());
        else if (a == "--lr") lr = std::stod(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--validation-report") validation_report = next();
        else if (a == "--save-steps") {
            save_steps.clear();
            std::istringstream input(next());
            std::string value;
            while (std::getline(input, value, ',')) {
                size_t consumed = 0;
                const int step = std::stoi(value, &consumed);
                require(step > 0 && consumed == value.size(), "invalid save step");
                save_steps.insert(step);
            }
            require(!save_steps.empty(), "empty save steps");
        }
        else throw std::runtime_error("unknown argument: " + a);
    }
    require(!branch_report.empty() && !anchor_data.empty() && !parent.empty() && !out.empty() &&
            steps > 0 && roots_per_batch > 0 && anchor_batch > 0 && std::isfinite(lr) && lr > 0,
            "invalid/missing options");
    require(!fs::exists(out), "refusing to overwrite training output directory");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    torch::manual_seed(seed);
    torch::Device device(device_name);
    require(!device.is_cuda() || torch::cuda::is_available(), "CUDA unavailable");
    auto cfg = ModelTrainer::config_from_checkpoint(parent);
    require(cfg.game_variant == kGameVariant1v1 && cfg.output_activation == "sigmoid" &&
            is_compatible_tensor_layout<Yams1v1>(cfg.tensor_version, cfg.input_size), "invalid parent model");
    cfg.learning_rate = lr;
    cfg.loss_function = "mse";
    const auto branch = read_json(branch_report);
    const auto anchor = read_json(fs::path(anchor_data)/"manifest.json");
    require(branch.at("complete") == true && branch.at("parent") == parent &&
            branch.at("afterstate_width") == cfg.input_size && branch.at("control_coefficient") == 1 &&
            branch.at("max_saved_feature_nn_error").get<double>() <= 1e-5, "invalid branch dataset");
    require(anchor.at("complete") == true && anchor.at("parent") == parent &&
            anchor.at("width") == cfg.input_size, "invalid ordinary-position dataset");
    const size_t anchor_count = anchor.at("samples").get<size_t>();
    require(anchor_count > 0 && anchor_count <= INT32_MAX, "invalid ordinary-position count");
    const size_t branch_count = branch.at("afterstate_rows").get<size_t>();
    auto branch_states = read_states(branch_report + ".afterstates.f32", branch_count*cfg.input_size);
    auto anchor_states = read_states(fs::path(anchor_data)/"states.f32", anchor_count*cfg.input_size);
    Json validation_branch;
    std::vector<float> validation_states;
    torch::Tensor validation_x;
    if (!validation_report.empty()) {
        validation_branch = read_json(validation_report);
        require(validation_branch.at("complete") == true && validation_branch.at("parent") == parent &&
                validation_branch.at("afterstate_width") == cfg.input_size &&
                validation_branch.at("control_coefficient") == 1 &&
                validation_branch.at("max_saved_feature_nn_error").get<double>() <= 1e-5,
                "invalid validation dataset");
        const size_t rows = validation_branch.at("afterstate_rows").get<size_t>();
        validation_states = read_states(validation_report + ".afterstates.f32", rows*cfg.input_size);
        validation_x = torch::from_blob(validation_states.data(),
            {static_cast<int64_t>(rows), cfg.input_size}, torch::kFloat32).to(device);
        std::set<uint64_t> train_games;
        for (const auto& r : read_json(branch.at("positions").get<std::string>()))
            train_games.insert(r.at("game_seed").get<uint64_t>());
        for (const auto& r : read_json(validation_branch.at("positions").get<std::string>()))
            require(!train_games.count(r.at("game_seed").get<uint64_t>()), "validation source game leaks into training");
    }
    std::vector<int64_t> offsets;
    std::vector<int> counts;
    std::vector<float> targets;
    int max_actions = 0, out_of_range_targets = 0;
    for (const auto& root : branch.at("results")) {
        offsets.push_back(targets.size());
        const int count = root.at("actions").size();
        require(count >= 2, "need multiple actions per root");
        counts.push_back(count);
        max_actions = std::max(max_actions, count);
        for (const auto& a : root.at("actions")) {
            const double q = a.at("adjusted_score");
            require(std::isfinite(q), "nonfinite outcome estimate");
            out_of_range_targets += q < 0 || q > 1;
            targets.push_back(q); // Deliberately NOT clipped: MSE accepts these estimates.
        }
    }
    require(targets.size() == branch_count && !counts.empty(), "branch row count mismatch");
    auto all_branch_states = torch::from_blob(branch_states.data(),
        {static_cast<int64_t>(branch_count), cfg.input_size}, torch::kFloat32).to(device);
    auto all_targets = torch::from_blob(targets.data(),
        {static_cast<int64_t>(branch_count)}, torch::kFloat32).to(device);
    ModelTrainer trainer(cfg, device);
    trainer.load_weights(parent);
    auto reference = trainer.clone_for_inference(device);
    reference->eval();
    auto& model = trainer.model_mut();
    model.train();
    torch::optim::Adam optimizer(model.parameters(), torch::optim::AdamOptions(lr));
    fs::create_directories(out);
    save_steps.insert(steps);
    save_json(fs::path(out)/"training_protocol.json", {{"parent", parent}, {"branch_report", branch_report},
        {"anchor_data", anchor_data}, {"roots", counts.size()}, {"branch_afterstates", branch_count},
        {"steps", steps}, {"roots_per_batch", roots_per_batch}, {"anchor_batch", anchor_batch},
        {"seed", seed}, {"learning_rate", lr}, {"device", device_name},
        {"root_mean_target", "frozen_parent"}, {"objective", "paired_policy_reward_with_parent_kl"},
        {"policy_temperature", .01}, {"policy_reward_weight", 1.0}, {"policy_kl_weight", .005},
        {"relative_weight", 0.0}, {"root_mean_weight", 2.5}, {"preservation_weight", 10.0},
        {"out_of_range_targets_retained", out_of_range_targets}, {"fresh_optimizer", true},
        {"save_steps", save_steps}, {"validation_report", validation_report}});
    std::vector<int64_t> indices(static_cast<size_t>(roots_per_batch)*max_actions);
    std::vector<float> masks(indices.size()), denominators(roots_per_batch);
    std::vector<float> sampled_anchor(static_cast<size_t>(anchor_batch)*cfg.input_size);
    RNG rng(seed);
    Json curve = Json::array();
    Json validation_curve = Json::array();
    if (validation_x.defined()) {
        validation_curve.push_back(evaluate_branch_fit(model, validation_x, validation_branch, 0));
        save_json(fs::path(out)/"validation_curve.json", validation_curve);
    }
    for (int step = 1; step <= steps; ++step) {
        for (int b = 0; b < roots_per_batch; ++b) {
            const int root = rng.uniform_int(0, static_cast<int>(counts.size())-1);
            denominators[b] = counts[root];
            for (int a = 0; a < max_actions; ++a) {
                const size_t slot = static_cast<size_t>(b)*max_actions+a;
                indices[slot] = offsets[root] + std::min(a, counts[root]-1);
                masks[slot] = a < counts[root] ? 1 : 0;
            }
        }
        for (int i = 0; i < anchor_batch; ++i) {
            const int row = rng.uniform_int(0, static_cast<int>(anchor_count)-1);
            std::memcpy(sampled_anchor.data()+static_cast<size_t>(i)*cfg.input_size,
                        anchor_states.data()+static_cast<size_t>(row)*cfg.input_size,
                        cfg.input_size*sizeof(float));
        }
        auto ids = torch::from_blob(indices.data(), {static_cast<int64_t>(indices.size())}, torch::kInt64).to(device);
        auto mask = torch::from_blob(masks.data(), {roots_per_batch, max_actions}, torch::kFloat32).to(device);
        auto denominator = torch::from_blob(denominators.data(), {roots_per_batch}, torch::kFloat32).to(device);
        auto x = all_branch_states.index_select(0, ids);
        auto y = all_targets.index_select(0, ids).view({roots_per_batch, max_actions});
        auto ordinary = torch::from_blob(sampled_anchor.data(),
            {anchor_batch, cfg.input_size}, torch::kFloat32).to(device);
        torch::Tensor old,old_roots;
        { torch::NoGradGuard ng; old = reference->forward(ordinary); old_roots=reference->forward(x).view({roots_per_batch,max_actions}); }
        optimizer.zero_grad();
        auto p = model.forward(x).view({roots_per_batch, max_actions});
        auto mean_p = (p*mask).sum(1)/denominator;
        auto mean_y = (y*mask).sum(1)/denominator;
        auto centered_error = (p-mean_p.unsqueeze(1)) - (y-mean_y.unsqueeze(1));
        auto relative_loss = ((centered_error.square()*mask).sum(1)/denominator).mean();
        auto reference_mean=(old_roots*mask).sum(1)/denominator;
        auto root_mean_loss = (mean_p-reference_mean).square().mean();
        auto preservation_loss = (model.forward(ordinary)-old).square().mean();
        // Optimize expected paired outcome rather than fitting its cardinal value.
        // Common per-root outcome shifts cancel exactly from the reward term.
        auto invalid = mask == 0;
        auto log_pi = torch::log_softmax((p/.01).masked_fill(invalid,-1e9),1);
        auto log_prior = torch::log_softmax((old_roots/.01).masked_fill(invalid,-1e9),1);
        auto pi = log_pi.exp();
        auto policy_reward_loss = -(pi*(y-mean_y.unsqueeze(1))*mask).sum(1).mean();
        auto policy_kl_loss = (pi*(log_pi-log_prior)*mask).sum(1).mean();
        auto loss = policy_reward_loss + .005*policy_kl_loss + 2.5*root_mean_loss + 10.*preservation_loss;
        loss.backward();
        optimizer.step();
        if (step % 250 == 0 || step == steps) {
            const double value = loss.item<double>();
            require(std::isfinite(value), "nonfinite training loss");
            Json row = {{"step", step}, {"loss", value}, {"relative_mse", relative_loss.item<double>()},
                {"root_mean_mse", root_mean_loss.item<double>()}, {"preservation_mse", preservation_loss.item<double>()},
                {"policy_reward_loss", policy_reward_loss.item<double>()}, {"policy_kl", policy_kl_loss.item<double>()}};
            curve.push_back(row);
            std::cout << row.dump() << std::endl;
        }
        if (save_steps.count(step)) {
            // Synchronize after the external optimizer update before serializing.
            require(std::isfinite(model.parameters()[0].sum().item<double>()), "nonfinite weights");
            const auto stem = (fs::path(out)/("checkpoint_step_"+std::to_string(step))).string();
            trainer.save_checkpoint(stem, step, 0, 0);
            // save_checkpoint owns a different unused optimizer in this custom
            // loss tool; replace that newly-created file with the ACTUAL state.
            torch::save(optimizer, stem + ".optimizer");
            if (validation_x.defined()) {
                auto row = evaluate_branch_fit(model, validation_x, validation_branch, step);
                validation_curve.push_back(row);
                save_json(fs::path(out)/"validation_curve.json", validation_curve);
                std::cout << "validation " << row.dump() << std::endl;
            }
        }
    }
    save_json(fs::path(out)/"training_curve.json", curve);
    save_json(fs::path(out)/"complete.json", {{"complete", true}, {"steps", steps},
        {"out_of_range_targets_retained", out_of_range_targets}});
    return 0;
} catch (const std::exception& e) {
    std::cerr << "train_midgame_branches_1v1: " << e.what() << '\n';
    return 1;
}
