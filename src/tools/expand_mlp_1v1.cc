// Offline checkpoint migration only. Training remains the standard trainer.
// Preserve the old MLP as a leading block and append a fresh parallel branch.
// All paths from new units into old units/output start at zero, so the initial
// mathematical function is unchanged for every finite input.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <torch/torch.h>
#include <nlohmann/json.hpp>
#include "engine/game_traits.h"
#include "model/trainer.h"

using nlohmann::json;

static torch::Tensor read_rows(const std::string& path, int width) {
    const auto bytes = std::filesystem::file_size(path);
    if (bytes == 0 || bytes % (sizeof(float) * width) != 0)
        throw std::runtime_error("invalid packed float rows: " + path);
    auto x = torch::empty({static_cast<int64_t>(bytes / (sizeof(float) * width)), width});
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(x.data_ptr<float>()), bytes);
    if (!f || !torch::isfinite(x).all().item<bool>())
        throw std::runtime_error("unreadable/nonfinite rows: " + path);
    return x;
}

int main(int argc, char** argv) try {
    std::string parent, out, calibration, verification;
    int width = 384;
    uint64_t seed = 2830000000ULL;
    bool active = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() {
            if (++i >= argc) throw std::runtime_error("missing value: " + a);
            return std::string(argv[i]);
        };
        if (a == "--parent") parent = next();
        else if (a == "--out") out = next();
        else if (a == "--calibration") calibration = next();
        else if (a == "--verification") verification = next();
        else if (a == "--width") width = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--zero-branch") active = false;
        else throw std::runtime_error("unknown argument: " + a);
    }
    if (parent.empty() || out.empty() || calibration.empty() || verification.empty())
        throw std::runtime_error("need --parent STEM --out STEM --calibration F32 --verification F32");
    for (const auto& suffix : {".model", ".optimizer", ".migration.json"})
        if (std::filesystem::exists(out + suffix))
            throw std::runtime_error("refusing to overwrite " + out + suffix);
    torch::set_num_threads(2);
    torch::set_num_interop_threads(1);
    torch::manual_seed(seed);
    auto src_cfg = ModelTrainer::config_from_checkpoint(parent);
    if ((src_cfg.game_variant != kGameVariant1v1 && src_cfg.game_variant != kGameVariant2v2) || src_cfg.architecture != "mlp" ||
        src_cfg.output_activation != "sigmoid" || src_cfg.hidden_layers != 3 ||
        !(src_cfg.game_variant == kGameVariant2v2
              ? is_compatible_tensor_layout<Yams2v2>(src_cfg.tensor_version, src_cfg.input_size)
              : is_compatible_tensor_layout<Yams1v1>(src_cfg.tensor_version, src_cfg.input_size)) ||
        (width < src_cfg.hidden_width || (active && width == src_cfg.hidden_width)))
        throw std::runtime_error("need a compatible three-layer sigmoid MLP; equal width requires --zero-branch");
    auto cfg = src_cfg;
    cfg.hidden_width = width;
    cfg.input_size = src_cfg.game_variant == kGameVariant2v2 ? Yams2v2::kTensorSize : Yams1v1::kTensorSize;
    cfg.tensor_version = latest_tensor_version_for_game(src_cfg.game_variant);
    if (cfg.input_size < src_cfg.input_size)
        throw std::runtime_error("input narrowing is unsupported");
    auto x = read_rows(calibration, cfg.input_size);
    auto held = read_rows(verification, cfg.input_size);
    ModelTrainer source(src_cfg, torch::kCPU), expanded(cfg, torch::kCPU);
    source.load_weights(parent);
    source.model_mut().eval();
    expanded.model_mut().eval();
    const int old = src_cfg.hidden_width, added = width - old;
    json report = {{"parent", parent}, {"out", out}, {"seed", seed},
                   {"old_width", old}, {"new_width", width},
                   {"input_size", cfg.input_size}, {"tensor_version", cfg.tensor_version},
                   {"active_branch", active}, {"calibration_rows", x.size(0)},
                   {"verification_rows", held.size(0)}};
    {
        torch::NoGradGuard guard;
        auto s = source.model_mut().named_parameters();
        auto d = expanded.model_mut().named_parameters();
        for (auto& item : d) item.value().zero_();
        auto new_activations = x;
        for (int layer = 0; layer < cfg.hidden_layers; ++layer) {
            const auto name = "hidden_blocks." + std::to_string(layer * 2);
            auto w = d[name + ".weight"], b = d[name + ".bias"];
            const int old_inputs = layer == 0 ? src_cfg.input_size : old;
            w.narrow(0, 0, old).narrow(1, 0, old_inputs).copy_(s[name + ".weight"]);
            b.narrow(0, 0, old).copy_(s[name + ".bias"]);
            if (active) {
                const int inputs = layer == 0 ? cfg.input_size : added;
                auto nw = torch::randn({added, inputs}) / std::sqrt(static_cast<double>(inputs));
                auto nb = torch::zeros({added});
                if (layer == 0) {
                    // Encode feature centering/scaling in the initial affine
                    // weights, with a floor for rare/constant features.
                    auto mean = x.mean(0);
                    auto std = (x - mean).square().mean(0).sqrt().clamp_min(0.05);
                    nw.div_(std.unsqueeze(0));
                    nb.copy_(-torch::matmul(nw, mean));
                }
                auto pre = torch::linear(new_activations, nw, nb);
                auto mean = pre.mean(0);
                auto std = (pre - mean).square().mean(0).sqrt().clamp_min(0.05);
                nw.div_(std.unsqueeze(1));
                nb.sub_(mean).div_(std);
                const int offset = layer == 0 ? 0 : old;
                w.narrow(0, old, added).narrow(1, offset, inputs).copy_(nw);
                b.narrow(0, old, added).copy_(nb);
                new_activations = torch::relu(torch::linear(new_activations, nw, nb));
                auto freq = new_activations.gt(0).to(torch::kFloat32).mean(0);
                report["new_branch_activity"].push_back({{"layer", layer},
                    {"min_fraction", freq.min().item<double>()},
                    {"max_fraction", freq.max().item<double>()},
                    {"inactive_units", freq.eq(0).sum().item<int64_t>()}});
                if (freq.eq(0).any().item<bool>())
                    throw std::runtime_error("new branch contains inactive calibration units");
            }
        }
        d["output.weight"].narrow(1, 0, old).copy_(s["output.weight"]);
        d["output.bias"].copy_(s["output.bias"]);
        // Check the structural invariants, independent of sampled predictions.
        for (int layer = 0; layer < cfg.hidden_layers; ++layer) {
            const auto name = "hidden_blocks." + std::to_string(layer * 2);
            const int inputs = layer == 0 ? src_cfg.input_size : old;
            auto w = d[name + ".weight"];
            if (!torch::equal(w.narrow(0, 0, old).narrow(1, 0, inputs), s[name + ".weight"]) ||
                !torch::equal(d[name + ".bias"].narrow(0, 0, old), s[name + ".bias"]) ||
                w.narrow(0, 0, old).narrow(1, inputs, w.size(1) - inputs).count_nonzero().item<int64_t>())
                throw std::runtime_error("old block or zero cross-connection invariant failed");
        }
        if (!torch::equal(d["output.weight"].narrow(1, 0, old), s["output.weight"]) ||
            !torch::equal(d["output.bias"], s["output.bias"]) ||
            d["output.weight"].narrow(1, old, added).count_nonzero().item<int64_t>())
            throw std::runtime_error("output preservation invariant failed");
        for (const auto& item : d)
            if (!torch::isfinite(item.value()).all().item<bool>())
                throw std::runtime_error("nonfinite migrated parameter");
        auto before = source.model_mut().forward(held.narrow(1, 0, src_cfg.input_size));
        auto after = expanded.model_mut().forward(held);
        auto err = (before - after).abs().max().item<double>();
        report["max_cpu_fp32_probability_difference"] = err;
        if (err > 1e-4) throw std::runtime_error("FP32 migration discrepancy exceeds 1e-4");
        source.model_mut().to(torch::kFloat64);
        expanded.model_mut().to(torch::kFloat64);
        before = source.model_mut().forward(held.narrow(1, 0, src_cfg.input_size).to(torch::kFloat64));
        after = expanded.model_mut().forward(held.to(torch::kFloat64));
        err = (before - after).abs().max().item<double>();
        report["max_cpu_fp64_probability_difference"] = err;
        if (err > 1e-10) throw std::runtime_error("FP64 migration identity failed");
        expanded.model_mut().to(torch::kFloat32);
        std::filesystem::create_directories(std::filesystem::path(out).parent_path());
        expanded.save_checkpoint(out, 0, 0, 0);
        ModelTrainer reloaded(cfg, torch::kCPU);
        reloaded.load_weights(out);
        auto reload_error = (expanded.model_mut().forward(held) - reloaded.model_mut().forward(held))
                            .abs().max().item<double>();
        report["reload_max_difference"] = reload_error;
        if (reload_error != 0) throw std::runtime_error("checkpoint round trip changed predictions");
    }
    std::ofstream f(out + ".migration.json");
    f << report.dump(2) << '\n';
    if (!f) throw std::runtime_error("could not save migration report");
    std::cout << report.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "expand_mlp_1v1: " << e.what() << '\n';
    return 1;
}
