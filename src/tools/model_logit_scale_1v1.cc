// Scale only the final affine layer: p -> sigmoid(scale * logit(p)).
// Positive scales preserve individual afterstate rankings mathematically, but
// can change within-turn expectimax decisions. No extra inference is needed.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <torch/torch.h>
#include "engine/game_traits.h"
#include "model/trainer.h"

int main(int argc, char** argv) try {
    std::string parent, out, states;
    double scale = 1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + a);
            return argv[i];
        };
        if (a == "--parent") parent = next();
        else if (a == "--out") out = next();
        else if (a == "--scale") scale = std::stod(next());
        else if (a == "--states") states = next();
        else throw std::runtime_error("unknown argument: " + a);
    }
    if (parent.empty() || out.empty() || states.empty() || !std::isfinite(scale) || scale <= 0)
        throw std::runtime_error("need --parent STEM --out STEM --scale POSITIVE --states PACKED_F32");
    if (std::filesystem::exists(out + ".model") || std::filesystem::exists(out + ".optimizer"))
        throw std::runtime_error("refusing to overwrite output");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    auto cfg = ModelTrainer::config_from_checkpoint(parent);
    if (cfg.game_variant != kGameVariant1v1 || cfg.output_activation != "sigmoid" ||
        !is_compatible_tensor_layout<Yams1v1>(cfg.tensor_version, cfg.input_size))
        throw std::runtime_error("need a compatible versioned 1v1 probability model");
    ModelTrainer trainer(cfg, torch::kCPU);
    trainer.load_weights(parent);
    auto& model = trainer.model_mut();
    model.eval();
    torch::NoGradGuard ng;
    auto x = torch::empty({128, cfg.input_size});
    std::ifstream input(states, std::ios::binary);
    input.read(reinterpret_cast<char*>(x.data_ptr<float>()), x.numel() * sizeof(float));
    if (!input || !torch::isfinite(x).all().item<bool>())
        throw std::runtime_error("need at least 128 finite, packed afterstate rows at parent width");
    auto before = model.forward_logits(x).clone();
    auto params = model.named_parameters();
    auto* weight = params.find("output.weight");
    auto* bias = params.find("output.bias");
    if (!weight || !bias || weight->size(0) != 1 || bias->numel() != 1)
        throw std::runtime_error("unexpected output layer");
    weight->mul_(scale);
    bias->mul_(scale);
    auto actual = model.forward_logits(x);
    auto expected = before * scale;
    std::cout << "max_logit_error " << (actual - expected).abs().max().item<double>()
              << " max_expected_logit " << expected.abs().max().item<double>() << std::endl;
    if (!torch::allclose(actual, expected, 1e-5, 1e-5))
        throw std::runtime_error("scaled-logit identity failed");
    trainer.save_checkpoint(out, 0, 0, 0);
    std::cout << "parent " << parent << " scale " << scale << " output " << out
              << " max_logit_error " << (actual - expected).abs().max().item<double>() << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "model_logit_scale_1v1: " << e.what() << '\n';
    return 1;
}
