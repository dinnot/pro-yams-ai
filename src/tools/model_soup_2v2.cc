// ---------------------------------------------------------------------------
// Average the WEIGHTS of several checkpoints into one ("model soup").
//
// Why this is worth a shot after everything else tonight failed: doc 25 measured
// that within a decision the network's error splits roughly evenly into a common
// part and a DIFFERENTIAL part (~0.045 RMS), and only the differential can change
// which move is chosen. Averaging reduces variance in that term.
//
// Output averaging would need a new participant type in the player. WEIGHT
// averaging produces an ordinary single checkpoint, so it drops straight into
// the existing tournament with no code change -- and a tournament measures the
// whole game, including the midgame where stakes are 0.10-0.18 per decision and
// where no offline measurement can reach.
//
// This is only sane because the inputs share a loss basin: every v4_* model is
// fine-tuned FROM checkpoint_step_450000, so their weights are near each other
// and linear interpolation between them stays in the same region. Averaging
// independently-initialised networks would produce garbage, since permuting
// hidden units gives functionally identical nets with wildly different weights.
// Do NOT point this at unrelated runs.
//
// Sanity is not assumed: the tool reports the mean L2 distance from the first
// checkpoint to each other one. If those distances are large relative to the
// weight norms, the basin assumption is wrong and the soup should be discarded
// rather than trusted.
// ---------------------------------------------------------------------------
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "engine/game_traits.h"
#include "model/trainer.h"
#include "tools/endgame_baseline_contract.h"

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    std::vector<std::string> ckpts;
    std::string baseline_config, out;
    // Optional resume metadata, so the soup can seed a --resume directory.
    int out_step = 0;
    double out_temperature = 0.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--checkpoint") ckpts.push_back(nxt());
        else if (a == "--baseline-config") baseline_config = nxt();
        else if (a == "--out") out = nxt();
        else if (a == "--step") out_step = std::stoi(nxt());
        else if (a == "--temperature") out_temperature = std::stod(nxt());
    }
    if (ckpts.size() < 2 || out.empty() || baseline_config.empty()) {
        std::fprintf(stderr,
                     "usage: --checkpoint A --checkpoint B [...] "
                     "--baseline-config F --out STEM\n");
        return 2;
    }

    const torch::Device device(torch::kCPU);

    ModelConfig cfg = ModelTrainer::config_from_checkpoint(ckpts[0]);
    if (!ModelTrainer::checkpoint_has_output_activation(ckpts[0])) {
        cfg.output_activation =
            endgame_tool::load_baseline_contract(baseline_config).output_activation;
    }
#ifdef MODEL_SOUP_1V1
    using Traits = Yams1v1;
#else
    using Traits = Yams2v2;
#endif
    endgame_tool::validate_baseline_contract<Traits>(baseline_config, cfg);
    if (std::filesystem::exists(out + ".model")) {
        std::fprintf(stderr, "refusing to overwrite %s.model\n", out.c_str());
        return 2;
    }

    ModelTrainer acc(cfg, device);
    acc.load_weights(ckpts[0]);

    // Snapshot the reference weights so distances are measured against the
    // original first model, not against the running average.
    std::vector<torch::Tensor> reference;
    {
        torch::NoGradGuard ng;
        for (const auto& p : acc.model_mut().parameters()) reference.push_back(p.clone());
    }

    std::vector<torch::Tensor> sum;
    {
        torch::NoGradGuard ng;
        for (const auto& p : acc.model_mut().parameters()) sum.push_back(p.clone());
    }

    for (size_t m = 1; m < ckpts.size(); ++m) {
        ModelConfig c2 = ModelTrainer::config_from_checkpoint(ckpts[m]);
        if (!ModelTrainer::checkpoint_has_output_activation(ckpts[m])) {
            c2.output_activation =
                endgame_tool::load_baseline_contract(baseline_config).output_activation;
        }
        if (c2.input_size != cfg.input_size || c2.hidden_width != cfg.hidden_width ||
            c2.hidden_layers != cfg.hidden_layers || c2.architecture != cfg.architecture ||
            c2.game_variant != cfg.game_variant || c2.tensor_version != cfg.tensor_version ||
            c2.output_activation != cfg.output_activation) {
            std::fprintf(stderr, "architecture mismatch at %s -- cannot soup\n",
                         ckpts[m].c_str());
            return 2;
        }
        ModelTrainer other(c2, device);
        other.load_weights(ckpts[m]);

        torch::NoGradGuard ng;
        const auto& op = other.model_mut().parameters();
        double dist_sq = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < sum.size(); ++i) {
            sum[i] += op[i];
            const auto d = (op[i] - reference[i]).pow(2).sum().item<double>();
            dist_sq += d;
            ref_sq += reference[i].pow(2).sum().item<double>();
        }
        std::printf("  %s: L2 distance from reference %.4f (reference norm %.4f, %.2f%%)\n",
                    ckpts[m].c_str(), std::sqrt(dist_sq), std::sqrt(ref_sq),
                    ref_sq > 0 ? 100.0 * std::sqrt(dist_sq / ref_sq) : 0.0);
    }

    {
        torch::NoGradGuard ng;
        auto params = acc.model_mut().parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            params[i].copy_(sum[i] / static_cast<double>(ckpts.size()));
        }
    }

    acc.save_checkpoint(out, out_step, out_temperature, 0.0);
    std::printf("\nsouped %zu checkpoints -> %s\n", ckpts.size(), out.c_str());
    std::printf("If the distances above are a large fraction of the weight norm, the\n"
                "models are NOT in one basin and this soup is meaningless.\n");
    return 0;
}
