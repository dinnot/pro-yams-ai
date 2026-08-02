// ===========================================================================
// feature_ablation — is the network actually USING a tensor feature group?
//
// A checkpoint warm-started across an append-only widening starts with the
// appended input columns weighted exactly zero (see ModelTrainer::load_weights),
// so the network provably ignores them at step 0. That makes "are the new
// features being used" a measurable question rather than a hopeful one, and
// this answers it two ways:
//
//   1. WEIGHTS — magnitude of the appended columns of hidden_blocks.0.weight
//      against the pre-existing columns. Non-zero proves the optimizer moved
//      them; the ratio says whether they are treated as comparably important
//      per-column or as an afterthought.
//
//   2. BEHAVIOUR — the decisive one. Re-run the model over real afterstate
//      tensors with the group zeroed and measure how far the predictions move.
//      Weights can drift without mattering; a prediction that shifts is the
//      feature doing work. Reported as win-probability deltas, so the numbers
//      are directly interpretable against the value head's own scale.
//
// Runs on CPU by default so it does not contend with a training run for the
// GPU.
//
// Usage:
//   feature_ablation --checkpoint checkpoints/.../checkpoint_step_50000 \
//                    --buffer /tmp/v2.buffer --range 986:1010
// ===========================================================================

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "engine/game_traits.h"
#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"

namespace {

constexpr int64_t  kHeaderBytes = 24;
constexpr uint32_t kMagic       = 0x52504C42u;

int64_t align_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }
int64_t record_stride(int64_t width) {
    return align_up(align_up(width * 4, 8) + 8, 8);
}

struct Data {
    int width = 0;
    int64_t n = 0;
    std::vector<float> states;
    std::vector<double> targets;
};

// Same stride-derived width recovery as capacity_probe: a .buffer's record
// layout comes from whatever kTensorSize was when it was written, which need
// not match this build.
Data load_states(const std::string& path, int64_t max_samples) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.seekg(0, std::ios::end);
    const int64_t bytes = static_cast<int64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    uint32_t magic = 0, version = 0;
    int32_t capacity = 0, stored = 0, wp = 0, pad = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&version), 4);
    f.read(reinterpret_cast<char*>(&capacity), 4);
    f.read(reinterpret_cast<char*>(&stored), 4);
    f.read(reinterpret_cast<char*>(&wp), 4);
    f.read(reinterpret_cast<char*>(&pad), 4);
    if (magic != kMagic || stored <= 0) throw std::runtime_error("not a .buffer: " + path);

    const int64_t stride = (bytes - kHeaderBytes) / stored;
    int width = -1;
    for (int w : {Yams1v1::kTensorSizeV1, Yams1v1::kTensorSizeV2, Yams1v1::kTensorSize,
                  Yams2v2::kTensorSizeV1, Yams2v2::kTensorSizeV2, Yams2v2::kTensorSize}) {
        if (record_stride(w) == stride) { width = w; break; }
    }
    if (width < 0) throw std::runtime_error("cannot infer tensor width from stride");

    int64_t n = stored;
    if (max_samples > 0 && max_samples < n) n = max_samples;

    Data d;
    d.width = width;
    d.n = n;
    d.states.resize(static_cast<size_t>(n) * static_cast<size_t>(width));
    d.targets.resize(static_cast<size_t>(n));
    const int64_t toff = align_up(static_cast<int64_t>(width) * 4, 8);
    std::vector<char> buf(static_cast<size_t>(stride));
    for (int64_t i = 0; i < n; ++i) {
        f.read(buf.data(), stride);
        if (!f) throw std::runtime_error("truncated buffer");
        std::memcpy(d.states.data() + i * width, buf.data(),
                    static_cast<size_t>(width) * sizeof(float));
        double t = 0.0; std::memcpy(&t, buf.data() + toff, sizeof(double));
        d.targets[static_cast<size_t>(i)] = t;
    }
    return d;
}

double pct(double a, double b) { return b != 0.0 ? 100.0 * a / b : 0.0; }

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt, buffer;
    int lo = -1, hi = -1;
    int64_t samples = 200000;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--checkpoint" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--buffer" && i + 1 < argc) buffer = argv[++i];
        else if (a == "--samples" && i + 1 < argc) samples = std::stoll(argv[++i]);
        else if (a == "--range" && i + 1 < argc) {
            const std::string v = argv[++i];
            const size_t c = v.find(':');
            if (c == std::string::npos) { std::cerr << "--range wants LO:HI\n"; return 2; }
            lo = std::stoi(v.substr(0, c));
            hi = std::stoi(v.substr(c + 1));
        } else {
            std::cerr << "usage: feature_ablation --checkpoint STEM --buffer PATH "
                         "[--range LO:HI] [--samples N]\n";
            return 2;
        }
    }
    if (ckpt.empty() || buffer.empty()) {
        std::cerr << "--checkpoint and --buffer are required\n";
        return 2;
    }

    const torch::Device cpu(torch::kCPU);
    ModelConfig cfg = ModelTrainer::config_from_checkpoint(ckpt);
    ModelTrainer trainer(cfg, cpu);
    trainer.load_weights(ckpt);
    ProYamsNet& model = trainer.model_mut();
    model.eval();

    if (lo < 0) { lo = Yams1v1::kTensorSizeV1; hi = Yams1v1::kTensorSize; }
    if (lo >= hi || hi > cfg.input_size) {
        std::cerr << "range " << lo << ":" << hi << " invalid for input_size "
                  << cfg.input_size << "\n";
        return 1;
    }

    std::cout << "checkpoint " << ckpt << "\n"
              << "  input_size " << cfg.input_size << "  hidden "
              << cfg.hidden_layers << "x" << cfg.hidden_width << "\n"
              << "  ablating columns [" << lo << "," << hi << ")\n\n";

    // ---- 1. weight magnitudes -------------------------------------------
    {
        torch::NoGradGuard g;
        auto params = model.named_parameters();
        torch::Tensor* w = params.find("hidden_blocks.0.weight");
        if (w == nullptr) { std::cerr << "no projection weight found\n"; return 1; }
        auto absw = w->abs();
        const double mean_all = absw.narrow(1, 0, lo).mean().item<double>();
        const double mean_new = absw.narrow(1, lo, hi - lo).mean().item<double>();
        const double max_new  = absw.narrow(1, lo, hi - lo).max().item<double>();
        std::cout << "weights (hidden_blocks.0.weight, mean |w| per column)\n"
                  << "  pre-existing cols [0," << lo << "): " << std::scientific
                  << std::setprecision(4) << mean_all << "\n"
                  << "  appended cols [" << lo << "," << hi << "): " << mean_new
                  << "   max " << max_new << "\n"
                  << "  ratio appended/pre-existing: " << std::fixed
                  << std::setprecision(3) << (mean_all > 0 ? mean_new / mean_all : 0.0)
                  << "\n";
        if (mean_new == 0.0) {
            std::cout << "  -> STILL EXACTLY ZERO: the group is not being trained.\n";
        }
        std::cout << "\n";
    }

    // ---- 2. behavioural ablation ----------------------------------------
    Data d = load_states(buffer, samples);
    if (d.width != cfg.input_size) {
        std::cerr << "buffer width " << d.width << " != model input_size "
                  << cfg.input_size << "\n";
        return 1;
    }
    std::cout << "ablation over " << d.n << " real afterstates from " << buffer << "\n";

    // Bayes-floor check: for a CALIBRATED predictor, BCE == E[H(p_hat)]. If the
    // measured BCE sits at E[H(p_hat)], the net is already at the best loss
    // achievable *given its features*, and extra capacity cannot lower it --
    // only a better representation can. A BCE materially above E[H(p_hat)]
    // means residual model error remains, i.e. headroom.
    double sum_bce = 0.0, sum_Hp = 0.0; int64_t nrows = 0;

    std::vector<double> deltas;
    deltas.reserve(static_cast<size_t>(d.n));
    const int64_t chunk = 8192;
    torch::NoGradGuard g;
    for (int64_t base = 0; base < d.n; base += chunk) {
        const int64_t m = std::min(chunk, d.n - base);
        auto x = torch::from_blob(d.states.data() + base * d.width,
                                  {m, d.width}, torch::kFloat32).clone();
        auto full = model.forward(x);
        auto x0 = x.clone();
        x0.narrow(1, lo, hi - lo).zero_();
        auto ablated = model.forward(x0);
        {
            auto p = full.reshape({m}).clamp(1e-6, 1.0 - 1e-6);
            auto y = torch::from_blob(d.targets.data() + base, {m}, torch::kFloat64)
                         .to(torch::kFloat32);
            sum_bce += (-(y * p.log() + (1 - y) * (1 - p).log())).sum().item<double>();
            sum_Hp  += (-(p * p.log() + (1 - p) * (1 - p).log())).sum().item<double>();
            nrows += m;
        }
        auto diff = (full - ablated).abs().reshape({m});
        for (int64_t i = 0; i < m; ++i) deltas.push_back(diff[i].item<double>());
    }

    std::cout << std::fixed << std::setprecision(5)
              << "  measured BCE          " << (sum_bce / nrows) << "\n"
              << "  E[H(p_hat)] (floor)   " << (sum_Hp / nrows) << "\n"
              << "  headroom (BCE-floor)  " << ((sum_bce - sum_Hp) / nrows) << "\n\n";

    std::sort(deltas.begin(), deltas.end());
    auto q = [&](double p) { return deltas[static_cast<size_t>(p * (deltas.size() - 1))]; };
    double sum = 0.0;
    for (double v : deltas) sum += v;
    const double mean = sum / static_cast<double>(deltas.size());
    int64_t over_01 = 0, over_05 = 0;
    for (double v : deltas) { if (v > 0.01) ++over_01; if (v > 0.05) ++over_05; }

    std::cout << std::fixed << std::setprecision(5)
              << "  |delta win-prob| when the group is zeroed:\n"
              << "    mean   " << mean << "\n"
              << "    median " << q(0.50) << "\n"
              << "    p90    " << q(0.90) << "\n"
              << "    p99    " << q(0.99) << "\n"
              << "    max    " << deltas.back() << "\n"
              << std::setprecision(2)
              << "    share of positions moved >0.01: " << pct(static_cast<double>(over_01),
                                                               static_cast<double>(deltas.size())) << "%\n"
              << "    share of positions moved >0.05: " << pct(static_cast<double>(over_05),
                                                               static_cast<double>(deltas.size())) << "%\n";
    return 0;
}
