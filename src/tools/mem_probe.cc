// mem_probe — resident memory after each startup stage of a distilled-mode
// server process (tables, distilled backend, model, first decision).
// Usage: mem_probe --variant 1v1|2v2 --ckpt STEM [--artifacts DIR]
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include <torch/torch.h>

#include "engine/game_flow.h"
#include "engine/scoring.h"
#include "model/trainer.h"
#include "solver/dp_tables_distilled.h"
#include "solver/precomputed_tables.h"
#include "tools/versioned_nn_play_turn.h"

namespace {
long rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string key;
    long kb = 0;
    while (f >> key) {
        if (key == "VmRSS:") { f >> kb; break; }
        std::getline(f, key);
    }
    return kb / 1024;
}
void mark(const char* stage) { std::cout << "  " << rss_mb() << " MB  after " << stage << "\n" << std::flush; }

template <typename Traits>
void probe(const std::string& ckpt, const std::string& artifacts) {
    torch::Device cpu(torch::kCPU);
    mark("process start");
    torch::set_num_threads(1);
    auto warm = torch::zeros({1});
    mark("libtorch init");
    ::setenv("PRO_YAMS_NO_DP", "1", 1);
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    mark("init_precomputed_tables (no dense DP)");
    auto backend = std::make_unique<DistilledDpBackend>(artifacts, cpu);
    backend->set_curve_cache_capacity(4096);
    std::cout << "  (distilled resident_bytes " << backend->resident_bytes() / (1 << 20) << " MB)\n";
    tables->dp_tables.distilled = std::move(backend);
    mark("distilled backend");
    auto cfg = ModelTrainer::config_from_checkpoint(ckpt);
    ModelTrainer trainer(cfg, cpu);
    trainer.load_weights(ckpt);
    auto model = trainer.clone_for_inference(cpu);
    model->eval();
    mark("model load (trainer + inference clone)");
    torch::NoGradGuard ng;
    RNG rng(1);
    GameStateT<Traits> state;
    GameContextT<Traits> ctx;
    SolverBuffers buffers{};
    SolverConfig greedy;
    std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
    init_game<Traits>(state, ctx, rng);
    for (int i = 0; i < 8 && !is_terminal<Traits>(state.board); ++i)
        versioned_nn_play_turn<Traits>(*model, cpu, state, ctx, *tables, buffers, rows, greedy, rng);
    mark("8 decisions");
}
}  // namespace

int main(int argc, char** argv) {
    std::string variant = "1v1", ckpt, artifacts = "/home/sorin/pro-yams/models/dp-features";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--variant") variant = next();
        else if (a == "--ckpt") ckpt = next();
        else if (a == "--artifacts") artifacts = next();
    }
    if (variant == "2v2") probe<Yams2v2>(ckpt, artifacts); else probe<Yams1v1>(ckpt, artifacts);
}
