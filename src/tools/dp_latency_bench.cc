// ===========================================================================
// dp_latency_bench — how long does a turn take with the real (dense,
// O(1)-lookup) DP tables vs. pro-yams's distilled on-device DP artifacts
// evaluated live (MLP forward pass + quantized lookup per query, no
// caching)?
//
// dp_distill_duel (this directory) already showed the distilled tables cost
// no measurable *game strength*. This tool answers the follow-up: what does
// swapping to them cost in *decision latency*, and does putting the small
// distilled MLPs on GPU help or hurt (kernel-launch overhead per tiny query
// vs. the O(1) real-table read)?
//
// Same NN checkpoint self-plays full games under each of four configs:
//   real-CPU        real dense dp_v1.bin,        NN inference on CPU
//   real-GPU        real dense dp_v1.bin,        NN inference on GPU
//   distilled-CPU   DistilledDpBackend on CPU,    NN inference on CPU
//   distilled-GPU   DistilledDpBackend on CUDA,   NN inference on GPU
// ("real" DP lookups are O(1) memory reads either way -- device only
// changes where the placement-value NN forward pass runs; "distilled" DP
// lookups run their MLP forward pass on the same device as the NN, matching
// how a real deployment would pick one device for everything.)
//
// One nn_play_turn-equivalent call already *is* one full player turn in
// this codebase (it internally loops over all rerolls before returning), so
// timing each versioned_nn_play_turn call directly answers "how long does a
// turn take" -- see versioned_nn_play_turn.h and eval/evaluator.cc's
// nn_play_turn, which this mirrors.
//
// Single-threaded per config: this is a latency measurement, not a
// throughput one, so we don't want concurrent CUDA-stream contention
// blurring per-call cost.
// ===========================================================================

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "solver/dp_tables_distilled.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

struct LatencyStats {
    std::vector<double> samples_us;  // one entry per turn

    void add(double us) { samples_us.push_back(us); }

    double mean() const {
        if (samples_us.empty()) return 0.0;
        return std::accumulate(samples_us.begin(), samples_us.end(), 0.0) / samples_us.size();
    }
    double percentile(double p) const {
        if (samples_us.empty()) return 0.0;
        std::vector<double> s = samples_us;
        std::sort(s.begin(), s.end());
        size_t idx = std::min(s.size() - 1, static_cast<size_t>(p * s.size()));
        return s[idx];
    }
    double max() const {
        if (samples_us.empty()) return 0.0;
        return *std::max_element(samples_us.begin(), samples_us.end());
    }
};

long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            long kb = 0;
            iss >> kb;
            return kb;
        }
    }
    return -1;
}

template <typename Traits>
LatencyStats bench_config(const std::string& label, ProYamsNet& model, torch::Device device,
                          const PrecomputedTables& tables,
                          int num_games, uint64_t seed) {
    model.eval();
    LatencyStats stats;
    stats.samples_us.reserve(static_cast<size_t>(num_games) * 26);

    auto wall0 = std::chrono::steady_clock::now();
    for (int i = 0; i < num_games; ++i) {
        RNG rng(seed + static_cast<uint64_t>(i));
        GameStateT<Traits>   state;
        GameContextT<Traits> ctx;
        SolverBuffers buffers{};
        SolverConfig  greedy_cfg;
        std::vector<float> tensor_buffer(
            static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);

        init_game<Traits>(state, ctx, rng);

        while (!is_terminal<Traits>(state.board)) {
            auto t0 = std::chrono::steady_clock::now();
            versioned_nn_play_turn<Traits>(model, device, state, ctx, tables,
                                            buffers, tensor_buffer, greedy_cfg, rng);
            auto t1 = std::chrono::steady_clock::now();
            stats.add(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
        std::cout << "  [" << label << "] game " << (i + 1) << "/" << num_games
                  << " done, " << stats.samples_us.size() << " turns, "
                  << elapsed << "s elapsed\n" << std::flush;
    }
    return stats;
}

void report(const std::string& label, const LatencyStats& s, double load_secs, long rss_delta_kb) {
    std::cout << "\n=== " << label << " ===\n"
              << "  turns sampled:      " << s.samples_us.size() << "\n"
              << "  table load time:    " << load_secs << " s\n"
              << "  RSS delta:          " << (rss_delta_kb / 1024.0) << " MB\n"
              << "  mean turn latency:  " << s.mean() << " us\n"
              << "  p50:                " << s.percentile(0.50) << " us\n"
              << "  p95:                " << s.percentile(0.95) << " us\n"
              << "  p99:                " << s.percentile(0.99) << " us\n"
              << "  max:                " << s.max() << " us\n" << std::flush;
}

template <typename Traits>
int run_variant(const std::string& variant_label, const std::string& checkpoint_path,
                 int num_games, uint64_t seed,
                 const std::string& real_cache, const std::string& distilled_artifacts_dir) {
    ModelConfig ckpt_cfg = ModelTrainer::config_from_checkpoint(checkpoint_path);

    torch::Device cpu(torch::kCPU);
    torch::Device gpu = torch::cuda::is_available() ? torch::Device(torch::kCUDA) : cpu;
    if (!torch::cuda::is_available()) {
        std::cout << "[" << variant_label << "] CUDA not available; GPU configs will run on CPU.\n";
    }

    std::cout << "[" << variant_label << "] loading real dense dp_tables from "
              << real_cache << " ...\n" << std::flush;
    // --- Real dense tables ---
    long rss0 = rss_kb();
    auto tr0 = std::chrono::steady_clock::now();
    ::unsetenv("PRO_YAMS_NO_DP");
    ::setenv("DP_TABLES_CACHE", real_cache.c_str(), 1);
    PrecomputedTables tables_real;
    init_precomputed_tables(tables_real);
    auto tr1 = std::chrono::steady_clock::now();
    long rss1 = rss_kb();
    double real_load_s = std::chrono::duration<double>(tr1 - tr0).count();
    ::unsetenv("DP_TABLES_CACHE");
    std::cout << "[" << variant_label << "] real dense dp_tables loaded in "
              << real_load_s << "s\n" << std::flush;

    // --- Distilled backend, CPU / GPU ---
    // PRO_YAMS_NO_DP=1 skips step 6 of init_precomputed_tables entirely, so
    // the golden (dice/score/probability) tables get built but dp_tables
    // stays default-constructed (empty dense arrays, distilled == nullptr)
    // -- the real 3.4 GB dp_v1.bin is never touched for these two configs,
    // which is the whole point of the memory-footprint comparison. We then
    // attach the live MLP/quantized backend manually.
    ::setenv("PRO_YAMS_NO_DP", "1", 1);

    auto td0 = std::chrono::steady_clock::now();
    PrecomputedTables tables_distilled_cpu;
    init_precomputed_tables(tables_distilled_cpu);
    tables_distilled_cpu.dp_tables.distilled =
        std::make_unique<DistilledDpBackend>(distilled_artifacts_dir, cpu);
    auto td1 = std::chrono::steady_clock::now();
    double distilled_cpu_load_s = std::chrono::duration<double>(td1 - td0).count();
    std::cout << "[" << variant_label << "] distilled backend (CPU) loaded in "
              << distilled_cpu_load_s << "s\n" << std::flush;

    auto tg0 = std::chrono::steady_clock::now();
    PrecomputedTables tables_distilled_gpu;
    init_precomputed_tables(tables_distilled_gpu);
    tables_distilled_gpu.dp_tables.distilled =
        std::make_unique<DistilledDpBackend>(distilled_artifacts_dir, gpu);
    auto tg1 = std::chrono::steady_clock::now();
    double distilled_gpu_load_s = std::chrono::duration<double>(tg1 - tg0).count();
    std::cout << "[" << variant_label << "] distilled backend (GPU) loaded in "
              << distilled_gpu_load_s << "s\n" << std::flush;

    ::unsetenv("PRO_YAMS_NO_DP");

    ModelTrainer trainer_cpu(ckpt_cfg, cpu);
    ModelTrainer trainer_gpu(ckpt_cfg, gpu);
    int step = 0; double temp = 1.0, eps = 0.0;
    trainer_cpu.load_checkpoint(checkpoint_path, step, temp, eps);
    trainer_gpu.load_checkpoint(checkpoint_path, step, temp, eps);

    std::cout << "\n########## " << variant_label << " (" << num_games << " games/config) ##########\n" << std::flush;

    {
        auto s = bench_config<Traits>(variant_label + " real-CPU", trainer_cpu.model_mut(), cpu, tables_real, num_games, seed);
        report(variant_label + " real-CPU", s, real_load_s, rss1 - rss0);
    }
    {
        auto s = bench_config<Traits>(variant_label + " real-GPU", trainer_gpu.model_mut(), gpu, tables_real, num_games, seed);
        report(variant_label + " real-GPU", s, real_load_s, rss1 - rss0);
    }
    {
        long rssA = rss_kb();
        auto s = bench_config<Traits>(variant_label + " distilled-CPU", trainer_cpu.model_mut(), cpu, tables_distilled_cpu, num_games, seed);
        long rssB = rss_kb();
        report(variant_label + " distilled-CPU", s, distilled_cpu_load_s, rssB - rssA);
        auto* backend = static_cast<DistilledDpBackend*>(tables_distilled_cpu.dp_tables.distilled.get());
        std::cout << "  distilled resident bytes (weights+patches+q8): "
                  << (backend ? backend->resident_bytes() : 0) / 1e6 << " MB\n" << std::flush;
    }
    {
        auto s = bench_config<Traits>(variant_label + " distilled-GPU", trainer_gpu.model_mut(), gpu, tables_distilled_gpu, num_games, seed);
        report(variant_label + " distilled-GPU", s, distilled_gpu_load_s, 0);
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    at::set_num_interop_threads(1);

    int num_games = 200;
    uint64_t seed = 0;
    std::string ckpt_1v1 = "/home/sorin/pro-yams/models/weights/1v1/best";
    std::string ckpt_2v2 = "/home/sorin/pro-yams/models/weights/2v2/best";
    std::string real_cache = "cache/dp_tables/dp_v1.bin";
    std::string distilled_artifacts_dir = "/home/sorin/pro-yams/models/dp-features";
    std::string only_variant;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--games") num_games = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--ckpt-1v1") ckpt_1v1 = next();
        else if (a == "--ckpt-2v2") ckpt_2v2 = next();
        else if (a == "--real-cache") real_cache = next();
        else if (a == "--distilled-artifacts") distilled_artifacts_dir = next();
        else if (a == "--variant") only_variant = next();
        else { std::cerr << "Unknown arg: " << a << "\n"; return 1; }
    }

    std::cout << "cuda available: " << (torch::cuda::is_available() ? "yes" : "no") << "\n";

    int rc = 0;
    if (only_variant.empty() || only_variant == "1v1") {
        rc |= run_variant<Yams1v1>("1v1", ckpt_1v1, num_games, seed, real_cache, distilled_artifacts_dir);
    }
    if (only_variant.empty() || only_variant == "2v2") {
        rc |= run_variant<Yams2v2>("2v2", ckpt_2v2, num_games, seed, real_cache, distilled_artifacts_dir);
    }
    return rc;
}
