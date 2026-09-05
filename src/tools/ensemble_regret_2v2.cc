// ---------------------------------------------------------------------------
// Does averaging several networks pick better moves? Judged by exact V*.
//
// Motivation from doc 25: within a sibling group the network's error splits
// almost evenly into a common part and a DIFFERENTIAL part (~0.045 RMS), and
// only the differential can change which move is chosen. Averaging independent
// estimates reduces variance in exactly that term. Unlike everything else tried
// tonight this needs NO training -- it is an inference-time change -- so if it
// works it is immediately available.
//
// Both policies are scored against exact V* on the same candidate set:
//
//     regret_single   = V*(best) - V*(argmax_c V_0(c))
//     regret_ensemble = V*(best) - V*(argmax_c mean_m V_m(c))
//
// Exact V* arbitrates, so this carries none of the selection bias that made
// search_headroom_2v2's positive gaps meaningless (see doc 25).
//
// Honest prior: these checkpoints are NOT independent. 425k/400k are earlier
// snapshots of the run that produced 450k, and the swept models are fine-tuned
// FROM 450k, so their errors are correlated and variance reduction will be far
// short of the 1/sqrt(M) an independent ensemble would give. A null here does
// not refute ensembling in general, only ensembling of these weights.
//
// CAVEAT inherited from the corpus: candidates come from rolls_left=2, the union
// over all dice outcomes rather than a real choice set. Both policies see the
// same set, so the comparison is fair; absolute levels are not comparable to
// the on-policy regret figures.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "tools/endgame_position_file_2v2.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"

namespace {
using G = Yams2v2;

std::vector<float> forward_rows(ProYamsNet& net, torch::Device device,
                                const std::vector<float>& rows, int n, int width) {
    std::vector<float> out(static_cast<size_t>(std::max(0, n)));
    if (n <= 0) return out;
    torch::NoGradGuard no_grad;
    auto t = torch::from_blob(const_cast<float*>(rows.data()),
                              {n, G::kTensorSize}, torch::kFloat32);
    if (width < G::kTensorSize) t = t.slice(1, 0, width).contiguous();
    auto s = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
    std::memcpy(out.data(), s.data_ptr<float>(), static_cast<size_t>(n) * sizeof(float));
    return out;
}

void encode_board(const BoardStateT<G>& board, int perspective,
                  const PrecomputedTables& tables, float* out) {
    GameContextT<G> ctx;
    rebuild_context_from_board<G>(board, ctx);
    std::array<float, G::kTensorSize> full{};
    generate_tensor<G>(board, ctx, perspective, tables, full.data());
    std::memcpy(out, full.data(), G::kTensorSize * sizeof(float));
}

struct Acc {
    long n = 0;
    double single = 0.0, ens = 0.0;
    long agree = 0, ens_better = 0, ens_worse = 0;
};

void report(int h, const Acc& a) {
    if (a.n == 0) return;
    const double n = static_cast<double>(a.n);
    std::printf("  D_%-3d n=%-5ld  regret single %.6f  ensemble %.6f  delta %+.6f  "
                "same move %5.1f%%  ens better %4ld / worse %4ld\n",
                h, a.n, a.single / n, a.ens / n, (a.ens - a.single) / n,
                100.0 * static_cast<double>(a.agree) / n, a.ens_better, a.ens_worse);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> ckpts;
    std::string baseline_config, positions;
    bool lucky = true;
    int per_horizon = 200;
    std::vector<int> horizons = {6, 7, 8};
    uint64_t seed = 987654;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--checkpoint") ckpts.push_back(nxt());
        else if (a == "--baseline-config") baseline_config = nxt();
        else if (a == "--positions") positions = nxt();
        else if (a == "--no-lucky-yams") lucky = false;
        else if (a == "--positions-per-horizon") per_horizon = std::stoi(nxt());
        else if (a == "--seed") seed = std::stoull(nxt());
        else if (a == "--horizons") {
            horizons.clear();
            std::string s = nxt(), tok;
            for (char c : s) {
                if (c == ',') { if (!tok.empty()) horizons.push_back(std::stoi(tok)); tok.clear(); }
                else tok.push_back(c);
            }
            if (!tok.empty()) horizons.push_back(std::stoi(tok));
        }
    }
    if (ckpts.size() < 2 || positions.empty() || baseline_config.empty()) {
        std::fprintf(stderr, "usage: --checkpoint A --checkpoint B [...] "
                             "--baseline-config F --positions FILE\n"
                             "first --checkpoint is the single-net reference\n");
        return 2;
    }

    GameRules rules;
    rules.yams_first_roll_bonus = lucky;
    set_game_rules(rules);
    torch::set_num_threads(6);

    const torch::Device device =
        torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

    std::vector<std::unique_ptr<ModelTrainer>> nets;
    std::vector<int> widths;
    for (const std::string& c : ckpts) {
        ModelConfig cfg = ModelTrainer::config_from_checkpoint(c);
        if (!ModelTrainer::checkpoint_has_output_activation(c)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(baseline_config).output_activation;
        }
        endgame_tool::validate_baseline_contract<G>(baseline_config, cfg);
        auto m = std::make_unique<ModelTrainer>(cfg, device);
        m->load_weights(c);
        m->model_mut().eval();
        widths.push_back(cfg.input_size);
        nets.push_back(std::move(m));
        std::printf("loaded %s (width %d)\n", c.c_str(), widths.back());
    }

    std::printf("Building precomputed tables ...\n");
    std::fflush(stdout);
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    std::map<int, std::vector<BoardStateT<G>>> pool;
    std::map<int, long> seen;
    std::mt19937_64 rng(seed);
    {
        std::ifstream in(positions, std::ios::binary);
        endgame2v2::PositionFileHeader hh{};
        in.read(reinterpret_cast<char*>(&hh), sizeof(hh));
        if (!in || hh.magic != endgame2v2::kPositionFileMagic) {
            std::fprintf(stderr, "not a v4 position file\n");
            return 2;
        }
        if (hh.header_size != sizeof(hh)) in.seekg(hh.header_size, std::ios::beg);
        endgame2v2::PositionRecord r{};
        while (in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            const int hz = r.horizon;
            if (std::find(horizons.begin(), horizons.end(), hz) == horizons.end()) continue;
            auto& v = pool[hz];
            const long k = ++seen[hz];
            if (static_cast<int>(v.size()) < per_horizon) v.push_back(r.board);
            else {
                const long j = static_cast<long>(rng() % static_cast<uint64_t>(k));
                if (j < per_horizon) v[static_cast<size_t>(j)] = r.board;
            }
        }
    }

    std::printf("\nTrue regret under exact V*: does averaging %zu networks pick better?\n"
                "(delta < 0 means the ensemble genuinely helps)\n\n", nets.size());

    for (const int horizon : horizons) {
        auto it = pool.find(horizon);
        if (it == pool.end()) continue;
        Acc acc;
        for (const BoardStateT<G>& board : it->second) {
            if (is_terminal<G>(board)) continue;
            const int mover = board.current_player;
            GameContextT<G> ctx;
            rebuild_context_from_board<G>(board, ctx);
            GameStateT<G> live{};
            live.board = board;
            live.rolls_left = 2;
            SolverBuffers rb{};
            solver_get_requests<G>(live, ctx, tables, rb);
            const int nc = rb.request_count;
            if (nc < 2) continue;

            std::vector<BoardStateT<G>> child(nc);
            std::vector<float> rows(static_cast<size_t>(nc) * G::kTensorSize);
            for (int c = 0; c < nc; ++c) {
                const auto a = exact_make_canonical_afterstate<G>(board, ctx, rb.requests[c]);
                child[c] = a.board;
                encode_board(a.board, a.perspective_player, tables,
                             rows.data() + static_cast<size_t>(c) * G::kTensorSize);
            }

            std::vector<double> mean(static_cast<size_t>(nc), 0.0);
            std::vector<float> v0;
            for (size_t m = 0; m < nets.size(); ++m) {
                const auto v = forward_rows(nets[m]->model_mut(), device, rows, nc,
                                            widths[m]);
                if (m == 0) v0 = v;
                for (int c = 0; c < nc; ++c) mean[static_cast<size_t>(c)] += v[static_cast<size_t>(c)];
            }
            for (int c = 0; c < nc; ++c) mean[static_cast<size_t>(c)] /= static_cast<double>(nets.size());

            std::vector<double> vstar(static_cast<size_t>(nc), 0.0);
            for (int c = 0; c < nc; ++c) {
                ExactEndgameSolverT<G> solver(std::max(1, horizon - 1), tables);
                solver.set_decidedness_pruning(true);
                vstar[static_cast<size_t>(c)] = solver.value_afterstate(child[c], mover);
            }

            int ps = 0, pe = 0, best = 0;
            for (int c = 1; c < nc; ++c) {
                if (v0[static_cast<size_t>(c)] > v0[static_cast<size_t>(ps)]) ps = c;
                if (mean[static_cast<size_t>(c)] > mean[static_cast<size_t>(pe)]) pe = c;
                if (vstar[static_cast<size_t>(c)] > vstar[static_cast<size_t>(best)]) best = c;
            }
            const double rs = vstar[static_cast<size_t>(best)] - vstar[static_cast<size_t>(ps)];
            const double re = vstar[static_cast<size_t>(best)] - vstar[static_cast<size_t>(pe)];
            ++acc.n;
            acc.single += rs;
            acc.ens += re;
            if (ps == pe) ++acc.agree;
            else if (re < rs - 1e-12) ++acc.ens_better;
            else if (re > rs + 1e-12) ++acc.ens_worse;
        }
        report(horizon, acc);
        std::fflush(stdout);
    }
    std::printf("\nA negative delta with ens-better > ens-worse is a REAL, training-free\n"
                "improvement worth a tournament. Otherwise ensembling these weights is dead.\n");
    return 0;
}
