// ---------------------------------------------------------------------------
// Does two-ply search actually pick BETTER moves, judged by exact V*?
//
// search_headroom_2v2 reports gap = max_c V2(c) - V2(pick_1ply). That quantity
// is NON-NEGATIVE BY CONSTRUCTION, because pick_2ply maximises V2. Part of it is
// therefore just the maximum of a noisy estimate, and it cannot distinguish
// "search finds better moves" from "search finds moves that look better to the
// same noisy network". Its midgame values (0.0001-0.0006 per decision) are
// small, but summed over ~156 plies they would imply a large total, so the bias
// has to be settled before anyone acts on them.
//
// Here exact V* arbitrates, which removes the bias entirely:
//
//     regret_1ply = V*(best) - V*(argmax_c V_net(c))
//     regret_2ply = V*(best) - V*(argmax_c V2(c))
//
// If regret_2ply < regret_1ply, deeper search genuinely helps. If they are equal
// -- or if 2-ply is WORSE -- then the headroom tool's positive gaps are
// selection bias and the search avenue is dead. Only horizons where the exact
// solve is affordable can be measured, so this calibrates the tail and bounds
// how much the midgame numbers can be trusted.
//
// CAVEAT inherited from the corpus: requests come from rolls_left=2, so the
// candidate set is the union over all dice outcomes rather than the set a mover
// actually faced. Both policies are scored on the SAME set, so the comparison
// between them is fair; the absolute regret levels are not directly comparable
// to the on-policy figures in doc 25.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "tools/endgame_position_file_2v2.h"
#include "endgame/exact_solver.h"
#include "endgame/value_perspective.h"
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
constexpr int kMaxForwardRows = 16384;

std::vector<float> forward_rows(ProYamsNet& net, torch::Device device,
                                const std::vector<float>& rows, int n, int width) {
    std::vector<float> out(static_cast<size_t>(std::max(0, n)));
    if (n <= 0) return out;
    torch::NoGradGuard no_grad;
    for (int b = 0; b < n; b += kMaxForwardRows) {
        const int take = std::min(kMaxForwardRows, n - b);
        auto t = torch::from_blob(
            const_cast<float*>(rows.data()) + static_cast<size_t>(b) * G::kTensorSize,
            {take, G::kTensorSize}, torch::kFloat32);
        if (width < G::kTensorSize) t = t.slice(1, 0, width).contiguous();
        auto s = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
        std::memcpy(out.data() + b, s.data_ptr<float>(), static_cast<size_t>(take) * sizeof(float));
    }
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
    double r1 = 0.0, r2 = 0.0;      // summed true regret of each policy
    long agree = 0;                 // the two policies chose the same move
    long two_better = 0, two_worse = 0;
    // Per-decision delta moments. Without a CI these rows are unreadable: the
    // policies agree 80-85% of the time, so a row is carried by a handful of
    // differing outcomes and its mean swings wildly between horizons.
    double d_sum = 0.0, d_sumsq = 0.0;
};

void report(const char* label, const Acc& a) {
    if (a.n == 0) return;
    const double n = static_cast<double>(a.n);
    const double mean = a.d_sum / n;
    const double se = std::sqrt(std::max(0.0, a.d_sumsq / n - mean * mean) / n);
    std::printf("  %-6s n=%-5ld  1-ply %.6f  2-ply %.6f  delta %+.6f "
                "[%+.6f,%+.6f]  same %4.1f%%  better %4ld / worse %4ld\n",
                label, a.n, a.r1 / n, a.r2 / n, mean,
                mean - 1.96 * se, mean + 1.96 * se,
                100.0 * static_cast<double>(a.agree) / n, a.two_better, a.two_worse);
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint, baseline_config, positions;
    bool lucky = true;
    int per_horizon = 40, threads = 20;
    std::vector<int> horizons = {7, 8, 9, 10};
    uint64_t seed = 424242;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--checkpoint") checkpoint = nxt();
        else if (a == "--baseline-config") baseline_config = nxt();
        else if (a == "--positions") positions = nxt();
        else if (a == "--no-lucky-yams") lucky = false;
        else if (a == "--positions-per-horizon") per_horizon = std::stoi(nxt());
        else if (a == "--tensor-threads") threads = std::stoi(nxt());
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
    if (checkpoint.empty() || positions.empty()) {
        std::fprintf(stderr, "usage: --checkpoint STEM --positions FILE [--horizons a,b]\n");
        return 2;
    }
    if (baseline_config.empty()) {
        baseline_config = checkpoint.substr(0, checkpoint.find_last_of('/')) + "/config.yaml";
    }

    GameRules rules;
    rules.yams_first_roll_bonus = lucky;
    set_game_rules(rules);
    torch::set_num_threads(6);

    ModelConfig cfg = ModelTrainer::config_from_checkpoint(checkpoint);
    if (!ModelTrainer::checkpoint_has_output_activation(checkpoint)) {
        cfg.output_activation =
            endgame_tool::load_baseline_contract(baseline_config).output_activation;
    }
    endgame_tool::validate_baseline_contract<G>(baseline_config, cfg);
    const torch::Device device =
        torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    ModelTrainer net(cfg, device);
    net.load_weights(checkpoint);
    net.model_mut().eval();

    std::printf("Building precomputed tables ...\n");
    std::fflush(stdout);
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    std::map<int, std::vector<BoardStateT<G>>> pool;
    std::map<int, long> seen;
    std::mt19937_64 rng(seed);
    {
        std::ifstream in(positions, std::ios::binary);
        endgame2v2::PositionFileHeader h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.magic != endgame2v2::kPositionFileMagic) {
            std::fprintf(stderr, "not a v4 position file\n");
            return 2;
        }
        if (h.header_size != sizeof(h)) in.seekg(h.header_size, std::ios::beg);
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

    std::printf("\nTrue regret under exact V*: does a second ply of search pick better?\n"
                "(lower is better; delta < 0 means 2-ply genuinely helps)\n\n");

    Acc all;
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
            const auto v1 = forward_rows(net.model_mut(), device, rows, nc, cfg.input_size);

            // Two-ply value, and exact V*, for every child.
            std::vector<double> v2(static_cast<size_t>(nc), 0.0);
            std::vector<double> vstar(static_cast<size_t>(nc), 0.0);
            bool ok = true;
            for (int c = 0; c < nc && ok; ++c) {
                if (is_terminal<G>(child[c])) {
                    v2[static_cast<size_t>(c)] = v1[static_cast<size_t>(c)];
                } else {
                    GameContextT<G> cctx;
                    rebuild_context_from_board<G>(child[c], cctx);
                    GameStateT<G> gl{};
                    gl.board = child[c];
                    gl.rolls_left = 2;
                    SolverBuffers gb{};
                    solver_get_requests<G>(gl, cctx, tables, gb);
                    if (gb.request_count <= 0) { ok = false; break; }
                    std::vector<float> grows(static_cast<size_t>(gb.request_count) * G::kTensorSize);
                    for (int k = 0; k < gb.request_count; ++k) {
                        const auto ga =
                            exact_make_canonical_afterstate<G>(child[c], cctx, gb.requests[k]);
                        encode_board(ga.board, ga.perspective_player, tables,
                                     grows.data() + static_cast<size_t>(k) * G::kTensorSize);
                    }
                    const auto gv = forward_rows(net.model_mut(), device, grows,
                                                 gb.request_count, cfg.input_size);
                    for (int k = 0; k < gb.request_count; ++k) gb.evs[k] = gv[static_cast<size_t>(k)];
                    const double m2 = solver_compute_pre_roll_ev<G>(child[c], cctx, tables, gb);
                    v2[static_cast<size_t>(c)] =
                        endgame_value_for_player<G>(m2, child[c].current_player, mover);
                }
                // Exact V* of the child, from the mover's own perspective.
                ExactEndgameSolverT<G> solver(std::max(1, horizon - 1), tables);
                solver.set_decidedness_pruning(true);
                const double sv = solver.value_afterstate(child[c], mover);
                vstar[static_cast<size_t>(c)] = sv;
            }
            if (!ok) continue;

            int p1 = 0, p2 = 0, best = 0;
            for (int c = 1; c < nc; ++c) {
                if (v1[static_cast<size_t>(c)] > v1[static_cast<size_t>(p1)]) p1 = c;
                if (v2[static_cast<size_t>(c)] > v2[static_cast<size_t>(p2)]) p2 = c;
                if (vstar[static_cast<size_t>(c)] > vstar[static_cast<size_t>(best)]) best = c;
            }
            const double reg1 = vstar[static_cast<size_t>(best)] - vstar[static_cast<size_t>(p1)];
            const double reg2 = vstar[static_cast<size_t>(best)] - vstar[static_cast<size_t>(p2)];
            ++acc.n;
            acc.r1 += reg1;
            acc.r2 += reg2;
            const double d = reg2 - reg1;
            acc.d_sum += d;
            acc.d_sumsq += d * d;
            ++all.n; all.r1 += reg1; all.r2 += reg2;
            all.d_sum += d; all.d_sumsq += d * d;
            if (p1 == p2) ++all.agree;
            else if (reg2 < reg1 - 1e-12) ++all.two_better;
            else if (reg2 > reg1 + 1e-12) ++all.two_worse;
            if (p1 == p2) ++acc.agree;
            else if (reg2 < reg1 - 1e-12) ++acc.two_better;
            else if (reg2 > reg1 + 1e-12) ++acc.two_worse;
        }
        char label[16];
        std::snprintf(label, sizeof(label), "D_%d", horizon);
        report(label, acc);
        std::fflush(stdout);
    }
    std::printf("\n");
    report("ALL", all);
    std::printf("\nIf delta is ~0 or positive, the positive gaps reported by\n"
                "search_headroom_2v2 are selection bias, not real improvement.\n");
    return 0;
}
