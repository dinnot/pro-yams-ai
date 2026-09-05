// ---------------------------------------------------------------------------
// Where is the headroom? Measure what ONE extra ply of lookahead would buy,
// per horizon.
//
// Doc 25 established that the baseline gives up only ~0.0004 win probability
// per decision inside the exactly-solvable tail, capping the whole exact-endgame
// programme near +1 ELO. That says the tail is already solved; it does NOT say
// where the remaining strength is. This asks that question directly.
//
// The bot plays a ONE-PLY policy: pick argmax_c V_net(c) over afterstates. A
// two-ply policy picks argmax_c [pre-roll expectimax over c's children, scored
// by V_net] -- exactly the backup operator the sweep applies offline, used here
// as a decision rule instead. The quantity reported is
//
//     search_gap = V2(argmax_c V2) - V2(argmax_c V1)
//
// i.e. the win probability the current policy leaves on the table according to
// the deeper evaluation, in the mover's own perspective.
//
// This is not ground truth -- V2 is still the network's opinion, one ply better
// informed. That is precisely why the tail horizons are included: doc 25 puts
// true regret there near 0.0004, so if this estimator reports a wildly larger
// number at D_4..D_8 it is measuring its own noise and the midgame figures must
// not be believed. Read the tail rows as the calibration check before reading
// the midgame rows as a result.
//
// Cost is quadratic in the branching factor (~20 children at D_7, ~390 at
// D_150, so up to ~150k grandchildren per position). Grandchildren are pooled
// and forwarded in bounded chunks; positions-per-horizon is small on purpose.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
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
                                const std::vector<float>& rows, int n, int input_width) {
    std::vector<float> out(static_cast<size_t>(std::max(0, n)));
    if (n <= 0) return out;
    torch::NoGradGuard no_grad;
    for (int begin = 0; begin < n; begin += kMaxForwardRows) {
        const int take = std::min(kMaxForwardRows, n - begin);
        auto t = torch::from_blob(
            const_cast<float*>(rows.data()) + static_cast<size_t>(begin) * G::kTensorSize,
            {take, G::kTensorSize}, torch::kFloat32);
        if (input_width < G::kTensorSize) t = t.slice(1, 0, input_width).contiguous();
        auto slice = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
        std::memcpy(out.data() + begin, slice.data_ptr<float>(),
                    static_cast<size_t>(take) * sizeof(float));
    }
    return out;
}

// Same helper the sweep uses: build the full-width tensor, keep a prefix. Rows
// are always written at kTensorSize so a narrower checkpoint can be sliced --
// viewing them at input_size instead is the stride bug that invalidated every
// pre-v4 corpus.
void encode(const BoardStateT<G>& board, int perspective, const PrecomputedTables& tables,
            int width, float* out) {
    GameContextT<G> ctx;
    rebuild_context_from_board<G>(board, ctx);
    std::array<float, G::kTensorSize> full{};
    generate_tensor<G>(board, ctx, perspective, tables, full.data());
    std::memcpy(out, full.data(), static_cast<size_t>(width) * sizeof(float));
}

template <typename Body>
void parallel_for(size_t total, int threads, const Body& body) {
    const int workers = std::max(1, std::min(threads, static_cast<int>(total)));
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < workers; ++t) {
        pool.emplace_back([&]() {
            SolverBuffers local{};
            while (true) {
                const size_t i = next.fetch_add(1);
                if (i >= total) break;
                body(i, local);
            }
        });
    }
    for (std::thread& t : pool) t.join();
}

struct Acc {
    long n = 0;
    double sum = 0.0, sumsq = 0.0, worst = 0.0;
    long changed = 0;          // two-ply picks a different move
    long children_sum = 0;
    // STAKES: how much win probability separated the best option from the worst
    // at this decision. A small gap means nothing on its own -- it could mean
    // the policy is capturing a large opportunity almost perfectly, or that
    // there was no opportunity. gap/spread separates those.
    double spread_sum = 0.0;
};

void add(Acc& a, double gap, bool changed, int children, double spread) {
    ++a.n; a.sum += gap; a.sumsq += gap * gap;
    a.worst = std::max(a.worst, gap);
    if (changed) ++a.changed;
    a.children_sum += children;
    a.spread_sum += spread;
}

void report(int horizon, const Acc& a) {
    if (a.n == 0) return;
    const double n = static_cast<double>(a.n);
    const double mean = a.sum / n;
    const double se = std::sqrt(std::max(0.0, a.sumsq / n - mean * mean) / n);
    const double spread = a.spread_sum / n;
    std::printf("  D_%-4d n=%-5ld  gap %+.6f [%+.6f,%+.6f]  changed %5.1f%%  "
                "children %4.0f  stakes(spread) %.4f  gap/stakes %5.2f%%\n",
                horizon, a.n, mean, mean - 1.96 * se, mean + 1.96 * se,
                100.0 * a.changed / n, a.children_sum / n, spread,
                spread > 0 ? 100.0 * mean / spread : 0.0);
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint, baseline_config, positions;
    bool lucky = true;
    int per_horizon = 24, threads = 20;
    std::vector<int> horizons = {4, 6, 8, 12, 20, 40, 80, 160, 240, 300};
    uint64_t seed = 20260810;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--checkpoint") checkpoint = next();
        else if (a == "--baseline-config") baseline_config = next();
        else if (a == "--positions") positions = next();
        else if (a == "--lucky-yams") lucky = true;
        else if (a == "--no-lucky-yams") lucky = false;
        else if (a == "--positions-per-horizon") per_horizon = std::stoi(next());
        else if (a == "--tensor-threads") threads = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--horizons") {
            horizons.clear();
            std::string s = next(), tok;
            for (char c : s) {
                if (c == ',') { if (!tok.empty()) horizons.push_back(std::stoi(tok)); tok.clear(); }
                else tok.push_back(c);
            }
            if (!tok.empty()) horizons.push_back(std::stoi(tok));
        }
    }
    if (checkpoint.empty() || positions.empty()) {
        std::fprintf(stderr,
                     "usage: --checkpoint STEM --positions FILE [--baseline-config F]\n"
                     "       [--horizons a,b,c] [--positions-per-horizon N]\n");
        return 2;
    }
    if (baseline_config.empty()) {
        baseline_config = checkpoint.substr(0, checkpoint.find_last_of('/')) + "/config.yaml";
    }

    GameRules rules;
    rules.yams_first_roll_bonus = lucky;
    set_game_rules(rules);
    torch::set_num_threads(std::min(threads, 6));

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

    std::cout << "Building precomputed tables ...\n" << std::flush;
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    // Reservoir-sample decision boards per requested horizon. Any stored
    // afterstate at horizon h is a legal pre-roll position for the seat named
    // by board.current_player, which is exactly the decision we want to score.
    std::map<int, std::vector<BoardStateT<G>>> pool;
    std::map<int, long> seen;
    std::mt19937_64 rng(seed);
    {
        std::ifstream in(positions, std::ios::binary);
        if (!in) { std::fprintf(stderr, "cannot open %s\n", positions.c_str()); return 2; }
        endgame2v2::PositionFileHeader h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.magic != endgame2v2::kPositionFileMagic) {
            std::fprintf(stderr, "not a v4 position file\n"); return 2;
        }
        if (h.header_size != sizeof(h)) in.seekg(h.header_size, std::ios::beg);
        std::vector<int> want(horizons.begin(), horizons.end());
        endgame2v2::PositionRecord r{};
        while (in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
            const int hz = r.horizon;
            if (std::find(want.begin(), want.end(), hz) == want.end()) continue;
            auto& vec = pool[hz];
            const long k = ++seen[hz];
            if (static_cast<int>(vec.size()) < per_horizon) vec.push_back(r.board);
            else {
                const long j = static_cast<long>(rng() % static_cast<uint64_t>(k));
                if (j < per_horizon) vec[static_cast<size_t>(j)] = r.board;
            }
        }
    }

    std::printf("\nOne extra ply of lookahead: win probability the 1-ply policy leaves\n"
                "on the table, by horizon of the decision position.\n"
                "Tail rows are the CALIBRATION check (doc 25: true regret ~0.0004).\n\n");

    for (const int horizon : horizons) {
        auto it = pool.find(horizon);
        if (it == pool.end() || it->second.empty()) continue;
        Acc acc;
        long terminal_children = 0;

        for (const BoardStateT<G>& board : it->second) {
            if (is_terminal<G>(board)) continue;
            const int mover = board.current_player;
            GameContextT<G> ctx;
            rebuild_context_from_board<G>(board, ctx);

            GameStateT<G> live{};
            live.board = board;
            live.rolls_left = 2;
            SolverBuffers root_buf{};
            solver_get_requests<G>(live, ctx, tables, root_buf);
            const int nc = root_buf.request_count;
            if (nc < 2) continue;

            std::vector<BoardStateT<G>> child(nc);
            std::vector<int8_t> child_persp(nc);
            std::vector<float> child_rows(static_cast<size_t>(nc) * G::kTensorSize);
            for (int c = 0; c < nc; ++c) {
                const auto a = exact_make_canonical_afterstate<G>(board, ctx, root_buf.requests[c]);
                child[c] = a.board;
                child_persp[c] = a.perspective_player;
                encode(a.board, a.perspective_player, tables, G::kTensorSize,
                       child_rows.data() + static_cast<size_t>(c) * G::kTensorSize);
            }
            const auto v1 = forward_rows(net.model_mut(), device, child_rows, nc, cfg.input_size);

            // Second ply: for each child, expectimax over ITS children scored by
            // the same network, then convert back to the original mover's team.
            std::vector<double> v2(static_cast<size_t>(nc), 0.0);
            std::vector<int> gcount(nc, 0);
            std::vector<GameContextT<G>> gctx(nc);
            parallel_for(static_cast<size_t>(nc), threads, [&](size_t c, SolverBuffers& local) {
                if (is_terminal<G>(child[c])) { gcount[c] = 0; return; }
                rebuild_context_from_board<G>(child[c], gctx[c]);
                GameStateT<G> gl{};
                gl.board = child[c];
                gl.rolls_left = 2;
                solver_get_requests<G>(gl, gctx[c], tables, local);
                gcount[c] = local.request_count;
            });

            for (int c = 0; c < nc; ++c) {
                if (gcount[c] == 0) {
                    v2[static_cast<size_t>(c)] = v1[static_cast<size_t>(c)];
                    ++terminal_children;
                    continue;
                }
                std::vector<float> grows(static_cast<size_t>(gcount[c]) * G::kTensorSize);
                SolverBuffers gb{};
                GameStateT<G> gl{};
                gl.board = child[c];
                gl.rolls_left = 2;
                solver_get_requests<G>(gl, gctx[c], tables, gb);
                parallel_for(static_cast<size_t>(gb.request_count), threads,
                             [&](size_t k, SolverBuffers&) {
                    const auto ga = exact_make_canonical_afterstate<G>(
                        child[c], gctx[c], gb.requests[k]);
                    encode(ga.board, ga.perspective_player, tables, G::kTensorSize,
                           grows.data() + k * G::kTensorSize);
                });
                const auto gv = forward_rows(net.model_mut(), device, grows,
                                             gb.request_count, cfg.input_size);
                for (int k = 0; k < gb.request_count; ++k) gb.evs[k] = gv[static_cast<size_t>(k)];
                const double mover2_value =
                    solver_compute_pre_roll_ev<G>(child[c], gctx[c], tables, gb);
                v2[static_cast<size_t>(c)] = endgame_value_for_player<G>(
                    mover2_value, child[c].current_player, mover);
            }

            const int pick1 = static_cast<int>(
                std::max_element(v1.begin(), v1.end()) - v1.begin());
            const int pick2 = static_cast<int>(
                std::max_element(v2.begin(), v2.end()) - v2.begin());
            const double gap = v2[static_cast<size_t>(pick2)] - v2[static_cast<size_t>(pick1)];
            const double lo = *std::min_element(v2.begin(), v2.end());
            const double spread = v2[static_cast<size_t>(pick2)] - lo;
            add(acc, std::max(0.0, gap), pick1 != pick2, nc, spread);
        }
        report(horizon, acc);
        std::fflush(stdout);
    }
    return 0;
}
