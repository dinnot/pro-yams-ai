// ===========================================================================
// tensor_fixture_gen — afterstate tensor validation fixture generator.
//
// Produces JSONL fixtures pairing a board afterstate with this engine's own
// generate_tensor<Traits>() output, for validating the TS tensor port (T58)
// against the real C++ math (T57's distilled DP-feature runtime fills in
// Groups E/F on the TS side; this fixture is generated with the REAL DP
// tables (cache/dp_tables/dp_v1.bin), so it also lets the TS port check its
// approximation error against ground truth).
//
// Semantics match generate_tensor_batch's real call site (self_play/worker.cc):
// the tensor is generated from the perspective of the player who JUST placed,
// using the POST-placement board + context (not the pre-placement state the
// solver clones internally) — perform_placement() already advances
// board.current_player, so the perspective player is captured before calling
// it, then generate_tensor() is called after, with that captured index.
//
// No dice/rollsLeft/context appears in the fixture: generate_tensor() takes
// none of those (it is a pure function of board+context+player), and
// GameContextT is fully derivable on the TS side from a BoardState alone via
// the already-proven rebuildContextFromBoard (T07) — mirroring how the golden
// corpus itself records only dice+action, not full internal engine state.
// ===========================================================================

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "engine/board_init.h"
#include "engine/constants.h"
#include "engine/game_context.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_state.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"

#include "heuristic/heuristic_bot.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

#ifdef FIXTURE_DISTILLED
#include <cstdlib>
#include <torch/torch.h>
#include "solver/dp_tables_distilled.h"
#endif

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

static PrecomputedTables* g_tables = nullptr;

// ---------------------------------------------------------------------------
// Action policy — same shape as golden_gen's: a mix of random-legal (breadth)
// and real solver-driven heuristic play (realism), so sampled afterstates
// span both "weird"/forced-scratch boards and boards a strong agent reaches.
// ---------------------------------------------------------------------------
struct Action { bool reroll = false; int holdMask = 0; int column = 0, row = 0; };

template <typename Traits>
static Action heuristic_action(GameStateT<Traits>& gs, GameContextT<Traits>& ctx,
                               SolverBuffers& buffers, bool reroll_ok) {
    if (gs.rolls_left == 2) {
        buffers.dp_computed = false;
        solver_get_requests<Traits>(gs, ctx, *g_tables, buffers);
        heuristic_evaluate_v2<Traits>(gs.board, ctx, buffers.requests,
                                      buffers.request_count, buffers.evs, *g_tables);
    }
    SolverResult r = solver_resolve_greedy<Traits>(gs, ctx, *g_tables, buffers);
    Action a;
    if (r.should_place) { a.column = r.placement.column; a.row = r.placement.row; return a; }
    if (!reroll_ok) {
        int id = get_dice_state_id(gs.dice, *g_tables);
        int16_t ri = buffers.stop_request_idx[id];
        if (ri < 0) ri = 0;
        a.column = buffers.requests[ri].placement.column;
        a.row = buffers.requests[ri].placement.row;
        return a;
    }
    a.reroll = true;
    a.holdMask = r.hold_mask & 0x1F;
    return a;
}

template <typename Traits>
static Action random_action(const GameStateT<Traits>& gs, const LegalPlacementCache& legal,
                            bool reroll_ok, RNG& rng) {
    Action a;
    double p_reroll = (gs.rolls_left == 2) ? 0.55 : 0.45;
    if (reroll_ok && rng.uniform_double() < p_reroll) {
        a.reroll = true;
        a.holdMask = rng.uniform_int(0, 31);
        return a;
    }
    int pick = rng.uniform_int(0, legal.count - 1);
    a.column = legal.placements[pick].column;
    a.row = legal.placements[pick].row;
    return a;
}

// ---------------------------------------------------------------------------
// Serialize board.cells[player][col][row] as a nested JSON array, matching
// the shape @proyams/engine's TS BoardState already uses internally (only
// the AI gRPC wire format flattens it) — so the fixture consumer needs no
// reshaping.
// ---------------------------------------------------------------------------
template <typename Traits>
static json cells_to_json(const BoardStateT<Traits>& board) {
    json j = json::array();
    for (int p = 0; p < Traits::kNumPlayers; ++p) {
        json jp = json::array();
        for (int c = 0; c < kNumColumns; ++c) {
            json jc = json::array();
            for (int r = 0; r < kNumRows; ++r) jc.push_back(static_cast<int>(board.cells[p][c][r]));
            jp.push_back(jc);
        }
        j.push_back(jp);
    }
    return j;
}

// ---------------------------------------------------------------------------
// Simulate games for one variant, sampling one fixture line per placement
// (from the placer's perspective, post-placement) up to max_samples total.
// ---------------------------------------------------------------------------
template <typename Traits>
static void generate_variant(const std::string& variant, uint64_t master_seed,
                             int max_games, int max_samples, int sample_stride,
                             const fs::path& out_file) {
    RNG seeder(master_seed);
    fs::create_directories(out_file.parent_path());
    std::ofstream ofs(out_file);
    if (!ofs) { std::cerr << "FATAL: cannot open " << out_file << "\n"; std::exit(3); }

    int samples = 0;
    int games = 0;
    for (; games < max_games && samples < max_samples; ++games) {
        RNG rng(seeder.next());
        GameStateT<Traits> gs;
        GameContextT<Traits> ctx;
        auto buffers = std::make_unique<SolverBuffers>();
        init_game<Traits>(gs, ctx, rng);

        // Alternate policy per game: even games heuristic (realism), odd
        // games random-legal (breadth/forced-scratch coverage).
        const bool use_heuristic = (games % 2 == 0);
        int placement_idx = 0;

        while (!is_terminal<Traits>(gs.board) && samples < max_samples) {
            const bool reroll_ok = can_reroll<Traits>(gs, ctx);
            const LegalPlacementCache& legal = get_legal_placements<Traits>(gs, ctx);

            Action a = use_heuristic
                          ? heuristic_action<Traits>(gs, ctx, *buffers, reroll_ok)
                          : random_action<Traits>(gs, legal, reroll_ok, rng);

            if (a.reroll) {
                perform_reroll<Traits>(gs, static_cast<uint8_t>(a.holdMask), rng);
                continue;
            }

            const int player = gs.board.current_player;  // perspective, captured pre-advance
            perform_placement<Traits>(gs, ctx, a.column, a.row, rng);
            const bool sample_this = (placement_idx++ % sample_stride) == 0;
            if (!sample_this) continue;

            std::vector<float> tensor(Traits::kTensorSize);
            generate_tensor<Traits>(gs.board, ctx, player, *g_tables, tensor.data());
            // Round to 6 decimal places in double space: the raw float32
            // values otherwise widen to double with long ULP-artifact tails
            // (e.g. 0.800000011920929 for what is really 0.8), bloating the
            // fixture file for no precision that matters here (an approximate
            // TS port has far coarser tolerance than 1e-6).
            std::vector<double> tensor_rounded(Traits::kTensorSize);
            for (int i = 0; i < Traits::kTensorSize; ++i)
                tensor_rounded[i] = std::round(static_cast<double>(tensor[i]) * 1e6) / 1e6;

            json j;
            j["variant"] = variant;
            j["cells"] = cells_to_json<Traits>(gs.board);
            j["coefficients"] = std::vector<int>(gs.board.coefficients, gs.board.coefficients + kNumColumns);
            j["player"] = player;
            j["cellsFilled"] = gs.board.cells_filled;
            j["tensor"] = tensor_rounded;
            ofs << j.dump() << "\n";
            ++samples;
        }
    }
    ofs.close();
    std::cout << "[" << variant << "] " << games << " games -> " << samples
              << " tensor samples (kTensorSize=" << Traits::kTensorSize << ") -> " << out_file << "\n";
}

static void usage(const char* prog) {
    std::cout <<
        "Usage: " << prog << " [options]\n"
        "  --seed N            master seed (default 20260720)\n"
        "  --games N           max games to simulate per variant (default 40)\n"
        "  --max-samples N     max tensor samples to emit per variant (default 250)\n"
        "  --sample-stride N   emit 1 in every N placements, spreading samples\n"
        "                      across more distinct games (default 6)\n"
        "  --variant V         '1v1', '2v2', or 'both' (default both)\n"
        "  --out DIR           output directory (default ./tensor-fixture-out)\n";
}

int main(int argc, char** argv) {
    uint64_t seed = 20260720ULL;
    int games = 40;
    int max_samples = 250;
    int sample_stride = 6;
    std::string variant = "both";
    fs::path out = "tensor-fixture-out";
    std::string dp_distilled;   // FIXTURE_DISTILLED build only: distilled bundle dir

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--seed") seed = std::stoull(next());
        else if (a == "--games") games = std::stoi(next());
        else if (a == "--max-samples") max_samples = std::stoi(next());
        else if (a == "--sample-stride") sample_stride = std::stoi(next());
        else if (a == "--variant") variant = next();
        else if (a == "--out") out = next();
#ifdef FIXTURE_DISTILLED
        else if (a == "--dp-distilled") dp_distilled = next();
#endif
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::cerr << "unknown arg: " << a << "\n"; usage(argv[0]); return 1; }
    }

    GameRules rules;
    rules.yams_first_roll_bonus = true;
    set_game_rules(rules);

    PrecomputedTables tables;
#ifdef FIXTURE_DISTILLED
    // Same distilled DP the VPS server / offline player use, so the TS port's
    // DP groups can be checked exactly rather than against the real tables.
    if (!dp_distilled.empty()) ::setenv("PRO_YAMS_NO_DP", "1", 1);
#endif
    init_precomputed_tables(tables);
#ifdef FIXTURE_DISTILLED
    if (!dp_distilled.empty()) {
        auto backend = std::make_unique<DistilledDpBackend>(dp_distilled, torch::Device(torch::kCPU));
        backend->set_curve_cache_capacity(4096);
        tables.dp_tables.distilled = std::move(backend);
        std::cout << "DP: distilled bundle " << dp_distilled << "\n";
    }
#endif
    g_tables = &tables;

    if (variant == "both" || variant == "1v1")
        generate_variant<Yams1v1>("1v1", seed, games, max_samples, sample_stride, out / "1v1_tensor_fixture.jsonl");
    if (variant == "both" || variant == "2v2")
        generate_variant<Yams2v2>("2v2", seed ^ 0x9E3779B97F4A7C15ULL, games, max_samples, sample_stride, out / "2v2_tensor_fixture.jsonl");

    return 0;
}
