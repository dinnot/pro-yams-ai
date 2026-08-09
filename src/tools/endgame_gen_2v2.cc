// ---------------------------------------------------------------------------
// endgame_gen_2v2 — positions + exact endgame labels for the 2v2 sweep.
//
// WHY THIS EXISTS RATHER THAN endgame_exact_gen. That tool writes the corpus
// schema, whose CorpusRecord embeds BoardState (== BoardStateT<Yams1v1>) and
// whose encode_board serialises that layout. Porting it means templating the
// serialiser, and a silent mistake there corrupts labels invisibly. This tool
// writes a trivial POD file instead: both it and the sweep are compiled from
// the same traits, so struct layout is shared by construction. Nothing here is
// meant to outlive the 2v2 experiment.
//
// WHAT IT DOES. Plays greedy self-play games with the 2v2 network. For turns
// whose afterstate lands at horizon <= --exact-through it emits the COMPLETE
// sibling group — every legal afterstate of that turn, each with its exact V* —
// exactly as endgame_exact_gen does for 1v1 via evaluate_live_pre_roll. Deeper
// turns contribute the single on-policy afterstate with no label; the sweep
// seeds those from the network.
//
// WHY SIBLINGS AND NOT JUST THE CHOSEN STATE. The network selects moves by
// RANKING all candidate afterstates, so training only on the action the old
// policy happened to pick constrains the ranking at exactly one point. MAE on
// that slice improves while the rejected alternatives drift, and the policy
// then walks straight into the unprotected states. An earlier version of this
// tool solved only the chosen afterstate; it produced a network with 34-64%
// better endgame MAE that played 115 ELO worse. 21_endgame_plan_of_record.md
// and doc 22 both flagged the counterfactual children as structurally
// essential — in 1v1 they are ~92% of the exact decision data.
//
// Decidedness pruning is OFF for 2v2 (decided_bound is 2-player only), so
// these are brute-force solves. Measured affordable: ~7.5x nodes per depth,
// ~2.7 core-s at depth 8, so eight solves per game costs ~3.2 core-s.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/scoring.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/endgame_position_file_2v2.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

using G = Yams2v2;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string out;
    int games = 20000;
    // Complete sibling groups at horizons <= this. A group at horizon h needs a
    // live-root solve of depth h+1, so sibling_through = K-1 keeps the deepest
    // solve at depth K -- the design in 18_endgame_exact_pilot_impl_plan.md.
    int sibling_through = -1;      // -1 = exact_through - 1
    int exact_through = 8;
    int cohort = 256;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    uint64_t seed = 20260809;
    bool decidedness_pruning = true;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

void usage() {
    std::cout
        << "endgame_gen_2v2 — 2v2 positions with exact endgame labels\n\n"
        << "Required:\n"
        << "  --checkpoint STEM       2v2 network used to play the games\n"
        << "  --out FILE              position file to write\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH  default checkpoint-dir/config.yaml\n"
        << "  --games N               default 20000 (one position per horizon each)\n"
        << "  --exact-through K       deepest horizon with any exact label, default 8\n"
        << "  --sibling-through S     complete sibling groups at horizons <= S,\n"
        << "                          default K-1 (a group at h costs a depth h+1 solve,\n"
        << "                          so this keeps the deepest solve at depth K)\n"
        << "  --cohort N              games evaluated per forward pass, default 256\n"
        << "  --threads N             solver workers\n"
        << "  --seed N                default 20260809\n"
        << "  --no-decidedness-pruning  brute force; use to validate the bound\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--checkpoint") opt.checkpoint = next("--checkpoint");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--games") opt.games = std::stoi(next("--games"));
        else if (arg == "--exact-through") opt.exact_through = std::stoi(next("--exact-through"));
        else if (arg == "--sibling-through") opt.sibling_through = std::stoi(next("--sibling-through"));
        else if (arg == "--cohort") opt.cohort = std::stoi(next("--cohort"));
        else if (arg == "--threads") opt.threads = std::stoi(next("--threads"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--no-decidedness-pruning") opt.decidedness_pruning = false;
        else if (arg == "--decidedness-pruning") opt.decidedness_pruning = true;
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.out.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --out and an explicit Lucky Yams rule are required");
    }
    if (opt.exact_through < 1 || opt.exact_through >= G::kTotalCells) {
        throw std::runtime_error("--exact-through outside the board horizon");
    }
    if (opt.sibling_through < 0) opt.sibling_through = opt.exact_through - 1;
    if (opt.sibling_through > opt.exact_through) {
        throw std::runtime_error("--sibling-through cannot exceed --exact-through");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

std::atomic<bool> g_stop{false};
void request_stop(int) { g_stop.store(true, std::memory_order_relaxed); }

struct GameSlot {
    uint64_t game_id = 0;
    GameStateT<G> state{};
    GameContextT<G> ctx{};
    SolverBuffers buffers{};
    RNG rng;
    explicit GameSlot(uint64_t s) : rng(s) {}
};


}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        if (const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
            no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset: it changes tensor features");
        }
        std::signal(SIGINT, request_stop);
        std::signal(SIGTERM, request_stop);

        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        endgame_tool::validate_baseline_contract<G>(opt.baseline_config, cfg);
        const torch::Device device =
            torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        ModelTrainer holder(cfg, device);
        holder.load_weights(opt.checkpoint);
        holder.model_mut().eval();

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        // Write to .partial and rename only on success, so an interrupted run
        // never leaves a file that looks loadable. A corpus is expensive and a
        // silently-truncated one is worse than none.
        const std::string partial = opt.out + ".partial";
        std::ofstream os(partial, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot write " + partial);
        endgame2v2::PositionFileHeader header;
        header.exact_through = static_cast<uint32_t>(opt.exact_through);
        header.sibling_through = static_cast<uint32_t>(opt.sibling_through);
        header.total_cells = static_cast<uint32_t>(G::kTotalCells);
        header.record_count = 0;   // patched at the end
        os.write(reinterpret_cast<const char*>(&header), sizeof(header));

        // Greedy play, matching how the sweep's backup assumes the policy
        // behaves (SolverConfig defaults are already greedy; explicit here so
        // the assumption is visible rather than inherited).
        SolverConfig greedy_config{};
        greedy_config.exploration_enabled = false;

        const auto started = std::chrono::steady_clock::now();
        uint64_t written = 0, solved = 0, roots_solved = 0, solver_failures = 0;
        uint64_t games_done = 0;
        std::vector<float> pooled, values;
        std::vector<int> rows_per(opt.cohort), offsets(opt.cohort), placing(opt.cohort);
        // Pre-placement boards, needed to enumerate a turn's whole action set.
        std::vector<BoardStateT<G>> live_board(static_cast<size_t>(opt.cohort));
        struct LiveRoot { BoardStateT<G> board; int horizon; uint64_t game_id; uint64_t root_id; };
        uint64_t next_root_id = 1;

        for (int base = 0; base < opt.games && !g_stop.load(std::memory_order_relaxed);
             base += opt.cohort) {
            const int n = std::min(opt.cohort, opt.games - base);
            // Every afterstate of every game in the cohort, tagged with its
            // horizon. Deep ones carry no label; the sweep seeds those.
            std::vector<endgame2v2::PositionRecord> batch;
            batch.reserve(static_cast<size_t>(n) * G::kTotalCells);
            std::vector<LiveRoot> live_roots;
            std::vector<std::unique_ptr<GameSlot>> slots;
            slots.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                auto slot = std::make_unique<GameSlot>(
                    opt.seed + static_cast<uint64_t>(base + i) * 0x9E3779B97F4A7C15ULL);
                slot->game_id = static_cast<uint64_t>(base + i) + 1;
                init_game<G>(slot->state, slot->ctx, slot->rng);
                // The deepest shell's counterfactual parents are the game's
                // opening position, which no afterstate record represents.
                // Emit it so D_kTotalCells-1 is not left chosen-states-only.
                {
                    endgame2v2::PositionRecord pre{};
                    pre.board = slot->state.board;
                    pre.perspective_player = slot->state.board.current_player;
                    pre.horizon = static_cast<uint16_t>(G::kTotalCells);
                    pre.exact = 0;
                    pre.game_id = slot->game_id;
                    pre.origin = static_cast<uint8_t>(endgame2v2::Origin::kRootPre);
                    batch.push_back(pre);
                }
                slots.push_back(std::move(slot));
            }


            while (true) {
                int total_rows = 0, active = 0;
                for (int i = 0; i < n; ++i) {
                    GameSlot& slot = *slots[static_cast<size_t>(i)];
                    if (is_terminal<G>(slot.state.board)) { rows_per[i] = 0; continue; }
                    ++active;
                    offsets[i] = total_rows;
                    placing[i] = slot.state.board.current_player;
                    live_board[static_cast<size_t>(i)] = slot.state.board;
                    const size_t needed =
                        static_cast<size_t>(total_rows + kMaxAfterstateRequests) * G::kTensorSize;
                    if (pooled.size() < needed) pooled.resize(needed);
                    const int count = versioned_turn_prepare<G>(
                        slot.state, slot.ctx, tables, slot.buffers,
                        pooled.data() + static_cast<size_t>(total_rows) * G::kTensorSize);
                    rows_per[i] = count;
                    total_rows += count;
                }
                if (active == 0) break;
                endgame_tool::pooled_forward<G>(holder.model_mut(), device, pooled.data(),
                                                total_rows, cfg.input_size, values);
                for (int i = 0; i < n; ++i) {
                    GameSlot& slot = *slots[static_cast<size_t>(i)];
                    if (is_terminal<G>(slot.state.board)) continue;
                    for (int j = 0; j < rows_per[i]; ++j) {
                        slot.buffers.evs[j] = values[static_cast<size_t>(offsets[i] + j)];
                    }
                    versioned_turn_finish<G>(slot.state, slot.ctx, tables, slot.buffers,
                                             greedy_config, slot.rng);
                    const int horizon = G::kTotalCells - slot.state.board.cells_filled;
                    if (horizon >= 1 && horizon <= opt.sibling_through) {
                        // The whole action set of this turn gets exact labels,
                        // so the chosen afterstate is emitted as part of the
                        // sibling group rather than on its own.
                        live_roots.push_back({live_board[static_cast<size_t>(i)], horizon,
                                              slot.game_id, next_root_id++});
                    } else {
                        endgame2v2::PositionRecord rec{};
                        rec.board = slot.state.board;
                        rec.perspective_player = static_cast<int8_t>(placing[i]);
                        rec.horizon = static_cast<uint16_t>(horizon);
                        rec.exact = 0;
                        rec.target = 0.5;
                        rec.game_id = slot.game_id;
                        rec.root_id = next_root_id++;
                        rec.origin = static_cast<uint8_t>(endgame2v2::Origin::kChosen);
                        batch.push_back(rec);
                    }
                }
            }

            // Exact labels for the shallow tail: solve each live root ONCE with
            // evaluate_live_pre_roll, which returns every immediate request with
            // its exact value, and emit the whole sibling group. This is what
            // endgame_exact_gen does for 1v1, and what an earlier version of
            // this tool omitted — solving only the chosen afterstate left the
            // rankings unconstrained everywhere else.
            std::atomic<size_t> cursor{0};
            std::atomic<size_t> failures{0};
            std::vector<std::vector<endgame2v2::PositionRecord>> per_thread;
            const int nthreads = std::max(1, opt.threads);
            per_thread.resize(static_cast<size_t>(nthreads));
            std::vector<std::thread> workers;
            for (int t = 0; t < nthreads; ++t) {
                workers.emplace_back([&, t] {
                    PrecomputedTables local_tables;
                    init_precomputed_tables(local_tables);
                    auto& out = per_thread[static_cast<size_t>(t)];
                    while (true) {
                        const size_t k = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (k >= live_roots.size()) break;
                        if (g_stop.load(std::memory_order_relaxed)) break;
                        const LiveRoot& root = live_roots[k];
                        // The live board still has `horizon + 1` cells free, so
                        // the solver needs that depth to reach terminal.
                        ExactEndgameSolverT<G> solver(root.horizon + 1, local_tables);
                        solver.set_decidedness_pruning(opt.decidedness_pruning);
                        ExactLiveEvaluationT<G> ev;
                        try {
                            ev = solver.evaluate_live_pre_roll(root.board);
                        } catch (const std::exception&) {
                            // Counted, never silently dropped: a partial group
                            // would otherwise be indistinguishable from a
                            // complete one and would poison the ranking data
                            // it is supposed to supply.
                            failures.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                        for (const auto& req : ev.immediate_requests) {
                            endgame2v2::PositionRecord rec{};
                            rec.board = req.board;
                            rec.perspective_player = req.perspective_player;
                            rec.horizon = static_cast<uint16_t>(
                                G::kTotalCells - req.board.cells_filled);
                            rec.target = req.value;
                            rec.exact = 1;
                            rec.game_id = root.game_id;
                            rec.root_id = root.root_id;
                            rec.origin = static_cast<uint8_t>(endgame2v2::Origin::kSibling);
                            out.push_back(rec);
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();

            // Representative on-policy states between the sibling frontier and
            // the exact frontier: a single depth-h solve each, no group. These
            // are what makes D_(sibling_through+1) an honest test horizon — it
            // has exact labels to score against but is trained only on backups.
            {
                std::vector<size_t> lone;
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (batch[i].exact == 0 &&
                        batch[i].horizon > static_cast<uint16_t>(opt.sibling_through) &&
                        batch[i].horizon <= static_cast<uint16_t>(opt.exact_through)) {
                        lone.push_back(i);
                    }
                }
                std::atomic<size_t> lc{0};
                std::atomic<size_t> lfail{0};
                std::vector<std::thread> lw;
                for (int t = 0; t < nthreads; ++t) {
                    lw.emplace_back([&] {
                        PrecomputedTables lt;
                        init_precomputed_tables(lt);
                        while (true) {
                            const size_t k = lc.fetch_add(1, std::memory_order_relaxed);
                            if (k >= lone.size()) break;
                            if (g_stop.load(std::memory_order_relaxed)) break;
                            auto& rec = batch[lone[k]];
                            ExactEndgameSolverT<G> sv(static_cast<int>(rec.horizon), lt);
                            sv.set_decidedness_pruning(opt.decidedness_pruning);
                            try {
                                rec.target = sv.value_afterstate(rec.board, rec.perspective_player);
                                rec.exact = 1;
                            } catch (const std::exception&) {
                                lfail.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    });
                }
                for (auto& w : lw) w.join();
                solved += lone.size() - lfail.load();
                solver_failures += lfail.load();
            }

            size_t sibling_records = 0;
            for (auto& v : per_thread) {
                sibling_records += v.size();
                batch.insert(batch.end(), v.begin(), v.end());
                v.clear();
                v.shrink_to_fit();
            }
            solved += sibling_records;
            roots_solved += live_roots.size() - failures.load();
            solver_failures += failures.load();

            os.write(reinterpret_cast<const char*>(batch.data()),
                     static_cast<std::streamsize>(batch.size() *
                                                  sizeof(endgame2v2::PositionRecord)));
            if (!os) throw std::runtime_error("short write to " + opt.out);
            written += batch.size();

            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            const int done = base + n;
            games_done = static_cast<uint64_t>(done);
            std::cout << "  games " << done << "/" << opt.games << "  positions " << written
                      << "  exact " << solved << " (" << roots_solved << " roots, "
                      << std::fixed << std::setprecision(1)
                      << (roots_solved ? static_cast<double>(solved) / static_cast<double>(roots_solved) : 0.0)
                      << " siblings/root)  "
                      << secs << "s  eta "
                      << (secs / std::max(1, done) * (opt.games - done) / 60.0) << " min\n"
                      << std::flush;
        }

        // Fail closed on signals. g_stop breaks the loops but the code below
        // used to patch the header and rename anyway, publishing a truncated
        // corpus as a complete one. Roots skipped by a signal are not counted
        // as solver failures either, so completeness cannot be inferred from
        // that field alone.
        const bool stopped = g_stop.load(std::memory_order_relaxed);
        const bool all_games = (games_done >= opt.games);
        if (stopped || !all_games) {
            std::cerr << "endgame_gen_2v2: interrupted after " << games_done << "/"
                      << opt.games << " games — leaving " << partial
                      << " in place and NOT publishing it as a corpus\n";
            return 2;
        }
        header.record_count = written;
        header.requested_games = static_cast<uint64_t>(opt.games);
        header.completed_games = games_done;
        header.root_count = roots_solved;
        header.solver_failures = static_cast<uint32_t>(solver_failures);
        os.seekp(0);
        os.write(reinterpret_cast<const char*>(&header), sizeof(header));
        os.close();
        if (!os) throw std::runtime_error("failed to finalise " + partial);
        std::filesystem::rename(partial, opt.out);
        std::cout << "\nWrote " << written << " positions (" << solved << " exact from "
                  << roots_solved << " complete sibling groups) to " << opt.out << "\n";
        if (solver_failures > 0) {
            std::cout << "WARNING: " << solver_failures
                      << " roots failed to solve and contributed no group\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_gen_2v2: " << error.what() << "\n";
        return 1;
    }
}
