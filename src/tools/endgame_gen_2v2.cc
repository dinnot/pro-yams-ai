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
// WHAT IT DOES. Plays greedy self-play games with the 2v2 network, records
// every afterstate (312 per game, one per placement), and exactly solves the
// ones at horizon <= --exact-through. Deeper positions are written with no
// label; the sweep seeds those from the network itself.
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
#include "tools/versioned_nn_play_turn.h"

namespace {

using G = Yams2v2;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string out;
    int games = 20000;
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
        << "  --exact-through K       solve horizons <= K exactly, default 8\n"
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
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

std::atomic<bool> g_stop{false};
void request_stop(int) { g_stop.store(true, std::memory_order_relaxed); }

struct GameSlot {
    GameStateT<G> state{};
    GameContextT<G> ctx{};
    SolverBuffers buffers{};
    RNG rng;
    explicit GameSlot(uint64_t s) : rng(s) {}
};

void run_model(ProYamsNet& model, const torch::Device& device, const float* rows,
               int count, int width, std::vector<float>& out) {
    if (count == 0) { out.clear(); return; }
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(const_cast<float*>(rows), {count, width}, torch::kFloat32);
    auto result = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    out.assign(result.data_ptr<float>(), result.data_ptr<float>() + count);
}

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

        std::ofstream os(opt.out, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot write " + opt.out);
        endgame2v2::PositionFileHeader header;
        header.exact_through = static_cast<uint32_t>(opt.exact_through);
        header.total_cells = static_cast<uint32_t>(G::kTotalCells);
        header.record_count = 0;   // patched at the end
        os.write(reinterpret_cast<const char*>(&header), sizeof(header));

        // Greedy play, matching how the sweep's backup assumes the policy
        // behaves (SolverConfig defaults are already greedy; explicit here so
        // the assumption is visible rather than inherited).
        SolverConfig greedy_config{};
        greedy_config.exploration_enabled = false;

        const auto started = std::chrono::steady_clock::now();
        uint64_t written = 0, solved = 0;
        std::vector<float> pooled, values;
        std::vector<int> rows_per(opt.cohort), offsets(opt.cohort), placing(opt.cohort);

        for (int base = 0; base < opt.games && !g_stop.load(std::memory_order_relaxed);
             base += opt.cohort) {
            const int n = std::min(opt.cohort, opt.games - base);
            std::vector<std::unique_ptr<GameSlot>> slots;
            slots.reserve(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                auto slot = std::make_unique<GameSlot>(
                    opt.seed + static_cast<uint64_t>(base + i) * 0x9E3779B97F4A7C15ULL);
                init_game<G>(slot->state, slot->ctx, slot->rng);
                slots.push_back(std::move(slot));
            }

            // Every afterstate of every game in the cohort, tagged with its
            // horizon. Deep ones carry no label; the sweep seeds those.
            std::vector<endgame2v2::PositionRecord> batch;
            batch.reserve(static_cast<size_t>(n) * G::kTotalCells);

            while (true) {
                int total_rows = 0, active = 0;
                for (int i = 0; i < n; ++i) {
                    GameSlot& slot = *slots[static_cast<size_t>(i)];
                    if (is_terminal<G>(slot.state.board)) { rows_per[i] = 0; continue; }
                    ++active;
                    offsets[i] = total_rows;
                    placing[i] = slot.state.board.current_player;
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
                run_model(holder.model_mut(), device, pooled.data(), total_rows,
                          cfg.input_size, values);
                for (int i = 0; i < n; ++i) {
                    GameSlot& slot = *slots[static_cast<size_t>(i)];
                    if (is_terminal<G>(slot.state.board)) continue;
                    for (int j = 0; j < rows_per[i]; ++j) {
                        slot.buffers.evs[j] = values[static_cast<size_t>(offsets[i] + j)];
                    }
                    versioned_turn_finish<G>(slot.state, slot.ctx, tables, slot.buffers,
                                             greedy_config, slot.rng);
                    endgame2v2::PositionRecord rec{};
                    rec.board = slot.state.board;
                    rec.perspective_player = static_cast<int8_t>(placing[i]);
                    rec.horizon = static_cast<uint16_t>(
                        G::kTotalCells - slot.state.board.cells_filled);
                    rec.exact = 0;
                    rec.target = 0.5;
                    batch.push_back(rec);
                }
            }

            // Exact labels for the shallow tail, in parallel across the cohort.
            std::vector<size_t> todo;
            for (size_t i = 0; i < batch.size(); ++i) {
                if (batch[i].horizon >= 1 &&
                    batch[i].horizon <= static_cast<uint16_t>(opt.exact_through)) {
                    todo.push_back(i);
                }
            }
            std::atomic<size_t> cursor{0};
            std::vector<std::thread> workers;
            const int nthreads = std::max(1, opt.threads);
            for (int t = 0; t < nthreads; ++t) {
                workers.emplace_back([&] {
                    PrecomputedTables local_tables;
                    init_precomputed_tables(local_tables);
                    while (true) {
                        const size_t k = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (k >= todo.size()) break;
                        if (g_stop.load(std::memory_order_relaxed)) break;
                        endgame2v2::PositionRecord& rec = batch[todo[k]];
                        ExactEndgameSolverT<G> solver(static_cast<int>(rec.horizon),
                                                      local_tables);
                        solver.set_decidedness_pruning(opt.decidedness_pruning);
                        rec.target = solver.value_afterstate(rec.board, rec.perspective_player);
                        rec.exact = 1;
                    }
                });
            }
            for (auto& w : workers) w.join();
            solved += todo.size();

            os.write(reinterpret_cast<const char*>(batch.data()),
                     static_cast<std::streamsize>(batch.size() *
                                                  sizeof(endgame2v2::PositionRecord)));
            if (!os) throw std::runtime_error("short write to " + opt.out);
            written += batch.size();

            const double secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            const int done = base + n;
            std::cout << "  games " << done << "/" << opt.games << "  positions " << written
                      << "  exact " << solved << "  " << std::fixed << std::setprecision(1)
                      << secs << "s  eta "
                      << (secs / std::max(1, done) * (opt.games - done) / 60.0) << " min\n"
                      << std::flush;
        }

        header.record_count = written;
        os.seekp(0);
        os.write(reinterpret_cast<const char*>(&header), sizeof(header));
        os.close();
        std::cout << "\nWrote " << written << " positions (" << solved << " exact) to "
                  << opt.out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_gen_2v2: " << error.what() << "\n";
        return 1;
    }
}
