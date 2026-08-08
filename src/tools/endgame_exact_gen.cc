#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <torch/torch.h>
#include <torch/version.h>

#include "endgame/corpus.h"
#include "endgame/decided_bound.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

// Raised by SIGTERM/SIGINT. Solvers abandon the root they are on and the run
// writes out everything already finished, so interrupting a batch costs one
// root rather than every hour spent on it.
std::atomic<bool> g_abort{false};

void request_abort(int) { g_abort.store(true, std::memory_order_relaxed); }

using endgame::CorpusRecord;
using endgame::CorpusShardMetadata;
using endgame::CorpusSplit;
using endgame::OriginKind;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string benchmark_report;
    std::string experiment_spec;
    std::string out;
    std::string pool_out;
    uint32_t batch_id = 0;
    int games = 32;
    int min_horizon = 1;
    int max_horizon = 2;
    int preservation_per_game = 32;
    int batch_games = 32;
    int inference_batch = 8192;
    int solver_threads = 1;
    // Defaults to solver_threads: both answer "how many cores may this tool
    // use", just in different phases. Output is identical at any value.
    int game_threads = 0;
    int tensor_check_roots = 32;
    uint64_t seed = 20260805;
    uint64_t split_seed = 1701;
    double undecided_fraction = 0.85;
    bool deduplicate = true;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

struct ActualAfterstate {
    BoardState board{};
    int8_t perspective_player = 0;
    uint16_t horizon = 0;
    uint64_t root_id = 0;
};

struct CompletedGame {
    uint64_t game_id = 0;
    size_t local_index = 0;
    CorpusSplit split = CorpusSplit::kTrain;
    std::vector<ActualAfterstate> afterstates;
};

struct GameSlot {
    GameSlot(uint64_t game_id_value, size_t local_index_value, uint64_t seed_value)
        : game_id(game_id_value), local_index(local_index_value), rng(seed_value) {}

    uint64_t game_id;
    size_t local_index;
    RNG rng;
    GameState state{};
    GameContext ctx{};
    SolverBuffers buffers{};
    std::vector<ActualAfterstate> afterstates;
};

struct ExactTask {
    size_t game_index = 0;
    ActualAfterstate root;
};

struct ExactTaskResult {
    std::vector<CorpusRecord> records;
    ExactSolveStats stats{};
    size_t immediate_count = 0;
};

// ---------------------------------------------------------------------------
// Batch identity.
//
// Pool batches are generated independently and merged later, so a game's id
// must be unique across batches: split_for_game, root_id and every dedup
// provenance field derive from it. The low 32 bits index the game within its
// batch, the high 32 bits name the batch.
// ---------------------------------------------------------------------------
constexpr uint64_t kMaxGamesPerBatch = UINT64_C(1) << 32;

// Seed-derivation scheme. Scheme 1 was `generation_seed + game_id`, under which
// two batches seeded 1000 and 1001 replayed all but one of the same games — a
// non-issue for a single run, fatal once batches are merged. Recorded in every
// manifest so a scheme-1 pool can never be merged with a scheme-2 one.
inline constexpr int kGameSeedScheme = 2;

inline uint64_t global_game_id(uint32_t batch_id, size_t local_index) {
    return (static_cast<uint64_t>(batch_id) << 32) |
           static_cast<uint64_t>(local_index);
}

inline size_t local_index_of(uint64_t game_id) {
    return static_cast<size_t>(game_id & 0xffffffffULL);
}

inline uint64_t game_rng_seed(uint64_t generation_seed, uint64_t game_id) {
    uint64_t x = generation_seed ^ (game_id + UINT64_C(0x9e3779b97f4a7c15));
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

void usage() {
    std::cout
        << "endgame_exact_gen — representative exact-tail corpus generator\n\n"
        << "Required:\n"
        << "  --checkpoint STEM          frozen baseline checkpoint stem\n"
        << "  --out DIR | --pool-out DIR one-shot corpus, or an additive raw pool batch\n\n"
        << "Pool mode (--pool-out) writes every solved record unfiltered, for later merging\n"
        << "and shaping by endgame_corpus_prep. Solving is the slow, additive half; the\n"
        << "shell filters, dedup, balancing and split live in prep and cost seconds.\n\n"
        << "Options:\n"
        << "  --batch-id N               pool batch identity, default 0; MUST be unique per\n"
        << "                             batch or merged games collide (see --pool-out)\n"
        << "  --baseline-config PATH     default checkpoint-dir/config.yaml\n"
        << "  --benchmark-report PATH    required benchmark JSON used to select K\n"
        << "  --experiment-spec PATH     required in --out mode; prep owns it in pool mode\n"
        << "  --games N                  default 32\n"
        << "  --min-horizon N            --out only: shallowest shell, default 1 (skips D_0)\n"
        << "  --max-horizon K            default 2\n"
        << "  --undecided-fraction X     --out only: per-shell undecided target, default 0.85\n"
        << "  --keep-duplicates          --out only: keep repeated positions\n"
        << "  --preservation-per-game N  default 32\n"
        << "  --batch-games N            concurrent game cohort, default 32\n"
        << "  --inference-batch N        preservation inference chunk, default 8192\n"
        << "  --solver-threads N         exact root workers, default 1\n"
        << "  --game-threads N           self-play cohort workers, default = --solver-threads\n"
        << "  --tensor-check-roots N     request/stored tensor checks, default 32\n"
        << "  --seed N                   default 20260805\n"
        << "  --split-seed N             default 1701\n"
        << "  --lucky-yams | --no-lucky-yams  explicit ruleset (required)\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    bool saw_min_horizon = false;
    bool saw_undecided_fraction = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--checkpoint") opt.checkpoint = next("--checkpoint");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--benchmark-report") opt.benchmark_report = next("--benchmark-report");
        else if (arg == "--experiment-spec") opt.experiment_spec = next("--experiment-spec");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--pool-out") opt.pool_out = next("--pool-out");
        else if (arg == "--batch-id") {
            const unsigned long long value = std::stoull(next("--batch-id"));
            if (value > 0xffffffffULL) {
                throw std::runtime_error("--batch-id must fit in 32 bits");
            }
            opt.batch_id = static_cast<uint32_t>(value);
        }
        else if (arg == "--games") opt.games = std::stoi(next("--games"));
        else if (arg == "--min-horizon") {
            opt.min_horizon = std::stoi(next("--min-horizon"));
            saw_min_horizon = true;
        }
        else if (arg == "--max-horizon") opt.max_horizon = std::stoi(next("--max-horizon"));
        else if (arg == "--undecided-fraction") {
            opt.undecided_fraction = std::stod(next("--undecided-fraction"));
            saw_undecided_fraction = true;
        }
        else if (arg == "--keep-duplicates") opt.deduplicate = false;
        else if (arg == "--preservation-per-game") opt.preservation_per_game = std::stoi(next("--preservation-per-game"));
        else if (arg == "--batch-games") opt.batch_games = std::stoi(next("--batch-games"));
        else if (arg == "--inference-batch") opt.inference_batch = std::stoi(next("--inference-batch"));
        else if (arg == "--solver-threads") opt.solver_threads = std::stoi(next("--solver-threads"));
        else if (arg == "--game-threads") opt.game_threads = std::stoi(next("--game-threads"));
        else if (arg == "--tensor-check-roots") opt.tensor_check_roots = std::stoi(next("--tensor-check-roots"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--split-seed") opt.split_seed = std::stoull(next("--split-seed"));
        else if (arg == "--lucky-yams") {
            opt.lucky_yams = true;
            opt.rule_choice_set = true;
        } else if (arg == "--no-lucky-yams") {
            opt.lucky_yams = false;
            opt.rule_choice_set = true;
        }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (!opt.out.empty() && !opt.pool_out.empty()) {
        throw std::runtime_error("--out and --pool-out are mutually exclusive");
    }
    if (opt.checkpoint.empty() || (opt.out.empty() && opt.pool_out.empty()) ||
        opt.benchmark_report.empty() || !opt.rule_choice_set) {
        throw std::runtime_error(
            "--checkpoint, --benchmark-report, --out or --pool-out, and an explicit "
            "Lucky Yams ruleset are required");
    }
    if (opt.pool_out.empty()) {
        if (opt.experiment_spec.empty()) {
            throw std::runtime_error("--experiment-spec is required in --out mode");
        }
    } else {
        // A pool is raw and reusable, so anything that shapes a corpus is a
        // prep argument. Accepting them here would bake a choice into 92
        // core-hours of solving for no reason.
        if (!opt.experiment_spec.empty() || saw_min_horizon ||
            saw_undecided_fraction || !opt.deduplicate) {
            throw std::runtime_error(
                "--experiment-spec, --min-horizon, --undecided-fraction and "
                "--keep-duplicates belong to endgame_corpus_prep, not to --pool-out");
        }
        // Everything a solve produces is kept — except the terminal shell.
        // D_0 is not a deferred choice like the decided/undecided ratio: its
        // value is one compute_duel call on a full sheet, so storing it is
        // redundancy rather than optionality, and doc 20 §5 measured that it
        // carries no training signal self-play does not already supply. The
        // floor also stops the depth-1 root being solved, which produces
        // nothing else — its own D_1 label is a duplicate of a depth-2 root's
        // counterfactual.
        opt.min_horizon = 1;
        opt.undecided_fraction = 0.0;
        opt.deduplicate = false;
        if (static_cast<uint64_t>(opt.games) > kMaxGamesPerBatch) {
            throw std::runtime_error("--games exceeds the per-batch id space");
        }
    }
    if (opt.games <= 0 || opt.max_horizon <= 0 ||
        opt.min_horizon < 0 || opt.min_horizon > opt.max_horizon ||
        opt.undecided_fraction < 0.0 || opt.undecided_fraction >= 1.0 ||
        opt.max_horizon >= Yams1v1::kTotalCells ||
        opt.preservation_per_game <= 0 || opt.batch_games <= 0 ||
        opt.inference_batch <= 0 || opt.solver_threads <= 0 ||
        opt.tensor_check_roots < 0) {
        throw std::runtime_error("generator counts and max horizon are invalid");
    }
    if (opt.game_threads <= 0) opt.game_threads = opt.solver_threads;
    opt.batch_games = std::min(opt.batch_games, opt.games);
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

void require_full_dp_tables() {
    const char* value = std::getenv("PRO_YAMS_NO_DP");
    if (value != nullptr && value[0] != '\0' && value[0] != '0') {
        throw std::runtime_error(
            "PRO_YAMS_NO_DP must be unset: it changes baseline tensor features");
    }
}

void require_new_output_dir(const std::filesystem::path& out) {
    if (std::filesystem::exists(out)) {
        if (!std::filesystem::is_directory(out) ||
            std::filesystem::directory_iterator(out) !=
                std::filesystem::directory_iterator{}) {
            throw std::runtime_error("output path must be a new or empty directory: " +
                                     out.string());
        }
    }
    std::filesystem::create_directories(out);
}

CorpusSplit split_for_game(uint64_t split_seed, uint64_t game_id) {
    return endgame_tool::stable_split_hash(split_seed, game_id) % 10 == 0
               ? CorpusSplit::kValidation
               : CorpusSplit::kTrain;
}

uint64_t root_id(uint64_t game_id, uint16_t horizon) {
    return game_id * static_cast<uint64_t>(Yams1v1::kTotalCells + 1) + horizon;
}

void run_model(ProYamsNet& model, torch::Device device, float* latest_rows,
               int rows, int input_width, std::vector<double>& output_values) {
    output_values.resize(static_cast<size_t>(rows));
    if (rows == 0) return;
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(latest_rows, {rows, Yams1v1::kTensorSize},
                                  torch::kFloat32);
    if (input_width < Yams1v1::kTensorSize) {
        input = input.slice(1, 0, input_width).contiguous();
    }
    auto output = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    const float* ptr = output.data_ptr<float>();
    for (int i = 0; i < rows; ++i) output_values[static_cast<size_t>(i)] = ptr[i];
}

// ---------------------------------------------------------------------------
// Game generation.
//
// The tensor pass dominates: generate_tensor_batch is ~81% of self-play CPU,
// and it used to run one game at a time inside a cohort while the GPU sat
// idle between forwards. Cohorts are independent, so each worker takes whole
// cohorts and does its own batched forward. Output is unaffected by the thread
// count: a game's dice come from an RNG seeded off its global game_id, and
// results are written by index rather than appended.
//
// This matters most for the shallow-K augmentation runs, where solving is
// nearly free and generation is the entire cost.
// ---------------------------------------------------------------------------
std::vector<CompletedGame> generate_games(const Options& opt, ProYamsNet& model,
                                          torch::Device device,
                                          const PrecomputedTables& tables) {
    const int cohorts = (opt.games + opt.batch_games - 1) / opt.batch_games;
    const int threads = std::max(1, std::min(opt.game_threads, cohorts));
    std::vector<CompletedGame> completed(static_cast<size_t>(opt.games));

    std::atomic<int> next_cohort{0};
    std::atomic<int> games_done{0};
    std::atomic<bool> failed{false};
    std::mutex report_mutex;
    std::exception_ptr worker_error;

    auto worker = [&]() {
        SolverConfig greedy;
        // Grown on demand rather than sized for kMaxAfterstateRequests per
        // game: the worst case is 512 rows per game but the typical turn emits
        // a few dozen, so the fixed allocation was ~260 MB per worker of which
        // ~6% was ever touched.
        std::vector<float> pooled;
        std::vector<int> offsets(static_cast<size_t>(opt.batch_games));
        std::vector<int> rows(static_cast<size_t>(opt.batch_games));
        std::vector<int> placing(static_cast<size_t>(opt.batch_games));
        std::vector<double> values;
        std::vector<std::unique_ptr<GameSlot>> slots;

        try {
            for (int cohort = next_cohort.fetch_add(1);
                 cohort < cohorts && !failed.load();
                 cohort = next_cohort.fetch_add(1)) {
                const int cohort_begin = cohort * opt.batch_games;
                const int cohort_size =
                    std::min(opt.batch_games, opt.games - cohort_begin);

                slots.clear();
                slots.reserve(static_cast<size_t>(cohort_size));
                for (int i = 0; i < cohort_size; ++i) {
                    const size_t local_index = static_cast<size_t>(cohort_begin + i);
                    const uint64_t game_id = global_game_id(opt.batch_id, local_index);
                    auto slot = std::make_unique<GameSlot>(
                        game_id, local_index, game_rng_seed(opt.seed, game_id));
                    init_game<Yams1v1>(slot->state, slot->ctx, slot->rng);
                    slot->afterstates.reserve(Yams1v1::kTotalCells);
                    slots.push_back(std::move(slot));
                }

                while (true) {
                    int total_rows = 0;
                    int active = 0;
                    for (int i = 0; i < cohort_size; ++i) {
                        GameSlot& slot = *slots[static_cast<size_t>(i)];
                        if (is_terminal<Yams1v1>(slot.state.board)) {
                            rows[static_cast<size_t>(i)] = 0;
                            continue;
                        }
                        ++active;
                        offsets[static_cast<size_t>(i)] = total_rows;
                        placing[static_cast<size_t>(i)] = slot.state.board.current_player;
                        // Reserve the worst case for this one game before the
                        // call, so the pointer handed to it stays valid.
                        const size_t needed =
                            static_cast<size_t>(total_rows + kMaxAfterstateRequests) *
                            Yams1v1::kTensorSize;
                        if (pooled.size() < needed) pooled.resize(needed);
                        const int count = versioned_turn_prepare<Yams1v1>(
                            slot.state, slot.ctx, tables, slot.buffers,
                            pooled.data() + static_cast<size_t>(total_rows) *
                                                Yams1v1::kTensorSize);
                        rows[static_cast<size_t>(i)] = count;
                        total_rows += count;
                    }
                    if (active == 0) break;

                    run_model(model, device, pooled.data(), total_rows,
                              model.config().input_size, values);
                    for (int i = 0; i < cohort_size; ++i) {
                        GameSlot& slot = *slots[static_cast<size_t>(i)];
                        if (is_terminal<Yams1v1>(slot.state.board)) continue;
                        const int count = rows[static_cast<size_t>(i)];
                        const int offset = offsets[static_cast<size_t>(i)];
                        for (int j = 0; j < count; ++j) {
                            slot.buffers.evs[j] =
                                values[static_cast<size_t>(offset + j)];
                        }
                        versioned_turn_finish<Yams1v1>(slot.state, slot.ctx, tables,
                                                        slot.buffers, greedy, slot.rng);
                        const uint16_t horizon = static_cast<uint16_t>(
                            Yams1v1::kTotalCells - slot.state.board.cells_filled);
                        slot.afterstates.push_back(
                            {slot.state.board,
                             static_cast<int8_t>(placing[static_cast<size_t>(i)]),
                             horizon,
                             root_id(slot.game_id, horizon)});
                    }
                }

                for (auto& slot : slots) {
                    if (slot->afterstates.size() !=
                        static_cast<size_t>(Yams1v1::kTotalCells)) {
                        throw std::runtime_error(
                            "generated game did not contain 156 placements");
                    }
                    CompletedGame game;
                    game.game_id = slot->game_id;
                    game.local_index = slot->local_index;
                    game.split = split_for_game(opt.split_seed, slot->game_id);
                    game.afterstates = std::move(slot->afterstates);
                    completed[game.local_index] = std::move(game);
                }
                const int done = games_done.fetch_add(cohort_size) + cohort_size;
                std::lock_guard<std::mutex> guard(report_mutex);
                std::cout << "Generated " << done << "/" << opt.games
                          << " representative games\r" << std::flush;
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(report_mutex);
            if (!worker_error) worker_error = std::current_exception();
            failed.store(true);
        }
    };

    if (threads == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (std::thread& thread : pool) thread.join();
    }
    if (worker_error) std::rethrow_exception(worker_error);
    std::cout << "\n";
    return completed;
}

std::vector<CorpusRecord> make_preservation_records(
    const Options& opt, const std::vector<CompletedGame>& games,
    ProYamsNet& model, torch::Device device, const PrecomputedTables& tables) {
    std::vector<CorpusRecord> records;
    records.reserve(static_cast<size_t>(opt.games * opt.preservation_per_game));
    for (const CompletedGame& game : games) {
        std::vector<const ActualAfterstate*> candidates;
        for (const ActualAfterstate& state : game.afterstates) {
            if (state.horizon > opt.max_horizon) candidates.push_back(&state);
        }
        std::mt19937_64 rng(opt.split_seed ^ game.game_id ^ UINT64_C(0x50e5e7e));
        std::shuffle(candidates.begin(), candidates.end(), rng);
        const size_t take = std::min(candidates.size(),
                                     static_cast<size_t>(opt.preservation_per_game));
        for (size_t i = 0; i < take; ++i) {
            CorpusRecord record;
            record.board = candidates[i]->board;
            record.perspective_player = candidates[i]->perspective_player;
            record.horizon = candidates[i]->horizon;
            record.target_kind = TargetKind::kPreserveBaseline;
            record.origin_game_id = game.game_id;
            record.root_id = candidates[i]->root_id;
            record.origin_kind = OriginKind::kPreservation;
            record.split = game.split;
            records.push_back(record);
        }
    }

    std::vector<float> latest(
        static_cast<size_t>(opt.inference_batch) * Yams1v1::kTensorSize);
    for (size_t begin = 0; begin < records.size(); begin += opt.inference_batch) {
        const int count = static_cast<int>(
            std::min<size_t>(opt.inference_batch, records.size() - begin));
        for (int i = 0; i < count; ++i) {
            const CorpusRecord& record = records[begin + static_cast<size_t>(i)];
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(record.board, ctx);
            generate_tensor<Yams1v1>(
                record.board, ctx, record.perspective_player, tables,
                latest.data() + static_cast<size_t>(i) * Yams1v1::kTensorSize);
        }
        std::vector<double> values;
        run_model(model, device, latest.data(), count, model.config().input_size,
                  values);
        for (int i = 0; i < count; ++i) {
            records[begin + static_cast<size_t>(i)].target =
                values[static_cast<size_t>(i)];
        }
    }
    return records;
}

void verify_request_group(const ActualAfterstate& root,
                          const ExactLiveEvaluation& evaluation,
                          const PrecomputedTables& tables) {
    std::set<std::tuple<int, int, int>> actual;
    for (const ExactRequestValue& value : evaluation.immediate_requests) {
        const auto key = std::make_tuple(
            static_cast<int>(value.request.placement.column),
            static_cast<int>(value.request.placement.row),
            static_cast<int>(value.request.score));
        if (!actual.insert(key).second) {
            throw std::runtime_error("exact solver emitted a duplicate immediate request");
        }
    }
    if (actual.empty()) throw std::runtime_error("exact request group is empty");

    GameState state{};
    state.board = root.board;
    state.rolls_left = 2;
    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(root.board, ctx);
    SolverBuffers buffers{};
    solver_get_requests<Yams1v1>(state, ctx, tables, buffers);
    std::set<std::tuple<int, int, int>> expected;
    for (int i = 0; i < buffers.request_count; ++i) {
        const AfterstateRequest& request = buffers.requests[i];
        expected.emplace(static_cast<int>(request.placement.column),
                         static_cast<int>(request.placement.row),
                         static_cast<int>(request.score));
    }
    if (actual != expected || actual.size() !=
                                  static_cast<size_t>(buffers.request_count)) {
        throw std::runtime_error(
            "exact request group differs from independent solver enumeration");
    }
}

void verify_tensor_group(const ActualAfterstate& root,
                         const ExactLiveEvaluation& evaluation,
                         const PrecomputedTables& tables, int input_width) {
    GameContext live_ctx;
    rebuild_context_from_board<Yams1v1>(root.board, live_ctx);
    std::vector<AfterstateRequest> requests;
    requests.reserve(evaluation.immediate_requests.size());
    for (const ExactRequestValue& value : evaluation.immediate_requests) {
        requests.push_back(value.request);
    }
    std::vector<float> request_tensors(
        requests.size() * static_cast<size_t>(Yams1v1::kTensorSize));
    generate_tensor_batch<Yams1v1>(root.board, live_ctx,
                                    root.board.current_player, requests.data(),
                                    static_cast<int>(requests.size()), tables,
                                    request_tensors.data());
    std::array<float, Yams1v1::kTensorSize> stored{};
    for (size_t i = 0; i < evaluation.immediate_requests.size(); ++i) {
        const ExactRequestValue& value = evaluation.immediate_requests[i];
        GameContext ctx;
        rebuild_context_from_board<Yams1v1>(value.board, ctx);
        generate_tensor<Yams1v1>(value.board, ctx, value.perspective_player,
                                 tables, stored.data());
        const float* expected = request_tensors.data() +
                                i * static_cast<size_t>(Yams1v1::kTensorSize);
        for (int j = 0; j < input_width; ++j) {
            if (stored[static_cast<size_t>(j)] != expected[j]) {
                throw std::runtime_error("stored/request tensor prefix mismatch");
            }
        }
    }
}

std::vector<ExactTaskResult> solve_exact_tasks(
    const Options& opt, const std::vector<CompletedGame>& games,
    const PrecomputedTables& tables, int input_width) {
    std::vector<ExactTask> tasks;
    for (size_t game_index = 0; game_index < games.size(); ++game_index) {
        for (const ActualAfterstate& root : games[game_index].afterstates) {
            // Root h yields its own D_h label plus D_(h-1) counterfactuals. The
            // label is a duplicate of a counterfactual from root h+1 for every
            // h below the frontier, and the counterfactuals are discarded when
            // h-1 falls below --min-horizon. A root that satisfies neither is
            // pure waste, which is exactly the shallowest one.
            const bool yields_counterfactuals =
                root.horizon - 1 >= opt.min_horizon;
            const bool yields_frontier_label = root.horizon == opt.max_horizon;
            if (root.horizon >= 1 && root.horizon <= opt.max_horizon &&
                (yields_counterfactuals || yields_frontier_label)) {
                tasks.push_back({game_index, root});
            }
        }
    }
    std::vector<ExactTaskResult> results(tasks.size());
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::atomic<size_t> aborted_roots{0};
    std::exception_ptr worker_error;
    std::mutex worker_error_mutex;
    const int workers = std::min<int>(opt.solver_threads,
                                      static_cast<int>(std::max<size_t>(1, tasks.size())));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));
    for (int worker = 0; worker < workers; ++worker) {
        threads.emplace_back([&]() {
            ExactEndgameSolver solver(opt.max_horizon, tables);
            solver.set_abort_flag(&g_abort);
            try {
                while (!failed.load(std::memory_order_relaxed)) {
                    if (g_abort.load(std::memory_order_relaxed)) break;
                    const size_t task_index = next.fetch_add(1);
                    if (task_index >= tasks.size()) break;
                    const ExactTask& task = tasks[task_index];
                    const CompletedGame& game = games[task.game_index];
                    ExactLiveEvaluation evaluation;
                    try {
                        evaluation = solver.evaluate_live_pre_roll(task.root.board);
                    } catch (const ExactSolveAborted&) {
                        // Abandon this root only. Everything already in
                        // `results` is complete and will still be written.
                        aborted_roots.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                    verify_request_group(task.root, evaluation, tables);
                if (task_index < static_cast<size_t>(opt.tensor_check_roots)) {
                    verify_tensor_group(task.root, evaluation, tables, input_width);
                }

                ExactTaskResult result;
                result.stats = solver.stats();
                result.immediate_count = evaluation.immediate_requests.size();
                result.records.reserve(evaluation.immediate_requests.size() + 1);

                CorpusRecord root_record;
                root_record.board = task.root.board;
                root_record.perspective_player = task.root.perspective_player;
                root_record.horizon = task.root.horizon;
                root_record.target =
                    task.root.perspective_player == task.root.board.current_player
                        ? evaluation.pre_roll_value
                        : 1.0 - evaluation.pre_roll_value;
                root_record.target_kind = TargetKind::kExact;
                root_record.origin_game_id = game.game_id;
                root_record.root_id = task.root.root_id;
                root_record.origin_kind = OriginKind::kOnPolicyRoot;
                root_record.split = game.split;
                result.records.push_back(root_record);

                for (const ExactRequestValue& exact : evaluation.immediate_requests) {
                    // D_0 (and any shell below --min-horizon) is skipped: a
                    // terminal afterstate's value is pure arithmetic on a full
                    // sheet, and ordinary self-play already emits exactly one
                    // perfectly-labelled example of it per game.
                    if (Yams1v1::kTotalCells - exact.board.cells_filled <
                        opt.min_horizon) {
                        continue;
                    }
                    CorpusRecord record;
                    record.board = exact.board;
                    record.perspective_player = exact.perspective_player;
                    record.horizon = static_cast<uint16_t>(
                        Yams1v1::kTotalCells - exact.board.cells_filled);
                    record.target = exact.value;
                    record.target_kind = TargetKind::kExact;
                    record.origin_game_id = game.game_id;
                    record.root_id = task.root.root_id;
                    record.origin_kind = OriginKind::kImmediateCounterfactual;
                    record.has_request = true;
                    record.request_column = exact.request.placement.column;
                    record.request_row = exact.request.placement.row;
                    record.request_score = exact.request.score;
                    record.split = game.split;
                    result.records.push_back(record);
                }
                    results[task_index] = std::move(result);
                }
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lock(worker_error_mutex);
                if (!worker_error) worker_error = std::current_exception();
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    if (worker_error) std::rethrow_exception(worker_error);
    if (aborted_roots.load() > 0) {
        std::cout << "\nABORTED: abandoned " << aborted_roots.load()
                  << " in-flight root(s); writing everything already solved\n"
                  << std::flush;
    }
    return results;
}

void sort_records(std::vector<CorpusRecord>& records) {
    std::sort(records.begin(), records.end(), [](const CorpusRecord& a,
                                                  const CorpusRecord& b) {
        return std::tie(a.origin_game_id, a.root_id, a.origin_kind,
                        a.request_column, a.request_row, a.request_score,
                        a.horizon) <
               std::tie(b.origin_game_id, b.root_id, b.origin_kind,
                        b.request_column, b.request_row, b.request_score,
                        b.horizon);
    });
}

Json count_records(const std::vector<CorpusRecord>& records, int max_horizon) {
    Json counts;
    counts["total"] = records.size();
    counts["by_horizon"] = Json::object();
    counts["by_origin"] = Json::object();
    for (int h = 0; h <= max_horizon; ++h) {
        counts["by_horizon"][std::to_string(h)] = 0;
    }
    for (const CorpusRecord& record : records) {
        const std::string horizon = std::to_string(record.horizon);
        if (!counts["by_horizon"].contains(horizon)) counts["by_horizon"][horizon] = 0;
        counts["by_horizon"][horizon] = counts["by_horizon"][horizon].get<uint64_t>() + 1;
        const std::string origin = endgame::to_string(record.origin_kind);
        if (!counts["by_origin"].contains(origin)) counts["by_origin"][origin] = 0;
        counts["by_origin"][origin] = counts["by_origin"][origin].get<uint64_t>() + 1;
    }
    return counts;
}

Json exact_target_summary(const std::vector<CorpusRecord>& records) {
    uint64_t count = 0;
    uint64_t draws = 0;
    double sum = 0.0;
    Json histogram = Json::array();
    for (int i = 0; i < 10; ++i) histogram.push_back(0);
    for (const CorpusRecord& record : records) {
        if (record.target_kind != TargetKind::kExact) continue;
        ++count;
        sum += record.target;
        if (record.target == 0.5) ++draws;
        const int bucket = std::min(9, static_cast<int>(record.target * 10.0));
        histogram[static_cast<size_t>(bucket)] =
            histogram[static_cast<size_t>(bucket)].get<uint64_t>() + 1;
    }
    return Json{{"count", count},
                {"mean", count == 0 ? 0.0 : sum / static_cast<double>(count)},
                {"draw_count", draws},
                {"decile_histogram", std::move(histogram)}};
}

// How much of each exact shell is already settled before any search happens.
// "decided" is the pruning bound's verdict; "saturated" is a target of exactly
// 0 or 1, which is the weaker observable the trainer actually sees. Decided
// implies saturated, so the gap between them is the share the bound misses.
// D_0 records are terminal and therefore trivially both.
Json decided_summary(const std::vector<CorpusRecord>& records) {
    struct ShellCounts {
        uint64_t total = 0;
        uint64_t decided = 0;
        uint64_t saturated = 0;
    };
    std::map<uint16_t, ShellCounts> by_horizon;
    for (const CorpusRecord& record : records) {
        if (record.target_kind != TargetKind::kExact) continue;
        ShellCounts& counts = by_horizon[record.horizon];
        ++counts.total;
        if (record.horizon == 0 ||
            endgame_decided_bound<Yams1v1>(record.board) !=
                EndgameDecision::kUndecided) {
            ++counts.decided;
        }
        // Tolerance, not equality: the dice transition probabilities sum to
        // 1 - 2.554e-15, so a forced win reaches the root as 0.99999999999999744
        // rather than 1.0 whenever the root itself was not short-circuited.
        constexpr double kSaturated = 1e-9;
        if (record.target <= kSaturated || record.target >= 1.0 - kSaturated) {
            ++counts.saturated;
        }
    }

    Json result = Json::object();
    for (const auto& [horizon, counts] : by_horizon) {
        const double denominator = static_cast<double>(counts.total);
        result[std::to_string(horizon)] =
            Json{{"records", counts.total},
                 {"decided", counts.decided},
                 {"saturated_target", counts.saturated},
                 {"decided_fraction", counts.decided / denominator},
                 {"saturated_fraction", counts.saturated / denominator}};
    }
    return result;
}

Json balance_json(const std::vector<endgame::ShellBalance>& balance) {
    Json result = Json::object();
    for (const endgame::ShellBalance& shell : balance) {
        const size_t kept = shell.undecided + shell.decided_kept;
        result[std::to_string(shell.horizon)] =
            Json{{"undecided", shell.undecided},
                 {"decided_before", shell.decided_before},
                 {"decided_kept", shell.decided_kept},
                 {"decided_dropped", shell.decided_before - shell.decided_kept},
                 {"achieved_undecided_fraction",
                  kept == 0 ? 0.0
                            : static_cast<double>(shell.undecided) /
                                  static_cast<double>(kept)}};
    }
    return result;
}

Json validate_benchmark_report(const Options& opt,
                               const std::string& checkpoint_hash,
                               const std::string& config_hash) {
    Json benchmark = endgame_tool::load_json(opt.benchmark_report);
    if (benchmark.value("schema_version", 0) != 1 ||
        benchmark.value("tool", "") != "endgame_exact_bench") {
        throw std::runtime_error("invalid endgame benchmark report");
    }
    if (benchmark.at("checkpoint_hash").at("algorithm") != "fnv1a64" ||
        benchmark.at("checkpoint_hash").at("value") != checkpoint_hash ||
        benchmark.at("baseline_config_hash").at("algorithm") != "fnv1a64" ||
        benchmark.at("baseline_config_hash").at("value") != config_hash ||
        benchmark.at("lucky_yams").get<bool>() != opt.lucky_yams) {
        throw std::runtime_error(
            "benchmark checkpoint, config, or rules differ from generation inputs");
    }
    bool selected_depth_validated = false;
    for (const Json& depth : benchmark.at("depths")) {
        if (depth.at("live_depth").get<int>() == opt.max_horizon &&
            depth.at("roots_solved").get<int>() ==
                benchmark.at("roots_per_depth").get<int>() &&
            !depth.at("budget_exceeded").get<bool>()) {
            selected_depth_validated = true;
            break;
        }
    }
    if (!selected_depth_validated) {
        throw std::runtime_error(
            "selected --max-horizon was not fully validated by the benchmark");
    }
    return benchmark;
}

Json validate_experiment_spec(const Options& opt) {
    Json spec = endgame_tool::load_json(opt.experiment_spec);
    if (spec.value("schema_version", 0) != 1 ||
        spec.value("experiment_id", "").empty() ||
        !spec.contains("training") || !spec.at("training").is_object()) {
        throw std::runtime_error("invalid endgame experiment preflight spec");
    }
    const Json& training = spec.at("training");
    constexpr std::array<const char*, 11> required = {
        "min_horizon", "max_horizon", "steps_per_stage", "batch_size",
        "learning_rate", "eval_every", "eval_chunk", "eval_cap_per_pool",
        "tensor_threads", "max_preservation_p95", "max_record_repeat"};
    for (const char* field : required) {
        if (!training.contains(field)) {
            throw std::runtime_error(
                std::string("experiment spec is missing training.") + field);
        }
    }
    if (!training.contains("seed") ||
        training.at("min_horizon").get<int>() != opt.min_horizon ||
        training.at("max_horizon").get<int>() != opt.max_horizon ||
        training.at("steps_per_stage").get<int>() <= 0 ||
        training.at("batch_size").get<int>() < 4 ||
        training.at("learning_rate").get<double>() <= 0.0 ||
        training.at("eval_every").get<int>() <= 0 ||
        training.at("eval_chunk").get<int>() <= 0 ||
        training.at("eval_cap_per_pool").get<int>() < 0 ||
        training.at("tensor_threads").get<int>() <= 0 ||
        training.at("max_preservation_p95").get<double>() < 0.0 ||
        training.at("max_preservation_p95").get<double>() > 1.0 ||
        training.at("max_record_repeat").get<double>() < 1.0) {
        throw std::runtime_error(
            "experiment spec contains invalid or inconsistent training arguments");
    }
    (void)training.at("seed").get<uint64_t>();
    return spec;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        // A single pathological depth-8 root can hold a whole batch hostage for
        // hours. SIGTERM/SIGINT now abandon that root and write the pool with
        // everything already solved, instead of the run being all-or-nothing.
        std::signal(SIGTERM, request_abort);
        std::signal(SIGINT, request_abort);
        require_full_dp_tables();
        const bool pool_mode = !opt.pool_out.empty();
        const Json experiment_spec =
            pool_mode ? Json::object() : validate_experiment_spec(opt);
        const std::string experiment_spec_hash =
            pool_mode ? std::string{}
                      : endgame_tool::file_hash(opt.experiment_spec);
        const Json source_git = endgame_tool::git_identity();
        const std::filesystem::path output_dir(pool_mode ? opt.pool_out : opt.out);
        require_new_output_dir(output_dir);

        const std::string checkpoint_hash =
            endgame_tool::file_hash(opt.checkpoint + ".model");
        const std::string baseline_config_hash =
            endgame_tool::file_hash(opt.baseline_config);
        const Json benchmark_report = validate_benchmark_report(
            opt, checkpoint_hash, baseline_config_hash);

        ModelConfig checkpoint_cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            checkpoint_cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config)
                    .output_activation;
        }
        const endgame_tool::BaselineContract baseline_contract =
            endgame_tool::validate_baseline_contract(opt.baseline_config,
                                                      checkpoint_cfg);
        if (baseline_contract.lucky_yams &&
            *baseline_contract.lucky_yams != opt.lucky_yams) {
            throw std::runtime_error(
                "requested Lucky Yams rule differs from the baseline YAML");
        }
        if (checkpoint_cfg.input_size <= 0 ||
            checkpoint_cfg.input_size > Yams1v1::kTensorSize) {
            throw std::runtime_error("checkpoint input width is incompatible with Yams1v1");
        }
        const torch::Device device = get_device();
        ModelTrainer loader(checkpoint_cfg, device);
        loader.load_weights(opt.checkpoint);
        ProYamsNet& model = loader.model_mut();
        model.eval();

        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        const std::filesystem::path out = output_dir;
        const std::filesystem::path preflight_path =
            out / "preflight_manifest.json";
        const std::string experiment_id =
            pool_mode ? ("pool-batch-" + std::to_string(opt.batch_id))
                      : experiment_spec.at("experiment_id").get<std::string>();
        Json preflight;
        preflight["schema_version"] = endgame_tool::kManifestSchemaVersion;
        preflight["tool"] = pool_mode ? "endgame_exact_gen_pool_preflight"
                                      : "endgame_exact_gen_preflight";
        preflight["experiment_id"] = experiment_id;
        preflight["git"] = source_git;
        preflight["game_variant"] = 1;
        preflight["baseline"] = Json{
            {"checkpoint_stem", std::filesystem::absolute(opt.checkpoint).string()},
            {"checkpoint_hash", Json{{"algorithm", "fnv1a64"},
                                      {"value", checkpoint_hash}}},
            {"config_path", std::filesystem::absolute(opt.baseline_config).string()},
            {"config_hash", Json{{"algorithm", "fnv1a64"},
                                  {"value", baseline_config_hash}}},
            {"game_variant", checkpoint_cfg.game_variant},
            {"tensor_version", checkpoint_cfg.tensor_version},
            {"input_width", checkpoint_cfg.input_size},
            {"architecture", checkpoint_cfg.architecture},
            {"hidden_layers", checkpoint_cfg.hidden_layers},
            {"hidden_width", checkpoint_cfg.hidden_width},
            {"output_activation", checkpoint_cfg.output_activation},
            {"loss_function", baseline_contract.loss_function}};
        preflight["rules"] = Json{{"lucky_yams", opt.lucky_yams},
                                   {"scoring_format_version",
                                    endgame::kScoringFormatVersion}};
        preflight["benchmark"] = Json{
            {"report_path", std::filesystem::absolute(opt.benchmark_report).string()},
            {"report_hash", Json{{"algorithm", "fnv1a64"},
                                   {"value", endgame_tool::file_hash(opt.benchmark_report)}}},
            {"selected_max_exact_horizon", opt.max_horizon}};
        preflight["shells"] = Json{{"min_exact_horizon", opt.min_horizon},
                                    {"max_exact_horizon", opt.max_horizon},
                                    {"undecided_fraction_target",
                                     opt.undecided_fraction},
                                    {"deduplicated", opt.deduplicate},
                                    {"raw_pool", pool_mode}};
        preflight["generator"] = Json{
            {"games", opt.games},
            {"batch_games", opt.batch_games},
            {"inference_batch", opt.inference_batch},
            {"solver_threads", opt.solver_threads},
            {"game_threads", opt.game_threads},
            {"preservation_per_game", opt.preservation_per_game},
            {"tensor_check_roots", opt.tensor_check_roots},
            {"game_generation_seed", opt.seed},
            {"split_seed", opt.split_seed},
            {"batch_id", opt.batch_id},
            {"game_seed_scheme", kGameSeedScheme},
            {"device", device.is_cuda() ? "cuda" : "cpu"},
            {"libtorch_version", TORCH_VERSION},
            {"torch_intraop_threads", torch::get_num_threads()},
            {"torch_interop_threads", torch::get_num_interop_threads()}};
        if (!pool_mode) {
            preflight["planned_training"] = experiment_spec.at("training");
            preflight["experiment_spec"] = Json{
                {"path", std::filesystem::absolute(opt.experiment_spec).string()},
                {"hash", Json{{"algorithm", "fnv1a64"},
                               {"value", experiment_spec_hash}}},
                {"raw", experiment_spec}};
        }
        endgame_tool::write_json_atomic(preflight_path, preflight);
        const std::string preflight_hash =
            endgame_tool::file_hash(preflight_path);

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        const auto started = std::chrono::steady_clock::now();
        std::vector<CompletedGame> games =
            generate_games(opt, model, device, tables);
        std::vector<CorpusRecord> preservation =
            make_preservation_records(opt, games, model, device, tables);
        std::vector<ExactTaskResult> exact =
            solve_exact_tasks(opt, games, tables, checkpoint_cfg.input_size);

        std::vector<std::vector<CorpusRecord>> records_by_game(games.size());
        for (ExactTaskResult& result : exact) {
            if (result.records.empty()) continue;
            const uint64_t game_id = result.records.front().origin_game_id;
            auto& target = records_by_game.at(local_index_of(game_id));
            target.insert(target.end(),
                          std::make_move_iterator(result.records.begin()),
                          std::make_move_iterator(result.records.end()));
        }
        for (CorpusRecord& record : preservation) {
            records_by_game.at(local_index_of(record.origin_game_id))
                .push_back(std::move(record));
        }

        CorpusShardMetadata metadata;
        metadata.lucky_yams = opt.lucky_yams;
        metadata.max_exact_horizon = static_cast<uint16_t>(opt.max_horizon);

        ExactSolveStats solve_totals{};
        uint64_t solve_immediate_records = 0;
        for (const ExactTaskResult& result : exact) {
            solve_totals.live_nodes += result.stats.live_nodes;
            solve_totals.request_afterstates += result.stats.request_afterstates;
            solve_totals.terminal_nodes += result.stats.terminal_nodes;
            solve_totals.elapsed_seconds += result.stats.elapsed_seconds;
            solve_immediate_records += result.immediate_count;
        }

        if (pool_mode) {
            // A pool keeps every record exactly as solved: both splits, every
            // shell down to D_0, decided and undecided alike, duplicates
            // intact. Shaping it is prep's job and costs seconds; re-solving
            // it costs core-hours.
            std::vector<CorpusRecord> pool_records;
            for (auto& game_records : records_by_game) {
                pool_records.insert(pool_records.end(),
                                    std::make_move_iterator(game_records.begin()),
                                    std::make_move_iterator(game_records.end()));
            }
            if (pool_records.empty()) {
                throw std::runtime_error("pool batch produced no records");
            }
            sort_records(pool_records);
            const std::filesystem::path pool_path = out / "pool_000.exactdb";
            endgame::write_corpus_shard(pool_path.string(), metadata, pool_records);
            const double pool_wall_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();

            if (endgame_tool::file_hash(opt.checkpoint + ".model") != checkpoint_hash ||
                endgame_tool::file_hash(opt.baseline_config) != baseline_config_hash) {
                throw std::runtime_error(
                    "baseline checkpoint or YAML changed during pool generation");
            }
            Json pool_manifest;
            pool_manifest["schema_version"] = endgame_tool::kManifestSchemaVersion;
            pool_manifest["tool"] = "endgame_exact_gen_pool";
            pool_manifest["pool_schema_version"] = endgame_tool::kPoolSchemaVersion;
            pool_manifest["experiment_id"] = experiment_id;
            pool_manifest["git"] = source_git;
            pool_manifest["game_variant"] = 1;
            pool_manifest["baseline"] = preflight.at("baseline");
            pool_manifest["rules"] = preflight.at("rules");
            pool_manifest["benchmark"] = preflight.at("benchmark");
            pool_manifest["seeds"] = Json{{"game_generation", opt.seed},
                                           {"split", opt.split_seed}};
            pool_manifest["batch"] = Json{
                {"batch_id", opt.batch_id},
                {"games", opt.games},
                {"first_game_id", global_game_id(opt.batch_id, 0)},
                {"game_seed_scheme", kGameSeedScheme},
                {"min_exact_horizon", opt.min_horizon},
                {"max_exact_horizon", opt.max_horizon},
                {"preservation_per_game", opt.preservation_per_game}};
            pool_manifest["generator"] = preflight.at("generator");
            pool_manifest["generator"]["wall_seconds"] = pool_wall_seconds;
            pool_manifest["pool"] = Json{
                {"schema_version", endgame::kCorpusSchemaVersion},
                {"hash_algorithm", "fnv1a64"},
                {"shards", Json::array({Json{
                     {"path", pool_path.filename().string()},
                     {"records", pool_records.size()},
                     {"bytes", std::filesystem::file_size(pool_path)},
                     {"hash", endgame_tool::file_hash(pool_path)}}})},
                {"counts", count_records(pool_records, opt.max_horizon)},
                {"exact_targets", exact_target_summary(pool_records)},
                {"decided_by_horizon", decided_summary(pool_records)},
                {"record_hash", endgame_tool::hex_u64(
                     endgame::corpus_records_hash(pool_records, metadata))}};
            pool_manifest["solver"] = Json{
                {"maximum_live_depth", opt.max_horizon},
                {"roots_solved", exact.size()},
                {"immediate_request_records", solve_immediate_records},
                {"live_nodes", solve_totals.live_nodes},
                {"request_afterstates", solve_totals.request_afterstates},
                {"terminal_nodes", solve_totals.terminal_nodes},
                {"summed_worker_seconds", solve_totals.elapsed_seconds}};
            endgame_tool::write_json_atomic(out / "pool_manifest.json", pool_manifest);
            std::cout << "Wrote pool batch " << opt.batch_id << " with "
                      << pool_records.size() << " raw records to " << out << "\n"
                      << "Shape it with endgame_corpus_prep --pool " << out << "\n";
            return 0;
        }

        std::unordered_set<uint64_t> train_keys;
        for (size_t i = 0; i < games.size(); ++i) {
            if (games[i].split != CorpusSplit::kTrain) continue;
            for (const CorpusRecord& record : records_by_game[i]) {
                train_keys.insert(endgame::canonical_afterstate_hash(record, metadata));
            }
        }

        std::vector<uint64_t> dropped_validation_games;
        std::vector<CorpusRecord> train_records;
        std::vector<CorpusRecord> validation_records;
        for (size_t i = 0; i < games.size(); ++i) {
            auto& game_records = records_by_game[i];
            if (games[i].split == CorpusSplit::kTrain) {
                train_records.insert(train_records.end(),
                                     std::make_move_iterator(game_records.begin()),
                                     std::make_move_iterator(game_records.end()));
                continue;
            }
            bool overlaps = false;
            for (const CorpusRecord& record : game_records) {
                if (train_keys.contains(
                        endgame::canonical_afterstate_hash(record, metadata))) {
                    overlaps = true;
                    break;
                }
            }
            if (overlaps) {
                dropped_validation_games.push_back(games[i].game_id);
            } else {
                validation_records.insert(
                    validation_records.end(),
                    std::make_move_iterator(game_records.begin()),
                    std::make_move_iterator(game_records.end()));
            }
        }
        if (train_records.empty() || validation_records.empty()) {
            throw std::runtime_error(
                "train or validation corpus is empty; generate more games or change split seed");
        }
        sort_records(train_records);
        sort_records(validation_records);
        const size_t train_duplicates =
            opt.deduplicate ? endgame::corpus_deduplicate(train_records, metadata) : 0;
        const size_t validation_duplicates =
            opt.deduplicate ? endgame::corpus_deduplicate(validation_records, metadata) : 0;
        const std::vector<endgame::ShellBalance> train_balance =
            endgame::corpus_balance_decidedness(train_records,
                                                opt.undecided_fraction);
        const std::vector<endgame::ShellBalance> validation_balance =
            endgame::corpus_balance_decidedness(validation_records,
                                                opt.undecided_fraction);
        if (train_records.empty() || validation_records.empty()) {
            throw std::runtime_error(
                "decidedness balancing emptied a split; generate more games or "
                "lower --undecided-fraction");
        }

        const std::filesystem::path train_path = out / "train_000.exactdb";
        const std::filesystem::path valid_path = out / "valid_000.exactdb";
        endgame::write_corpus_shard(train_path.string(), metadata, train_records);
        endgame::write_corpus_shard(valid_path.string(), metadata, validation_records);

        const ExactSolveStats& totals = solve_totals;
        const uint64_t immediate_records = solve_immediate_records;
        const double wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();

        if (endgame_tool::file_hash(opt.checkpoint + ".model") != checkpoint_hash ||
            endgame_tool::file_hash(opt.baseline_config) != baseline_config_hash) {
            throw std::runtime_error(
                "baseline checkpoint or YAML changed during corpus generation");
        }
        Json manifest;
        manifest["schema_version"] = endgame_tool::kManifestSchemaVersion;
        manifest["tool"] = "endgame_exact_gen";
        manifest["experiment_id"] =
            experiment_spec.at("experiment_id").get<std::string>();
        manifest["git"] = source_git;
        manifest["game_variant"] = 1;
        manifest["baseline"] = Json{
            {"checkpoint_stem", std::filesystem::absolute(opt.checkpoint).string()},
            {"checkpoint_hash", Json{{"algorithm", "fnv1a64"},
                                      {"value", checkpoint_hash}}},
            {"config_path", std::filesystem::absolute(opt.baseline_config).string()},
            {"config_hash", Json{{"algorithm", "fnv1a64"},
                                  {"value", baseline_config_hash}}},
            {"game_variant", checkpoint_cfg.game_variant},
            {"tensor_version", checkpoint_cfg.tensor_version},
            {"input_width", checkpoint_cfg.input_size},
            {"architecture", checkpoint_cfg.architecture},
            {"hidden_layers", checkpoint_cfg.hidden_layers},
            {"hidden_width", checkpoint_cfg.hidden_width},
            {"output_activation", checkpoint_cfg.output_activation},
            {"loss_function", baseline_contract.loss_function}};
        manifest["rules"] = Json{{"lucky_yams", opt.lucky_yams},
                                  {"scoring_format_version",
                                   endgame::kScoringFormatVersion}};
        manifest["seeds"] = Json{{"game_generation", opt.seed},
                                  {"split", opt.split_seed},
                                  {"batch_id", opt.batch_id},
                                  {"game_seed_scheme", kGameSeedScheme}};
        manifest["generator"] = Json{
            {"games", opt.games},
            {"batch_games", opt.batch_games},
            {"inference_batch", opt.inference_batch},
            {"solver_threads", opt.solver_threads},
            {"game_threads", opt.game_threads},
            {"preservation_per_game", opt.preservation_per_game},
            {"tensor_check_roots", opt.tensor_check_roots},
            {"device", device.is_cuda() ? "cuda" : "cpu"},
            {"libtorch_version", TORCH_VERSION},
            {"torch_intraop_threads", torch::get_num_threads()},
            {"torch_interop_threads", torch::get_num_interop_threads()},
            {"wall_seconds", wall_seconds}};
        manifest["benchmark"] = Json{
            {"report_path", std::filesystem::absolute(opt.benchmark_report).string()},
            {"report_hash", Json{{"algorithm", "fnv1a64"},
                                   {"value", endgame_tool::file_hash(opt.benchmark_report)}}},
            {"selected_max_exact_horizon", opt.max_horizon},
            {"selection_rationale",
             "requested depth completed at least one representative root within its benchmark budget"},
            {"raw_report", benchmark_report}};
        manifest["experiment_spec"] = Json{
            {"path", std::filesystem::absolute(opt.experiment_spec).string()},
            {"hash", Json{{"algorithm", "fnv1a64"},
                           {"value", experiment_spec_hash}}},
            {"raw", experiment_spec}};
        manifest["planned_training"] = experiment_spec.at("training");
        manifest["preflight_manifest"] = Json{
            {"path", preflight_path.filename().string()},
            {"hash", Json{{"algorithm", "fnv1a64"},
                           {"value", preflight_hash}}}};
        manifest["corpus"] = Json{
            {"schema_version", endgame::kCorpusSchemaVersion},
            {"max_exact_horizon", opt.max_horizon},
            {"hash_algorithm", "fnv1a64"},
            {"train_shards", Json::array({Json{{"path", train_path.filename().string()},
                                                {"records", train_records.size()},
                                                {"hash", endgame_tool::file_hash(train_path)}}})},
            {"validation_shards", Json::array({Json{{"path", valid_path.filename().string()},
                                                     {"records", validation_records.size()},
                                                     {"hash", endgame_tool::file_hash(valid_path)}}})},
            {"train_counts", count_records(train_records, opt.max_horizon)},
            {"validation_counts", count_records(validation_records, opt.max_horizon)},
            {"train_exact_targets", exact_target_summary(train_records)},
            {"validation_exact_targets", exact_target_summary(validation_records)},
            {"min_exact_horizon", opt.min_horizon},
            {"undecided_fraction_target", opt.undecided_fraction},
            {"deduplicated", opt.deduplicate},
            {"train_duplicates_removed", train_duplicates},
            {"validation_duplicates_removed", validation_duplicates},
            {"train_decided_by_horizon", decided_summary(train_records)},
            {"validation_decided_by_horizon", decided_summary(validation_records)},
            {"train_shell_balance", balance_json(train_balance)},
            {"validation_shell_balance", balance_json(validation_balance)},
            {"train_shard_bytes", std::filesystem::file_size(train_path)},
            {"validation_shard_bytes", std::filesystem::file_size(valid_path)},
            {"train_record_hash", endgame_tool::hex_u64(
                 endgame::corpus_records_hash(train_records, metadata))},
            {"validation_record_hash", endgame_tool::hex_u64(
                 endgame::corpus_records_hash(validation_records, metadata))},
            {"dropped_validation_games", dropped_validation_games}};
        manifest["solver"] = Json{
            {"maximum_live_depth", opt.max_horizon},
            {"roots_solved", exact.size()},
            {"immediate_request_records", immediate_records},
            {"live_nodes", totals.live_nodes},
            {"request_afterstates", totals.request_afterstates},
            {"terminal_nodes", totals.terminal_nodes},
            {"summed_worker_seconds", totals.elapsed_seconds}};
        if (endgame_tool::file_hash(opt.experiment_spec) !=
                experiment_spec_hash ||
            endgame_tool::file_hash(preflight_path) != preflight_hash) {
            throw std::runtime_error(
                "experiment preflight identity changed during corpus generation");
        }
        endgame_tool::write_json_atomic(out / "manifest.json", manifest);

        std::cout << "Wrote " << train_records.size() << " train and "
                  << validation_records.size() << " validation records to "
                  << out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_exact_gen: " << error.what() << "\n";
        return 1;
    }
}
