// ---------------------------------------------------------------------------
// endgame_propagate — march exact endgame knowledge outward, one shell at a time.
//
// Doc 21 §3. Phase 1 fits V to exact V* on D_1..D_6, which is as deep as exact
// solving reaches. This carries that outward by fitted value iteration: for
// shell k, target every position with
//
//     y(s) = 1 - PreRollExpectimax(V_teacher, next turn after s)
//
// train V on it, advance to k+1. The solver at k already evaluates its children
// at k-1 with the network, so a network accurate at k-1 makes accurate targets
// at k -- that is the whole thesis, and endgame_backup_probe measured it holding
// at k=7 (16% better MAE than the net's own prediction, against exact truth).
//
// STRUCTURE. Rounds of fitted value iteration, not per-step bootstrapping. Each
// round freezes a teacher, computes targets for the whole position set in one
// pass, then trains against those fixed targets. Per-step targets from a live
// student would be ~20x more forward passes AND would put us in the deadly
// triad -- bootstrapped targets, function approximation, off-policy data -- where
// a slow divergence is very hard to tell from the plateau phase 1 spent a day
// chasing. Doc 19 asks for a frozen teacher for the same reason.
//
// VALIDATION. Exact V* exists only through k=7. Where the pool has exact records
// for a shell they are held out and reported as error against perfect play; past
// that the shell reports only what is available without ground truth. The one
// metric defined at every depth is how far the backup moves the target from the
// student's own prediction: if that shrinks toward zero as the march proceeds,
// propagation has attenuated and there is nothing left to carry.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <atomic>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "endgame/corpus.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::CorpusSplit;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string pool;
    std::string out;
    int shell_from = 7;
    int shell_to = 7;
    int rounds_per_shell = 3;
    int steps_per_round = 1500;
    int batch_size = 8192;
    int positions_per_shell = 400000;
    int retention_positions = 400000;
    // Exact records exist only for shells 1..7, so past the frontier nothing
    // would hold a shell in place once the march moves beyond it. Carry a
    // rolling buffer of recently-fitted shells, retained against the targets
    // they were trained on.
    int retention_window = 6;
    int retention_per_shell = 50000;
    // Past this shell, trade the mid-shell teacher refresh for coverage: one
    // round over N x the positions costs the same backup as N rounds over one
    // set, but repeats each position N times less. Worth it once the position
    // space explodes -- at h=50 a flat 120k cap samples 3.4% of what is
    // available and repeats each ~107 times.
    int deep_from = 0;
    int tensor_threads = std::max(1u, std::thread::hardware_concurrency());
    int backup_chunk = 512;
    double learning_rate = 1e-4;
    double retention_share = 0.35;
    uint64_t seed = 1701;
    bool lucky_yams = true;
    bool rule_choice_set = false;
    bool resume = false;
};

void usage() {
    std::cout
        << "endgame_propagate — fitted value iteration outward from the exact frontier\n\n"
        << "Required:\n"
        << "  --checkpoint STEM        starting student (fitted on shells below --shell-from)\n"
        << "  --pool DIR               pool supplying positions and retention records\n"
        << "  --out DIR                new output directory\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH   default checkpoint-dir/config.yaml\n"
        << "  --shell-from K           first shell to back up, default 7\n"
        << "  --shell-to K             last shell, default = --shell-from\n"
        << "  --rounds-per-shell N     teacher freezes per shell, default 3\n"
        << "  --steps-per-round N      training steps per round, default 1500\n"
        << "  --batch-size N           default 8192\n"
        << "  --learning-rate X        default 0.0001\n"
        << "  --retention-share X      batch fraction from shells below k, default 0.35\n"
        << "  --positions-per-shell N  cap on backed-up positions, default 400000\n"
        << "  --retention-positions N  cap on exact retention records, default 400000\n"
        << "  --retention-window N     shells of rolling backed-up retention, default 6\n"
        << "  --retention-per-shell N  positions retained per marched shell, default 50000\n"
        << "  --deep-from K            from shell K, use 1 round over rounds x positions\n"
        << "                           instead of rounds over positions; 0 = off\n"
        << "  --backup-chunk N         positions per backup forward batch, default 512\n"
        << "  --tensor-threads N       materialisation workers\n"
        << "  --seed N                 default 1701\n"
        << "  --resume                 continue from the deepest shell_<k> in --out\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    bool saw_shell_to = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--checkpoint") opt.checkpoint = next("--checkpoint");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--pool") opt.pool = next("--pool");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--shell-from") opt.shell_from = std::stoi(next("--shell-from"));
        else if (arg == "--shell-to") { opt.shell_to = std::stoi(next("--shell-to")); saw_shell_to = true; }
        else if (arg == "--rounds-per-shell") opt.rounds_per_shell = std::stoi(next("--rounds-per-shell"));
        else if (arg == "--steps-per-round") opt.steps_per_round = std::stoi(next("--steps-per-round"));
        else if (arg == "--batch-size") opt.batch_size = std::stoi(next("--batch-size"));
        else if (arg == "--learning-rate") opt.learning_rate = std::stod(next("--learning-rate"));
        else if (arg == "--retention-share") opt.retention_share = std::stod(next("--retention-share"));
        else if (arg == "--positions-per-shell") opt.positions_per_shell = std::stoi(next("--positions-per-shell"));
        else if (arg == "--retention-positions") opt.retention_positions = std::stoi(next("--retention-positions"));
        else if (arg == "--retention-window") opt.retention_window = std::stoi(next("--retention-window"));
        else if (arg == "--retention-per-shell") opt.retention_per_shell = std::stoi(next("--retention-per-shell"));
        else if (arg == "--deep-from") opt.deep_from = std::stoi(next("--deep-from"));
        else if (arg == "--backup-chunk") opt.backup_chunk = std::stoi(next("--backup-chunk"));
        else if (arg == "--tensor-threads") opt.tensor_threads = std::stoi(next("--tensor-threads"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--resume") opt.resume = true;
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (!saw_shell_to) opt.shell_to = opt.shell_from;
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.pool.empty() || opt.out.empty() || !opt.rule_choice_set) {
        throw std::runtime_error(
            "--checkpoint, --pool, --out and an explicit Lucky Yams rule are required");
    }
    if (opt.shell_from < 1 || opt.shell_to < opt.shell_from ||
        opt.shell_to >= Yams1v1::kTotalCells || opt.rounds_per_shell < 1 ||
        opt.steps_per_round < 1 || opt.batch_size < 4 || opt.learning_rate <= 0.0 ||
        opt.retention_share < 0.0 || opt.retention_share >= 1.0 ||
        opt.positions_per_shell < 1 || opt.backup_chunk < 1 || opt.tensor_threads < 1) {
        throw std::runtime_error("propagate arguments are out of range");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

/// A position to be backed up, plus its exact value when one is known. Exact
/// values are never trained on here — they are the held-out yardstick for the
/// shells where the solver could still reach.
struct Position {
    BoardState board{};
    int8_t perspective_player = 0;
    bool has_exact = false;
    double exact = 0.0;
};

/// Deterministic stride, so a capped set is a spread of the pool rather than
/// its first N records.
template <typename T>
void cap_in_place(std::vector<T>& items, size_t cap) {
    if (cap == 0 || items.size() <= cap) return;
    std::vector<T> out;
    out.reserve(cap);
    for (size_t i = 0; i < cap; ++i) {
        out.push_back(std::move(items[i * items.size() / cap]));
    }
    items = std::move(out);
}

void encode(const BoardState& board, int perspective, const PrecomputedTables& tables,
            int width, float* out) {
    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(board, ctx);
    std::array<float, Yams1v1::kTensorSize> full{};
    generate_tensor<Yams1v1>(board, ctx, perspective, tables, full.data());
    std::memcpy(out, full.data(), static_cast<size_t>(width) * sizeof(float));
}

void materialize(const std::vector<Position>& positions, const PrecomputedTables& tables,
                 int width, int threads, std::vector<float>& states) {
    states.resize(positions.size() * static_cast<size_t>(width));
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    const int n = std::min<int>(threads, std::max<size_t>(1, positions.size()));
    for (int t = 0; t < n; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t i = next.fetch_add(1);
                if (i >= positions.size()) break;
                encode(positions[i].board, positions[i].perspective_player, tables, width,
                       states.data() + i * static_cast<size_t>(width));
            }
        });
    }
    for (std::thread& w : workers) w.join();
}

// Rows per forward. Keeps the per-call allocation constant across the march
// instead of scaling with the branching factor.
constexpr int kMaxForwardRows = 65536;

struct BackupStats {
    double mean_move = 0.0;   // |backup - student prediction|, defined at any depth
    double mean_target = 0.0;
    double exact_mae_backup = std::numeric_limits<double>::quiet_NaN();
    double exact_mae_direct = std::numeric_limits<double>::quiet_NaN();
    size_t exact_count = 0;
};

/// One backup pass: enumerate each position's children, value them with the
/// frozen teacher, run the real dice DP, and write the resulting target.
BackupStats backup_pass(const std::vector<Position>& positions, ProYamsNet& teacher,
                        ProYamsNet& student, torch::Device device,
                        const PrecomputedTables& tables, int input_width, int chunk,
                        int threads, std::vector<double>& targets) {
    targets.assign(positions.size(), 0.0);
    BackupStats stats;
    double move_sum = 0.0, target_sum = 0.0, exact_backup = 0.0, exact_direct = 0.0;
    std::vector<float> pooled;
    std::vector<float> self_rows;
    torch::NoGradGuard no_grad;

    // Tensor generation dominates this pass -- each position contributes one row
    // plus one per child, and children run from ~20 at D_7 to ~390 at D_150. Run
    // it across threads with per-worker solver buffers; serial, it pinned the
    // whole march to a single core with the GPU half idle.
    auto parallel_for = [&](size_t total, const auto& body) {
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
    };

    for (size_t begin = 0; begin < positions.size(); begin += chunk) {
        const size_t end = std::min(positions.size(), begin + static_cast<size_t>(chunk));
        const size_t span = end - begin;
        std::vector<int> offset(span), count(span);

        // Counts first, so every worker knows where to write in pass two.
        parallel_for(span, [&](size_t j, SolverBuffers& local) {
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(positions[begin + j].board, ctx);
            GameState live{};
            live.board = positions[begin + j].board;
            live.rolls_left = 2;
            solver_get_requests<Yams1v1>(live, ctx, tables, local);
            count[j] = local.request_count;
        });
        int rows = 0;
        for (size_t j = 0; j < span; ++j) { offset[j] = rows; rows += count[j]; }

        pooled.resize(static_cast<size_t>(rows) * Yams1v1::kTensorSize);
        self_rows.resize(span * static_cast<size_t>(Yams1v1::kTensorSize));
        parallel_for(span, [&](size_t j, SolverBuffers& local) {
            const Position& p = positions[begin + j];
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(p.board, ctx);
            encode(p.board, p.perspective_player, tables, Yams1v1::kTensorSize,
                   self_rows.data() + j * Yams1v1::kTensorSize);
            GameState live{};
            live.board = p.board;
            live.rolls_left = 2;
            solver_get_requests<Yams1v1>(live, ctx, tables, local);
            for (int c = 0; c < local.request_count; ++c) {
                const auto child = exact_make_canonical_afterstate<Yams1v1>(
                    p.board, ctx, local.requests[c]);
                encode(child.board, child.perspective_player, tables, Yams1v1::kTensorSize,
                       pooled.data() + static_cast<size_t>(offset[j] + c) * Yams1v1::kTensorSize);
            }
        });

        // Forward in fixed-size row slices rather than one call per chunk.
        // Children per position run ~20 at D_7 to ~390 at D_150, so a
        // position-sized chunk would grow the single allocation 20x across the
        // march and put a deep shell at risk of exhausting VRAM hours in.
        auto forward_rows = [&](ProYamsNet& net, std::vector<float>& buf, int n) {
            std::vector<float> out(static_cast<size_t>(n));
            for (int begin_row = 0; begin_row < n; begin_row += kMaxForwardRows) {
                const int take = std::min(kMaxForwardRows, n - begin_row);
                auto t = torch::from_blob(
                    buf.data() + static_cast<size_t>(begin_row) * Yams1v1::kTensorSize,
                    {take, Yams1v1::kTensorSize}, torch::kFloat32);
                if (input_width < Yams1v1::kTensorSize) {
                    t = t.slice(1, 0, input_width).contiguous();
                }
                auto slice = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
                std::memcpy(out.data() + begin_row, slice.data_ptr<float>(),
                            static_cast<size_t>(take) * sizeof(float));
            }
            return out;
        };
        const std::vector<float> child_vals = forward_rows(teacher, pooled, rows);
        const std::vector<float> self_vals =
            forward_rows(student, self_rows, static_cast<int>(span));
        const float* cptr = child_vals.data();
        const float* sptr = self_vals.data();

        std::vector<double> backed(span);
        parallel_for(span, [&](size_t j, SolverBuffers& local) {
            const Position& p = positions[begin + j];
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(p.board, ctx);
            GameState live{};
            live.board = p.board;
            live.rolls_left = 2;
            solver_get_requests<Yams1v1>(live, ctx, tables, local);
            for (int c = 0; c < local.request_count; ++c) {
                local.evs[c] = cptr[offset[j] + c];
            }
            backed[j] = std::clamp(
                1.0 - solver_compute_pre_roll_ev<Yams1v1>(p.board, ctx, tables, local), 0.0, 1.0);
        });
        for (size_t j = 0; j < span; ++j) {
            const double direct = sptr[j];
            targets[begin + j] = backed[j];
            move_sum += std::abs(backed[j] - direct);
            target_sum += backed[j];
            if (positions[begin + j].has_exact) {
                exact_backup += std::abs(backed[j] - positions[begin + j].exact);
                exact_direct += std::abs(direct - positions[begin + j].exact);
                ++stats.exact_count;
            }
        }
    }
    const double n = static_cast<double>(positions.size());
    stats.mean_move = move_sum / n;
    stats.mean_target = target_sum / n;
    if (stats.exact_count > 0) {
        stats.exact_mae_backup = exact_backup / static_cast<double>(stats.exact_count);
        stats.exact_mae_direct = exact_direct / static_cast<double>(stats.exact_count);
    }
    return stats;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        if (const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
            no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset: it changes tensor features");
        }
        const std::filesystem::path out(opt.out);
        if (!opt.resume && std::filesystem::exists(out) &&
            std::filesystem::directory_iterator(out) != std::filesystem::directory_iterator{}) {
            throw std::runtime_error("--out must be a new or empty directory (or pass --resume)");
        }
        std::filesystem::create_directories(out);
        torch::set_num_threads(std::min(opt.tensor_threads, 6));

        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const torch::Device device =
            torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        ModelTrainer student(cfg, device);
        int step = 0; double temperature = 0.0, epsilon = 0.0;
        student.load_checkpoint(opt.checkpoint, step, temperature, epsilon,
                                /*strict_optimizer=*/true);
        ModelTrainer teacher(cfg, device);
        teacher.load_weights(opt.checkpoint);
        teacher.model_mut().eval();

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        const std::filesystem::path pool_dir(opt.pool);
        const Json pool_manifest = endgame_tool::load_json(pool_dir / "pool_manifest.json");
        std::vector<CorpusRecord> pool_records;
        for (const Json& shard : pool_manifest.at("pool").at("shards")) {
            CorpusShard loaded = endgame::read_corpus_shard(
                (pool_dir / shard.at("path").get<std::string>()).string(), {});
            pool_records.insert(pool_records.end(),
                                std::make_move_iterator(loaded.records.begin()),
                                std::make_move_iterator(loaded.records.end()));
        }
        std::cout << "Pool holds " << pool_records.size() << " records\n";

        // Positions at shell k: the pool's own records there, plus the children
        // of everything one shell deeper. The second source supplies the
        // counterfactual coverage -- the placements the policy rejected -- which
        // is what the next shell's backup will query.
        auto collect_positions = [&](int shell) {
            std::vector<Position> positions;
            for (const CorpusRecord& record : pool_records) {
                if (record.horizon == shell) {
                    Position p;
                    p.board = record.board;
                    p.perspective_player = record.perspective_player;
                    p.has_exact = record.target_kind == TargetKind::kExact;
                    p.exact = record.target;
                    positions.push_back(p);
                } else if (record.horizon == shell + 1) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(record.board, ctx);
                    GameState live{};
                    live.board = record.board;
                    live.rolls_left = 2;
                    SolverBuffers scratch{};
                    solver_get_requests<Yams1v1>(live, ctx, tables, scratch);
                    for (int c = 0; c < scratch.request_count; ++c) {
                        const auto child = exact_make_canonical_afterstate<Yams1v1>(
                            record.board, ctx, scratch.requests[c]);
                        Position p;
                        p.board = child.board;
                        p.perspective_player = child.perspective_player;
                        positions.push_back(p);
                    }
                }
            }
            return positions;
        };

        std::mt19937_64 rng(opt.seed);
        Json report;
        report["tool"] = "endgame_propagate";
        report["git"] = endgame_tool::git_identity();
        report["input_checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        report["pool"] = std::filesystem::absolute(pool_dir).string();
        report["device"] = device.is_cuda() ? "cuda" : "cpu";
        report["shells"] = Json::array();

        std::vector<float> position_states, retention_states;
        // Rolling retention: one entry per marched shell, dropped once it falls
        // out of the window. Targets are what that shell was fitted to, so this
        // is self-distillation -- it preserves behaviour, it cannot improve it.
        struct MarchedShell {
            int shell = 0;
            std::vector<Position> positions;
            std::vector<double> targets;
            std::vector<float> states;
        };
        std::deque<MarchedShell> marched;
        std::vector<double> targets;
        std::vector<float> batch_states(static_cast<size_t>(opt.batch_size) * cfg.input_size);
        std::vector<double> batch_targets(static_cast<size_t>(opt.batch_size));

        int start_shell = opt.shell_from;
        if (opt.resume) {
            int deepest = -1;
            for (const auto& entry : std::filesystem::directory_iterator(out)) {
                const std::string name = entry.path().filename().string();
                if (name.rfind("shell_", 0) != 0 || entry.path().extension() != ".model") continue;
                deepest = std::max(deepest, std::stoi(name.substr(6, name.size() - 12)));
            }
            if (deepest >= 0) {
                const std::filesystem::path stem = out / ("shell_" + std::to_string(deepest));
                int resumed_step = 0; double t = 0.0, e = 0.0;
                student.load_checkpoint(stem.string(), resumed_step, t, e,
                                        /*strict_optimizer=*/true);
                start_shell = deepest + 1;
                std::cout << "Resuming from " << stem.filename().string() << " at shell D_"
                          << start_shell << "\n";
                if (std::filesystem::exists(out / "propagate_report.json")) {
                    report = endgame_tool::load_json(out / "propagate_report.json");
                    report["resumed_from_shell"] = deepest;
                }
                // The rolling window lives only in memory, so rebuild it from
                // the shells just behind the resume point. Retention is
                // self-distillation against current behaviour, so backing those
                // shells up with the resumed student is the right reconstruction
                // rather than an approximation of stale targets.
                for (int back = std::max(opt.shell_from, start_shell - opt.retention_window);
                     back < start_shell && opt.retention_window > 0; ++back) {
                    MarchedShell entry;
                    entry.shell = back;
                    entry.positions = collect_positions(back);
                    if (entry.positions.empty()) continue;
                    std::shuffle(entry.positions.begin(), entry.positions.end(), rng);
                    cap_in_place(entry.positions, static_cast<size_t>(opt.retention_per_shell));
                    backup_pass(entry.positions, student.model_mut(), student.model_mut(),
                                device, tables, cfg.input_size, opt.backup_chunk,
                                opt.tensor_threads, entry.targets);
                    materialize(entry.positions, tables, cfg.input_size, opt.tensor_threads,
                                entry.states);
                    marched.push_back(std::move(entry));
                    std::cout << "  rebuilt retention for D_" << back << "\n" << std::flush;
                }
            }
        }

        for (int shell = start_shell; shell <= opt.shell_to; ++shell) {
            const auto shell_started = std::chrono::steady_clock::now();
            // Positions at this shell: every record the pool holds there, plus
            // the children of everything one shell deeper. The second source is
            // what supplies counterfactual coverage -- the placements the policy
            // rejected -- which is exactly what the next shell's backup queries.
            std::vector<Position> positions = collect_positions(shell);
            if (positions.empty()) {
                throw std::runtime_error("no positions available at shell " +
                                         std::to_string(shell));
            }
            const bool deep = opt.deep_from > 0 && shell >= opt.deep_from;
            const int shell_rounds = deep ? 1 : opt.rounds_per_shell;
            const int shell_steps =
                opt.steps_per_round * opt.rounds_per_shell / shell_rounds;
            const int shell_cap =
                deep ? opt.positions_per_shell * opt.rounds_per_shell
                     : opt.positions_per_shell;
            std::shuffle(positions.begin(), positions.end(), rng);
            cap_in_place(positions, static_cast<size_t>(shell_cap));

            // Retention: exact records from shells already fitted. Ground truth
            // on the region phase 1 bought, so it cannot drift toward a teacher.
            std::vector<Position> retention;
            for (const CorpusRecord& record : pool_records) {
                if (!endgame::is_shell_target(record.target_kind)) continue;
                if (record.horizon >= shell || record.horizon < 1) continue;
                Position p;
                p.board = record.board;
                p.perspective_player = record.perspective_player;
                p.has_exact = true;
                p.exact = record.target;
                retention.push_back(p);
            }
            std::shuffle(retention.begin(), retention.end(), rng);
            cap_in_place(retention, static_cast<size_t>(opt.retention_positions));

            size_t exact_available = 0;
            for (const Position& p : positions) exact_available += p.has_exact ? 1 : 0;
            std::cout << "\n=== shell D_" << shell << " === " << positions.size()
                      << " positions (" << exact_available << " with exact V*), "
                      << retention.size() << " retention\n" << std::flush;

            materialize(positions, tables, cfg.input_size, opt.tensor_threads, position_states);
            materialize(retention, tables, cfg.input_size, opt.tensor_threads, retention_states);

            const int retention_count = static_cast<int>(
                opt.batch_size * opt.retention_share);
            const int shell_count = opt.batch_size - retention_count;
            Json rounds = Json::array();

            for (int round = 1; round <= shell_rounds; ++round) {
                // Freeze: the teacher is the student as of the start of this
                // round, and does not move while its targets are being fitted.
                student.wait_until_step_complete();
                const std::filesystem::path frozen = out / "teacher_tmp";
                student.save_checkpoint(frozen.string(), 0, 0.0, 0.0);
                teacher.load_weights(frozen.string());
                teacher.model_mut().eval();

                const BackupStats stats =
                    backup_pass(positions, teacher.model_mut(), student.model_mut(), device,
                                tables, cfg.input_size, opt.backup_chunk, opt.tensor_threads, targets);

                std::uniform_int_distribution<size_t> pick_shell(0, positions.size() - 1);
                std::uniform_int_distribution<size_t> pick_ret(
                    0, retention.empty() ? 0 : retention.size() - 1);
                double last_loss = 0.0;
                for (int s = 1; s <= shell_steps; ++s) {
                    for (int i = 0; i < shell_count; ++i) {
                        const size_t idx = pick_shell(rng);
                        std::memcpy(batch_states.data() + static_cast<size_t>(i) * cfg.input_size,
                                    position_states.data() + idx * cfg.input_size,
                                    static_cast<size_t>(cfg.input_size) * sizeof(float));
                        batch_targets[static_cast<size_t>(i)] = targets[idx];
                    }
                    for (int i = shell_count; i < opt.batch_size; ++i) {
                        // Split the retention half between exact ground truth
                        // (shells 1..7) and the rolling window of shells this
                        // march has already fitted, proportional to what is
                        // available, so neither starves the other.
                        const bool use_rolling =
                            !marched.empty() &&
                            (retention.empty() ||
                             (pick_shell(rng) % (marched.size() + 1)) != 0);
                        if (use_rolling) {
                            const MarchedShell& m =
                                marched[pick_shell(rng) % marched.size()];
                            const size_t idx = pick_shell(rng) % m.positions.size();
                            std::memcpy(batch_states.data() + static_cast<size_t>(i) * cfg.input_size,
                                        m.states.data() + idx * cfg.input_size,
                                        static_cast<size_t>(cfg.input_size) * sizeof(float));
                            batch_targets[static_cast<size_t>(i)] = m.targets[idx];
                        } else if (!retention.empty()) {
                            const size_t idx = pick_ret(rng);
                            std::memcpy(batch_states.data() + static_cast<size_t>(i) * cfg.input_size,
                                        retention_states.data() + idx * cfg.input_size,
                                        static_cast<size_t>(cfg.input_size) * sizeof(float));
                            batch_targets[static_cast<size_t>(i)] = retention[idx].exact;
                        } else {
                            batch_targets[static_cast<size_t>(i)] = 0.5;
                        }
                    }
                    const double loss = student.train_step(batch_states.data(),
                                                           batch_targets.data(), opt.batch_size);
                    if (!std::isnan(loss)) last_loss = loss;
                }

                Json entry{{"round", round},
                           {"train_loss", last_loss},
                           {"mean_target", stats.mean_target},
                           {"backup_move_from_student", stats.mean_move}};
                std::cout << "  round " << round << "  loss " << std::fixed
                          << std::setprecision(5) << last_loss
                          << "  backup moved " << stats.mean_move;
                if (stats.exact_count > 0) {
                    entry["exact_count"] = stats.exact_count;
                    entry["exact_mae_backup"] = stats.exact_mae_backup;
                    entry["exact_mae_student"] = stats.exact_mae_direct;
                    std::cout << "  | vs exact: student " << stats.exact_mae_direct
                              << " backup " << stats.exact_mae_backup;
                }
                std::cout << "\n" << std::flush;
                rounds.push_back(std::move(entry));
            }

            // Final read for the shell: where the student ended up against exact
            // truth, if this shell has any.
            student.wait_until_step_complete();
            const BackupStats final_stats =
                backup_pass(positions, teacher.model_mut(), student.model_mut(), device,
                            tables, cfg.input_size, opt.backup_chunk, opt.tensor_threads, targets);
            Json shell_json{
                {"shell", shell},
                {"positions", positions.size()},
                {"positions_with_exact", exact_available},
                {"retention", retention.size()},
                {"batch_shell", shell_count},
                {"batch_retention", retention_count},
                {"rolling_retention_shells", marched.size()},
                {"rounds", shell_rounds},
                {"steps_per_round", shell_steps},
                {"rounds", std::move(rounds)},
                {"final_backup_move_from_student", final_stats.mean_move},
                {"wall_seconds", std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - shell_started).count()}};
            if (final_stats.exact_count > 0) {
                shell_json["final_exact_mae_student"] = final_stats.exact_mae_direct;
                shell_json["final_exact_mae_backup"] = final_stats.exact_mae_backup;
            }
            report["shells"].push_back(std::move(shell_json));

            if (opt.retention_window > 0 && opt.retention_per_shell > 0) {
                MarchedShell entry;
                entry.shell = shell;
                entry.positions = positions;
                entry.targets = targets;
                std::vector<size_t> order(entry.positions.size());
                std::iota(order.begin(), order.end(), size_t{0});
                cap_in_place(order, static_cast<size_t>(opt.retention_per_shell));
                std::vector<Position> kept_p;
                std::vector<double> kept_t;
                for (const size_t i : order) {
                    kept_p.push_back(entry.positions[i]);
                    kept_t.push_back(entry.targets[i]);
                }
                entry.positions = std::move(kept_p);
                entry.targets = std::move(kept_t);
                materialize(entry.positions, tables, cfg.input_size, opt.tensor_threads,
                            entry.states);
                marched.push_back(std::move(entry));
                while (static_cast<int>(marched.size()) > opt.retention_window) {
                    marched.pop_front();
                }
            }

            const std::filesystem::path stem = out / ("shell_" + std::to_string(shell));
            student.wait_until_step_complete();
            student.save_checkpoint(stem.string(), 0, 0.0, 0.0);
            endgame_tool::write_json_atomic(out / "propagate_report.json", report);
        }

        std::filesystem::remove(out / "teacher_tmp.model");
        std::filesystem::remove(out / "teacher_tmp.optimizer");
        endgame_tool::write_json_atomic(out / "propagate_report.json", report);
        std::cout << "\nWrote " << out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_propagate: " << error.what() << "\n";
        return 1;
    }
}
