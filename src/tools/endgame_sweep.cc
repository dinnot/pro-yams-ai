// ---------------------------------------------------------------------------
// endgame_sweep — propagate the exact endgame outward over a fixed, all-horizon
// buffer, instead of fine-tuning one shell at a time.
//
// WHY THIS EXISTS. endgame_propagate marched shell by shell and lost 14 ELO
// (doc 22). Its batches were ~65% the current shell and ~35% retention that
// covered only D_1..D_7 plus a six-shell rolling window, so while it fitted
// D_27 nothing in the batch represented D_50 or D_120 and the network drifted
// there freely. Measured afterwards: endgame accuracy IMPROVED to its best ever
// (0.0149 MAE vs the baseline's 0.0204) while play got worse -- the damage was
// entirely in the midgame, where nothing was holding it and nothing was
// measuring it.
//
// THE FIX IS STRUCTURAL. One buffer, m positions at every horizon 1..155, and
// every training batch samples all horizons roughly equally. There is no
// horizon the network can quietly forget, because none is ever absent from the
// gradient.
//
// The split is set by --exact-through (default --shell-from minus 1), NOT
// fixed at 6. With the K=8 pools making D_7 dense, the run of record uses
// --shell-from 8 --exact-through 7:
//
//   horizons <= exact_through   exact V*, permanent. Ground truth, never
//                    overwritten -- a backup there would be strictly worse,
//                    and these are the anchor the propagation pulls from.
//   horizons above   seeded with the BASELINE network's own evaluation, so
//                    unvisited horizons are pinned to known-good behaviour
//                    rather than left free, then replaced shell by shell with
//                    1 - PreRollExpectimax(V, next turn) as the sweep reaches
//                    them.
//
// The position set never changes, so the optimisation target is stationary
// apart from the labels improving from the endgame outward. The previous run
// resampled every position 149 times over and chased a distribution that moved
// underneath it.
//
// VALIDATION. A held-out slice of every exact-labelled horizon is kept out of
// the buffer entirely and scored throughout. Read it carefully: horizons at or
// below exact_through are TRAINED on their exact labels, so their held-out MAE
// measures ordinary supervised generalisation and says nothing about the
// backup. The honest test of whether 1 - PreRollExpectimax teaches the truth is
// the FIRST SWEPT horizon (exact_through + 1) -- the deepest one that still has
// exact records to score against but is trained only on backed-up labels. With
// --shell-from 8 that is D_8, and it is the only such horizon.
//
// ONE SWEEP. Labels below the frontier go stale as V improves, so a second
// sweep would refresh them. That is deliberately out of scope until a
// tournament says the first one worked.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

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
using endgame::TargetKind;
using endgame_tool::Json;

constexpr int kMaxForwardRows = 65536;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::vector<std::string> pools;
    std::string out;
    int positions_per_horizon = 30000;
    // Separate, larger cap for the exact-labelled horizons. 0 = unlimited.
    int exact_cap = 150000;
    int shell_from = 7;
    // Horizons at or below this keep exact V* permanently. Derived from
    // --shell-from rather than fixed, because the exact frontier moves: the
    // K=7 pool made D_1..D_6 dense and the K=8 pools make D_7 dense too, at
    // which point the sweep should start at 8 and hold exact through 7.
    int exact_through = -1;   // -1 = shell_from - 1
    int shell_to = 155;
    // Last shell to BACK UP. The buffer always spans 1..shell_to; this bounds
    // only the sweep loop. Conflating them starves the training distribution
    // (see doc 24): lowering shell_to to "sweep less" also removes the deeper
    // horizons from training, causing catastrophic forgetting. -1 = shell_to.
    int backup_to = -1;
    int steps_per_round = 400;
    int batch_size = 8192;
    int eval_every_shells = 10;
    int tensor_threads = std::max(1u, std::thread::hardware_concurrency());
    int backup_chunk = 1024;
    double learning_rate = 1e-4;
    double holdout_fraction = 0.2;
    uint64_t seed = 1701;
    bool lucky_yams = true;
    bool rule_choice_set = false;
    bool resume = false;
};

void usage() {
    std::cout
        << "endgame_sweep — outward propagation over a fixed all-horizon buffer\n\n"
        << "Required:\n"
        << "  --checkpoint STEM         starting network (also seeds horizons >= shell-from)\n"
        << "  --pool DIR                pool supplying positions and exact labels;\n"
        << "                            repeatable, e.g. the K=7 pool plus the K=8 batches\n"
        << "  --out DIR                 new output directory\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH    default checkpoint-dir/config.yaml\n"
        << "  --positions-per-horizon N buffer depth per horizon, default 30000\n"
        << "  --exact-cap N             buffer depth for exact horizons, default 150000;\n"
        << "                            0 = take every exact record (needs ~20 GiB more)\n"
        << "  --shell-from K            first shell to back up, default 7\n"
        << "  --exact-through K         hold exact V* permanently at horizons <= K,\n"
        << "                            default --shell-from minus 1\n"
        << "  --shell-to K              last shell IN THE BUFFER, default 155\n"
        << "  --backup-to K             last shell to back up, default --shell-to\n"
        << "  --steps-per-round N       training steps between shells, default 400\n"
        << "  --batch-size N            default 8192\n"
        << "  --learning-rate X         default 0.0001\n"
        << "  --eval-every-shells N     score held-out exact labels, default 10\n"
        << "  --holdout-fraction X      exact records reserved for scoring, default 0.2\n"
        << "  --backup-chunk N          positions per backup batch, default 1024\n"
        << "  --tensor-threads N        materialisation/backup workers\n"
        << "  --seed N                  default 1701\n"
        << "  --resume                  continue from the deepest shell_<k> in --out,\n"
        << "                            restoring swept labels from labels.bin. Pass the\n"
        << "                            SAME pools, seed and shape options: the buffer is\n"
        << "                            fingerprinted and a mismatch is refused.\n\n"
        << "SIGINT/SIGTERM stop the sweep at the next shell boundary, so the checkpoint\n"
        << "and labels on disk always describe one completed shell.\n";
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
        else if (arg == "--pool") opt.pools.push_back(next("--pool"));
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--positions-per-horizon") opt.positions_per_horizon = std::stoi(next("--positions-per-horizon"));
        else if (arg == "--exact-cap") opt.exact_cap = std::stoi(next("--exact-cap"));
        else if (arg == "--shell-from") opt.shell_from = std::stoi(next("--shell-from"));
        else if (arg == "--exact-through") opt.exact_through = std::stoi(next("--exact-through"));
        else if (arg == "--shell-to") opt.shell_to = std::stoi(next("--shell-to"));
        else if (arg == "--backup-to") opt.backup_to = std::stoi(next("--backup-to"));
        else if (arg == "--steps-per-round") opt.steps_per_round = std::stoi(next("--steps-per-round"));
        else if (arg == "--batch-size") opt.batch_size = std::stoi(next("--batch-size"));
        else if (arg == "--learning-rate") opt.learning_rate = std::stod(next("--learning-rate"));
        else if (arg == "--eval-every-shells") opt.eval_every_shells = std::stoi(next("--eval-every-shells"));
        else if (arg == "--holdout-fraction") opt.holdout_fraction = std::stod(next("--holdout-fraction"));
        else if (arg == "--backup-chunk") opt.backup_chunk = std::stoi(next("--backup-chunk"));
        else if (arg == "--tensor-threads") opt.tensor_threads = std::stoi(next("--tensor-threads"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--resume") opt.resume = true;
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.pools.empty() || opt.out.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --pool, --out and a Lucky Yams rule are required");
    }
    if (opt.exact_through < 0) opt.exact_through = opt.shell_from - 1;
    if (opt.backup_to < 0) opt.backup_to = opt.shell_to;
    if (opt.backup_to > opt.shell_to || opt.backup_to < opt.shell_from) {
        throw std::runtime_error("--backup-to must lie between --shell-from and --shell-to");
    }
    if (opt.exact_through >= opt.shell_from) {
        throw std::runtime_error("--exact-through must be below --shell-from");
    }
    if (opt.shell_to < opt.shell_from || opt.shell_to >= Yams1v1::kTotalCells ||
        opt.positions_per_horizon < 1 || opt.steps_per_round < 1 || opt.batch_size < 4 ||
        opt.learning_rate <= 0.0 || opt.holdout_fraction < 0.0 || opt.holdout_fraction > 0.5) {
        throw std::runtime_error("sweep arguments are out of range");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct Entry {
    BoardState board{};
    int8_t perspective_player = 0;
    double target = 0.5;
    // Whether `target` is exact V* rather than a network's opinion. Only these
    // may enter the held-out scoring set -- scoring a baseline-labelled
    // position as if it were truth would report a number that means nothing.
    bool exact = false;
};

void encode(const BoardState& board, int perspective, const PrecomputedTables& tables,
            int width, float* out) {
    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(board, ctx);
    std::array<float, Yams1v1::kTensorSize> full{};
    generate_tensor<Yams1v1>(board, ctx, perspective, tables, full.data());
    std::memcpy(out, full.data(), static_cast<size_t>(width) * sizeof(float));
}

/// Parallel-for with a per-worker SolverBuffers, used for every pass that
/// touches the solver. Serial, these dominated the previous tool's runtime.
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

std::vector<float> forward_rows(ProYamsNet& net, torch::Device device,
                                const std::vector<float>& rows, int n, int input_width) {
    std::vector<float> out(static_cast<size_t>(n));
    torch::NoGradGuard no_grad;
    for (int begin = 0; begin < n; begin += kMaxForwardRows) {
        const int take = std::min(kMaxForwardRows, n - begin);
        auto t = torch::from_blob(
            const_cast<float*>(rows.data()) + static_cast<size_t>(begin) * Yams1v1::kTensorSize,
            {take, Yams1v1::kTensorSize}, torch::kFloat32);
        if (input_width < Yams1v1::kTensorSize) t = t.slice(1, 0, input_width).contiguous();
        auto slice = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
        std::memcpy(out.data() + begin, slice.data_ptr<float>(),
                    static_cast<size_t>(take) * sizeof(float));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Label persistence. The buffer's POSITIONS are rebuilt deterministically from
// the pools on every start, but its TARGETS are the sweep's entire product:
// each shell replaces one horizon's labels in place. Losing them means every
// already-swept horizon silently reverts to the baseline's opinion, and since
// every batch spans all horizons, resuming would then drag the network back
// toward the baseline -- worse than not resuming at all.
//
// So the labels are written after every shell. The positions are NOT stored:
// they are a pure function of the pools, the seed and the shape options, and
// re-encoding them costs seconds. What is stored is a fingerprint of exactly
// those inputs, so a resume with a different seed or a changed pool set is
// refused rather than silently pairing labels with the wrong positions.
// ---------------------------------------------------------------------------
// Set by SIGINT/SIGTERM. The sweep stops at the next shell boundary rather
// than mid-shell, so the labels and the checkpoint on disk always describe the
// same completed shell and --resume picks up cleanly.
std::atomic<bool> g_stop{false};
void request_stop(int) { g_stop.store(true, std::memory_order_relaxed); }

constexpr uint64_t kLabelMagic = 0x594d53574c424c31ULL;  // "YMSWLBL1"

struct LabelFile {
    uint64_t magic = kLabelMagic;
    uint64_t fingerprint = 0;
    uint64_t horizon_count = 0;
    uint64_t total = 0;
};

// Hashes everything that changes which positions land in the buffer, in which
// order. Deliberately includes the pool identity string (baseline hash, rules,
// split seed, seed scheme) and the batch ids, so swapping a pool for a
// different one of the same size cannot go unnoticed.
uint64_t buffer_fingerprint(const Options& opt, const std::string& pool_identity,
                            const std::set<uint32_t>& batch_ids, int input_size) {
    // FNV-1a over the option bytes; a hash collision here would need a
    // deliberate effort and the per-horizon counts are checked separately.
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void* data, size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    };
    auto mix_i = [&mix](int64_t v) { mix(&v, sizeof(v)); };
    mix(pool_identity.data(), pool_identity.size());
    for (const uint32_t b : batch_ids) mix(&b, sizeof(b));
    mix_i(opt.positions_per_horizon);
    mix_i(opt.exact_cap);
    mix_i(opt.shell_from);
    mix_i(opt.exact_through);
    mix_i(opt.shell_to);
    mix_i(opt.backup_to);
    mix_i(input_size);
    mix(&opt.seed, sizeof(opt.seed));
    mix(&opt.holdout_fraction, sizeof(opt.holdout_fraction));
    mix_i(opt.lucky_yams ? 1 : 0);
    return h;
}

void write_labels(const std::filesystem::path& path, uint64_t fingerprint,
                  const std::vector<int>& horizons,
                  const std::map<int, std::vector<Entry>>& buffer) {
    LabelFile header;
    header.fingerprint = fingerprint;
    header.horizon_count = horizons.size();
    header.total = 0;
    for (const int h : horizons) header.total += buffer.at(h).size();

    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot write " + tmp.string());
        os.write(reinterpret_cast<const char*>(&header), sizeof(header));
        for (const int h : horizons) {
            const int32_t key = h;
            const uint64_t n = buffer.at(h).size();
            os.write(reinterpret_cast<const char*>(&key), sizeof(key));
            os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        }
        // Targets in horizon order, matching the `offset` layout of `states`.
        for (const int h : horizons) {
            std::vector<double> targets;
            targets.reserve(buffer.at(h).size());
            for (const Entry& e : buffer.at(h)) targets.push_back(e.target);
            os.write(reinterpret_cast<const char*>(targets.data()),
                     static_cast<std::streamsize>(targets.size() * sizeof(double)));
        }
        if (!os) throw std::runtime_error("short write to " + tmp.string());
    }
    // Rename last: a crash mid-write leaves the previous shell's labels intact
    // rather than a truncated file that would fail the resume outright.
    std::filesystem::rename(tmp, path);
}

void read_labels(const std::filesystem::path& path, uint64_t fingerprint,
                 const std::vector<int>& horizons,
                 std::map<int, std::vector<Entry>>& buffer) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("cannot read " + path.string());
    LabelFile header;
    is.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!is || header.magic != kLabelMagic) {
        throw std::runtime_error(path.string() + " is not a sweep label file");
    }
    if (header.fingerprint != fingerprint) {
        throw std::runtime_error(
            "label file was written for a different buffer (seed, pools, "
            "positions-per-horizon, shell range or holdout fraction changed) — "
            "resume with the ORIGINAL arguments, or start a fresh --out");
    }
    if (header.horizon_count != horizons.size()) {
        throw std::runtime_error("label file has " + std::to_string(header.horizon_count) +
                                 " horizons, buffer has " + std::to_string(horizons.size()));
    }
    for (const int h : horizons) {
        int32_t key = 0; uint64_t n = 0;
        is.read(reinterpret_cast<char*>(&key), sizeof(key));
        is.read(reinterpret_cast<char*>(&n), sizeof(n));
        if (!is || key != h || n != buffer.at(h).size()) {
            throw std::runtime_error(
                "label file disagrees on horizon layout at D_" + std::to_string(h) +
                " — the buffer is not the one those labels belong to");
        }
    }
    for (const int h : horizons) {
        std::vector<double> targets(buffer.at(h).size());
        is.read(reinterpret_cast<char*>(targets.data()),
                static_cast<std::streamsize>(targets.size() * sizeof(double)));
        if (!is) throw std::runtime_error("label file truncated at D_" + std::to_string(h));
        for (size_t i = 0; i < targets.size(); ++i) buffer[h][i].target = targets[i];
    }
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
        student.load_checkpoint(opt.checkpoint, step, temperature, epsilon, true);
        ModelTrainer teacher(cfg, device);
        teacher.load_weights(opt.checkpoint);
        teacher.model_mut().eval();

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        // Pools merge by concatenation. Batch ids make game ids globally unique
        // (see endgame_exact_gen), so records from different pools cannot
        // collide; the identity checks that matter -- same baseline, same rules,
        // same split seed -- are enforced here rather than assumed.
        std::vector<CorpusRecord> pool_records;
        std::string identity;
        std::set<uint32_t> batch_ids;
        for (const std::string& dir : opt.pools) {
            const std::filesystem::path pool_dir(dir);
            const Json pm = endgame_tool::load_json(pool_dir / "pool_manifest.json");
            const std::string id =
                pm.at("baseline").at("checkpoint_hash").at("value").get<std::string>() + "|" +
                std::to_string(pm.at("rules").at("lucky_yams").get<bool>()) + "|" +
                std::to_string(pm.at("seeds").at("split").get<uint64_t>()) + "|" +
                std::to_string(pm.at("batch").at("game_seed_scheme").get<int>());
            if (identity.empty()) identity = id;
            else if (identity != id) {
                throw std::runtime_error(
                    "pool '" + dir + "' disagrees on baseline checkpoint, rules, split seed or "
                    "seed scheme — those are baked into the games and cannot be merged");
            }
            const uint32_t batch = pm.at("batch").at("batch_id").get<uint32_t>();
            if (!batch_ids.insert(batch).second) {
                throw std::runtime_error("duplicate --batch-id " + std::to_string(batch) +
                                         ": merged pools would share game ids");
            }
            size_t before = pool_records.size();
            for (const Json& shard : pm.at("pool").at("shards")) {
                CorpusShard loaded = endgame::read_corpus_shard(
                    (pool_dir / shard.at("path").get<std::string>()).string(), {});
                pool_records.insert(pool_records.end(),
                                    std::make_move_iterator(loaded.records.begin()),
                                    std::make_move_iterator(loaded.records.end()));
            }
            std::cout << "  " << dir << ": " << (pool_records.size() - before)
                      << " records (batch " << batch << ")\n";
        }
        std::cout << "Pools hold " << pool_records.size() << " records total\n" << std::flush;

        // Computed here, while the pool identity and batch ids are in hand, and
        // checked on resume before any label is trusted.
        const uint64_t fingerprint =
            buffer_fingerprint(opt, identity, batch_ids, cfg.input_size);

        std::mt19937_64 rng(opt.seed);

        // -------------------------------------------------------------------
        // Buffer: m positions at every horizon. Exact values below
        // opt.exact_through, everything above seeded from the baseline network.
        // A slice of the exact records is withheld entirely for scoring.
        // -------------------------------------------------------------------
        std::map<int, std::vector<Entry>> buffer;
        std::map<int, std::vector<Entry>> holdout;
        {
            std::map<int, std::vector<Entry>> candidates;
            for (const CorpusRecord& record : pool_records) {
                const int h = record.horizon;
                if (h < 1 || h > opt.shell_to) continue;
                Entry e;
                e.board = record.board;
                e.perspective_player = record.perspective_player;
                e.target = record.target;
                e.exact = record.target_kind == TargetKind::kExact;
                if (h <= opt.exact_through || h == opt.shell_from) {
                    // Exact records here are either permanent labels or (at the
                    // first swept shell) the honest held-out test set.
                    if (record.target_kind == TargetKind::kExact) candidates[h].push_back(e);
                    else if (h > opt.exact_through) candidates[h].push_back(e);
                } else {
                    candidates[h].push_back(e);
                }
            }
            // Counterfactual children of the shell above give coverage the pool
            // does not hold directly at horizons past the exact frontier.
            for (int h = opt.exact_through + 1; h <= opt.shell_to; ++h) {
                if (candidates[h].size() >= static_cast<size_t>(opt.positions_per_horizon) * 2) continue;
                std::vector<const CorpusRecord*> parents;
                for (const CorpusRecord& record : pool_records) {
                    if (record.horizon == h + 1) parents.push_back(&record);
                }
                for (const CorpusRecord* parent : parents) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(parent->board, ctx);
                    GameState live{};
                    live.board = parent->board;
                    live.rolls_left = 2;
                    SolverBuffers scratch{};
                    solver_get_requests<Yams1v1>(live, ctx, tables, scratch);
                    for (int c = 0; c < scratch.request_count; ++c) {
                        const auto child = exact_make_canonical_afterstate<Yams1v1>(
                            parent->board, ctx, scratch.requests[c]);
                        Entry e;
                        e.board = child.board;
                        e.perspective_player = child.perspective_player;
                        candidates[h].push_back(e);
                    }
                    if (candidates[h].size() >= static_cast<size_t>(opt.positions_per_horizon) * 2) break;
                }
            }
            for (auto& [h, list] : candidates) {
                std::shuffle(list.begin(), list.end(), rng);
                // Capped: the fraction is of the candidate pool, which at
                // D_1..D_7 is millions of records. Scoring all of them every
                // eval costs far more than it buys -- 20k per horizon already
                // gives a +/-0.0002 standard error on MAE.
                constexpr size_t kMaxHoldoutPerHorizon = 20000;
                // Hold out only genuinely exact entries, whatever --shell-from
                // is. Keyed off the label, not the horizon, so a sweep started
                // deeper cannot silently score opinions as truth.
                size_t exact_here = 0;
                for (const Entry& e : list) exact_here += e.exact ? 1 : 0;
                const size_t hold =
                    std::min(kMaxHoldoutPerHorizon,
                             static_cast<size_t>(opt.holdout_fraction *
                                                 static_cast<double>(exact_here)));
                size_t taken = 0;
                std::vector<Entry> kept;
                kept.reserve(list.size());
                for (Entry& e : list) {
                    if (e.exact && taken < hold) { holdout[h].push_back(e); ++taken; }
                    else kept.push_back(e);
                }
                list = std::move(kept);
                // Exact horizons get their own, larger cap: those labels are
                // ground truth and cost 51.9 solver core-hours, so they are
                // worth over-representing. But NOT without limit -- taking all
                // of them means 5.5M positions and 20 GiB for horizons that
                // uniform-by-horizon sampling gives 4.5% of the gradient, which
                // at --shell-to 155 is most of the memory for almost none of
                // the training signal. --exact-cap 0 restores take-everything.
                const size_t exact_cap = opt.exact_cap > 0
                                             ? static_cast<size_t>(opt.exact_cap)
                                             : std::numeric_limits<size_t>::max();
                const size_t cap = (h <= opt.exact_through)
                                       ? exact_cap
                                       : static_cast<size_t>(opt.positions_per_horizon);
                for (size_t i = 0; i < list.size() && buffer[h].size() < cap; ++i) {
                    buffer[h].push_back(list[i]);
                }
            }
        }

        pool_records.clear();
        pool_records.shrink_to_fit();

        size_t total = 0;
        for (const auto& [h, list] : buffer) total += list.size();
        std::cout << "Buffer: " << total << " positions across " << buffer.size()
                  << " horizons ("
                  << std::fixed << std::setprecision(1)
                  << (static_cast<double>(total) * cfg.input_size * 4.0 / (1024.0 * 1024 * 1024))
                  << " GiB of tensors)\n";
        size_t hold_total = 0;
        for (const auto& [h, list] : holdout) hold_total += list.size();
        std::cout << "Held out for scoring: " << hold_total << " exact positions across "
                  << holdout.size() << " horizons\n";
        // Spelled out because the two kinds of held-out horizon mean completely
        // different things and are trivial to conflate: only the swept ones
        // test the backup target.
        {
            std::string trained, tested;
            for (const auto& [h, list] : holdout) {
                ((h <= opt.exact_through) ? trained : tested)
                    += " D_" + std::to_string(h);
            }
            std::cout << "  trained on exact labels (supervised generalisation only):"
                      << (trained.empty() ? " none" : trained) << "\n"
                      << "  trained on backups only (HONEST TEST of the backup target):"
                      << (tested.empty() ? " none" : tested) << "\n" << std::flush;
        }

        // Materialise once. The position set never changes.
        std::vector<int> horizons;
        std::map<int, size_t> offset;
        for (const auto& [h, list] : buffer) { horizons.push_back(h); }
        std::vector<float> states(total * static_cast<size_t>(cfg.input_size));
        {
            size_t at = 0;
            for (const int h : horizons) { offset[h] = at; at += buffer[h].size(); }
            std::vector<std::pair<int, size_t>> flat;
            flat.reserve(total);
            for (const int h : horizons) {
                for (size_t i = 0; i < buffer[h].size(); ++i) flat.emplace_back(h, i);
            }
            parallel_for(flat.size(), opt.tensor_threads, [&](size_t j, SolverBuffers&) {
                const auto [h, i] = flat[j];
                encode(buffer[h][i].board, buffer[h][i].perspective_player, tables,
                       cfg.input_size, states.data() + (offset[h] + i) * cfg.input_size);
            });
            std::cout << "Materialised buffer tensors\n" << std::flush;
        }

        // Seed horizons above the exact frontier with the baseline's own values.
        {
            std::vector<float> rows;
            for (const int h : horizons) {
                if (h <= opt.exact_through) continue;
                const size_t n = buffer[h].size();
                rows.resize(n * Yams1v1::kTensorSize);
                parallel_for(n, opt.tensor_threads, [&](size_t i, SolverBuffers&) {
                    encode(buffer[h][i].board, buffer[h][i].perspective_player, tables,
                           Yams1v1::kTensorSize, rows.data() + i * Yams1v1::kTensorSize);
                });
                const auto vals = forward_rows(teacher.model_mut(), device, rows,
                                               static_cast<int>(n), cfg.input_size);
                for (size_t i = 0; i < n; ++i) buffer[h][i].target = vals[i];
            }
            std::cout << "Seeded horizons " << (opt.exact_through + 1) << ".." << opt.shell_to
                      << " with baseline evaluations\n" << std::flush;
        }

        // Held-out scoring rows, materialised once.
        std::map<int, std::vector<float>> holdout_rows;
        for (const auto& [h, list] : holdout) {
            holdout_rows[h].resize(list.size() * static_cast<size_t>(Yams1v1::kTensorSize));
            parallel_for(list.size(), opt.tensor_threads, [&](size_t i, SolverBuffers&) {
                encode(list[i].board, list[i].perspective_player, tables,
                       Yams1v1::kTensorSize, holdout_rows[h].data() + i * Yams1v1::kTensorSize);
            });
        }
        auto score_holdout = [&]() {
            Json out_json = Json::object();
            for (const auto& [h, list] : holdout) {
                const auto vals = forward_rows(student.model_mut(), device, holdout_rows[h],
                                               static_cast<int>(list.size()), cfg.input_size);
                double mae = 0.0;
                for (size_t i = 0; i < list.size(); ++i) {
                    mae += std::abs(static_cast<double>(vals[i]) - list[i].target);
                }
                out_json[std::to_string(h)] =
                    Json{{"mae", mae / static_cast<double>(list.size())}, {"count", list.size()}};
            }
            return out_json;
        };

        Json report;
        report["tool"] = "endgame_sweep";
        report["git"] = endgame_tool::git_identity();
        report["input_checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        {
            Json pool_list = Json::array();
            for (const std::string& d : opt.pools) {
                pool_list.push_back(std::filesystem::absolute(d).string());
            }
            report["pools"] = std::move(pool_list);
        }
        report["positions_per_horizon"] = opt.positions_per_horizon;
        report["buffer_positions"] = total;
        report["holdout_positions"] = hold_total;
        report["initial_holdout_mae"] = score_holdout();
        report["shells"] = Json::array();
        report["resumed_at"] = Json::array();
        report["buffer_fingerprint"] = fingerprint;

        std::vector<float> batch_states(static_cast<size_t>(opt.batch_size) * cfg.input_size);
        std::vector<double> batch_targets(static_cast<size_t>(opt.batch_size));
        std::uniform_int_distribution<size_t> pick_h(0, horizons.size() - 1);

        const std::filesystem::path labels_path = out / "labels.bin";
        int start_shell = opt.shell_from;
        if (opt.resume) {
            int deepest = -1;
            for (const auto& e : std::filesystem::directory_iterator(out)) {
                const std::string name = e.path().filename().string();
                if (name.rfind("shell_", 0) == 0 && e.path().extension() == ".model") {
                    deepest = std::max(deepest, std::stoi(name.substr(6, name.size() - 12)));
                }
            }
            if (deepest >= 0) {
                // Labels first: if they cannot be restored the run must stop.
                // Continuing without them would train every already-swept
                // horizon back toward the baseline, which is strictly worse
                // than starting over.
                if (!std::filesystem::exists(labels_path)) {
                    throw std::runtime_error(
                        "found shell_" + std::to_string(deepest) + ".model but no labels.bin — "
                        "the swept labels are unrecoverable, so resuming would undo the sweep. "
                        "Start a fresh --out.");
                }
                read_labels(labels_path, fingerprint, horizons, buffer);
                int s = 0; double t = 0.0, ep = 0.0;
                student.load_checkpoint((out / ("shell_" + std::to_string(deepest))).string(),
                                        s, t, ep, true);
                start_shell = deepest + 1;
                std::cout << "Resuming at D_" << start_shell << ": restored weights from shell_"
                          << deepest << " and " << total << " labels\n";
                // Prior shells' rows stay in the report; anything at or past the
                // restart point is about to be recomputed and would otherwise
                // appear twice.
                if (std::filesystem::exists(out / "sweep_report.json")) {
                    const Json prior = endgame_tool::load_json(out / "sweep_report.json");
                    if (prior.contains("shells")) {
                        for (const Json& row : prior.at("shells")) {
                            if (row.at("shell").get<int>() < start_shell) {
                                report["shells"].push_back(row);
                            }
                        }
                    }
                    if (prior.contains("initial_holdout_mae")) {
                        report["initial_holdout_mae"] = prior.at("initial_holdout_mae");
                    }
                    report["resumed_at"].push_back(start_shell);
                }
                std::cout << "Held-out exact MAE at restart: ";
                Json restart = score_holdout();
                double sum = 0.0; int n = 0;
                for (auto it = restart.begin(); it != restart.end(); ++it) {
                    sum += it.value().at("mae").get<double>(); ++n;
                }
                std::cout << std::fixed << std::setprecision(5) << (sum / n) << "\n" << std::flush;
            }
        }

        const auto started = std::chrono::steady_clock::now();
        for (int shell = start_shell; shell <= opt.backup_to; ++shell) {
            // Freeze, back up this shell's slice, write the labels in place.
            student.wait_until_step_complete();
            const std::filesystem::path frozen = out / "teacher_tmp";
            student.save_checkpoint(frozen.string(), 0, 0.0, 0.0);
            teacher.load_weights(frozen.string());
            teacher.model_mut().eval();

            std::vector<Entry>& slice = buffer[shell];
            double move_sum = 0.0;
            // Chunked: children per position run ~20 at D_7 to ~390 at D_150,
            // so backing up a whole 30k slice in one allocation would ask for
            // tens of GB at depth.
            for (size_t begin = 0; begin < slice.size(); begin += opt.backup_chunk) {
                const size_t end =
                    std::min(slice.size(), begin + static_cast<size_t>(opt.backup_chunk));
                const size_t span = end - begin;
                std::vector<int> off(span), cnt(span);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(slice[begin + j].board, ctx);
                    GameState live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<Yams1v1>(live, ctx, tables, local);
                    cnt[j] = local.request_count;
                });
                int rows = 0;
                for (size_t j = 0; j < span; ++j) { off[j] = rows; rows += cnt[j]; }
                std::vector<float> pooled(static_cast<size_t>(rows) * Yams1v1::kTensorSize);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(slice[begin + j].board, ctx);
                    GameState live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<Yams1v1>(live, ctx, tables, local);
                    for (int c = 0; c < local.request_count; ++c) {
                        const auto child = exact_make_canonical_afterstate<Yams1v1>(
                            slice[begin + j].board, ctx, local.requests[c]);
                        encode(child.board, child.perspective_player, tables,
                               Yams1v1::kTensorSize,
                               pooled.data() +
                                   static_cast<size_t>(off[j] + c) * Yams1v1::kTensorSize);
                    }
                });
                const auto child_vals =
                    forward_rows(teacher.model_mut(), device, pooled, rows, cfg.input_size);
                std::vector<double> backed(span);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(slice[begin + j].board, ctx);
                    GameState live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<Yams1v1>(live, ctx, tables, local);
                    for (int c = 0; c < local.request_count; ++c) {
                        local.evs[c] = child_vals[off[j] + c];
                    }
                    backed[j] = std::clamp(
                        1.0 - solver_compute_pre_roll_ev<Yams1v1>(slice[begin + j].board, ctx,
                                                                  tables, local),
                        0.0, 1.0);
                });
                for (size_t j = 0; j < span; ++j) {
                    move_sum += std::abs(backed[j] - slice[begin + j].target);
                    slice[begin + j].target = backed[j];
                }
            }
            const double mean_move = move_sum / static_cast<double>(slice.size());

            // Training round. Every batch spans all horizons -- this is the
            // whole point, and the reason the previous approach drifted.
            double last_loss = 0.0;
            // Seeded per shell rather than carried across the loop, so a
            // resumed run draws the same batches an uninterrupted one would.
            // Without this, resuming silently changes the training stream from
            // that point on and the two runs are no longer comparable.
            std::mt19937_64 batch_rng(opt.seed * 0x9E3779B97F4A7C15ULL +
                                      static_cast<uint64_t>(shell));
            for (int s = 1; s <= opt.steps_per_round; ++s) {
                for (int i = 0; i < opt.batch_size; ++i) {
                    const int h = horizons[pick_h(batch_rng)];
                    const std::vector<Entry>& list = buffer[h];
                    const size_t idx = batch_rng() % list.size();
                    std::memcpy(batch_states.data() + static_cast<size_t>(i) * cfg.input_size,
                                states.data() + (offset[h] + idx) * cfg.input_size,
                                static_cast<size_t>(cfg.input_size) * sizeof(float));
                    batch_targets[static_cast<size_t>(i)] = list[idx].target;
                }
                const double loss = student.train_step(batch_states.data(), batch_targets.data(),
                                                       opt.batch_size);
                if (!std::isnan(loss)) last_loss = loss;
            }

            Json entry{{"shell", shell},
                       {"positions", slice.size()},
                       {"backup_move", mean_move},
                       {"train_loss", last_loss}};
            std::cout << "D_" << shell << "  move " << std::fixed << std::setprecision(5)
                      << mean_move << "  loss " << last_loss;
            if ((shell - opt.shell_from) % opt.eval_every_shells == 0 || shell == opt.shell_to) {
                student.wait_until_step_complete();
                Json scores = score_holdout();
                entry["holdout_mae"] = scores;
                double sum = 0.0; int n = 0;
                for (auto it = scores.begin(); it != scores.end(); ++it) {
                    sum += it.value().at("mae").get<double>(); ++n;
                }
                std::cout << "  | held-out exact MAE " << (sum / n);
            }
            std::cout << "\n" << std::flush;
            report["shells"].push_back(std::move(entry));

            student.wait_until_step_complete();
            // Labels BEFORE the checkpoint, deliberately. A crash in between
            // then leaves labels one shell ahead of the weights, and the resume
            // re-backs-up that shell from the same teacher and gets the same
            // answer -- idempotent. The reverse order would leave a shell whose
            // backup is lost for good while the sweep marches past it.
            write_labels(labels_path, fingerprint, horizons, buffer);
            student.save_checkpoint((out / ("shell_" + std::to_string(shell))).string(),
                                    0, 0.0, 0.0);
            endgame_tool::write_json_atomic(out / "sweep_report.json", report);

            if (g_stop.load(std::memory_order_relaxed)) {
                std::cout << "\nStopped after D_" << shell << " on signal. Resume with the same "
                          << "arguments plus --resume.\n";
                report["stopped_after_shell"] = shell;
                endgame_tool::write_json_atomic(out / "sweep_report.json", report);
                return 0;
            }
        }

        report["wall_seconds"] =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        report["final_holdout_mae"] = score_holdout();
        endgame_tool::write_json_atomic(out / "sweep_report.json", report);
        std::filesystem::remove(out / "teacher_tmp.model");
        std::filesystem::remove(out / "teacher_tmp.optimizer");
        std::cout << "\nWrote " << out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_sweep: " << error.what() << "\n";
        return 1;
    }
}
