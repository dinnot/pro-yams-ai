// ---------------------------------------------------------------------------
// endgame_sweep_2v2 — the 1v1 sweep, applied to the four-seat game.
//
// DERIVED FROM endgame_sweep.cc, deliberately, rather than reimplemented: the
// buffer/backup/training loop, labels.bin persistence, buffer fingerprinting,
// chunked backup and resume semantics were all debugged over a long day and
// are the parts most expensive to get wrong. Only the FRONT END differs — it
// reads the POD position file written by endgame_gen_2v2 instead of the corpus
// pools, because CorpusRecord embeds a Yams1v1 board (see
// endgame_position_file_2v2.h for why that route was not taken).
//
// Scale differences that matter: 312 cells rather than 156, so 311 horizons
// instead of 155, and a 2126-wide tensor rather than 986. The buffer is
// therefore ~4.4x the bytes per position-per-horizon, and
// --positions-per-horizon has to be correspondingly smaller to fit in RAM.
// ---------------------------------------------------------------------------
// Original header follows.
//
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

#include "tools/endgame_position_file_2v2.h"
#include "tools/endgame_sampling.h"
#include "endgame/exact_solver.h"
#include "endgame/value_perspective.h"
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

using endgame_tool::Json;

using G = Yams2v2;

// The position file's record, as the buffer builder wants it.
struct PoolRecord {
    BoardStateT<G> board{};
    int8_t perspective_player = 0;
    int horizon = 0;
    double target = 0.5;
    bool exact = false;
    uint64_t game_id = 0;
    uint64_t root_id = 0;
    uint8_t origin = 0;
};

constexpr int kMaxForwardRows = 65536;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string positions;
    std::string out;
    int positions_per_horizon = 5000;
    // Separate, larger cap for the exact-labelled horizons. 0 = unlimited.
    int exact_cap = 40000;
    int shell_from = 9;
    // Horizons at or below this keep exact V* permanently. Derived from
    // --shell-from rather than fixed, because the exact frontier moves: the
    // K=7 pool made D_1..D_6 dense and the K=8 pools make D_7 dense too, at
    // which point the sweep should start at 8 and hold exact through 7.
    int exact_through = -1;   // -1 = shell_from - 1
    int shell_to = 311;
    // Last shell to BACK UP. The buffer always spans 1..shell_to; this bounds
    // only the sweep loop. They are different concepts, and conflating them
    // cost a whole experiment: lowering shell_to to "sweep less" also shrinks
    // the TRAINING DISTRIBUTION to those horizons, so the network never sees a
    // midgame position and catastrophically forgets — which reads as the sweep
    // being more damaging when it is really a starved buffer. -1 = shell_to.
    int backup_to = -1;
    // Null control: seed EVERY horizon from the baseline network (no exact
    // labels anywhere) and never back anything up, so training sees only the
    // network's own opinions. Isolates "does fine-tuning on this buffer at all
    // degrade the network" from anything the endgame labels contribute.
    bool retention_only = false;
    // Keep exact anchors, perform NO backups. Distinct from --retention-only,
    // which also replaces the exact labels with baseline predictions. This is
    // the control the earlier "supervised" run claimed to be but was not: that
    // run used --backup-to 8, which still backs D_8 up once.
    bool no_backup = false;
    bool allow_incomplete = false;
    // Use only the first N games of the corpus. Lets one large generation serve
    // several diversity points: batch coverage is set by the number of distinct
    // GAMES, not by record count, so this is the knob that actually varies the
    // thing that binds. 0 = use everything.
    uint64_t max_games = 0;
    // Share of each swept shell drawn from counterfactual siblings rather than
    // states the baseline chose. Default matches 1v1's REALIZED mix (46.8/53.2).
    //
    // 1v1 never enforced a ratio -- it topped candidates up to
    // positions_per_horizon * 2 and got 53.2% because its pool happened to hold
    // ~27,675 on-policy against a 60,000 threshold. That RULE cannot be
    // transplanted: 2v2's pool holds 20,000 against the same 20,000 threshold,
    // so the identical rule yields ZERO counterfactuals, which is precisely the
    // corpus that lost 115 ELO. Matching the realized mix is the faithful
    // reading of "do what worked in 1v1"; matching the rule is not.
    //
    // The exact tail is untouched by this: there every legal sibling is
    // retained, which is genuinely natural (~84% counterfactual in 2v2 at 6.4
    // actions/root, ~92% in 1v1).
    double counterfactual_share = 0.532;
    int steps_per_round = 400;
    int batch_size = 8192;
    int eval_every_shells = 10;
    int tensor_threads = std::max(1u, std::thread::hardware_concurrency());
    int backup_chunk = 1024;
    double learning_rate = 1e-4;
    double holdout_fraction = 0.2;
    // Maximum exact scoring records retained per horizon. The split remains
    // game-level; this cap is applied only after held-out games are chosen.
    // 0 means unlimited.
    int holdout_cap = 20000;
    uint64_t seed = 1701;
    bool lucky_yams = true;
    bool rule_choice_set = false;
    bool resume = false;
};

void usage() {
    std::cout
        << "endgame_sweep_2v2 — outward propagation over a fixed all-horizon buffer\n\n"
        << "Required:\n"
        << "  --checkpoint STEM         starting network (also seeds horizons >= shell-from)\n"
        << "  --positions FILE          position file from endgame_gen_2v2\n"
        << "  --out DIR                 new output directory\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH    default checkpoint-dir/config.yaml\n"
        << "  --positions-per-horizon N buffer depth per horizon, default 5000\n"
        << "  --exact-cap N             buffer depth for exact horizons, default 40000;\n"
        << "                            0 = take every exact record\n"
        << "  --shell-from K            first shell to back up, default 9\n"
        << "  --exact-through K         hold exact V* permanently at horizons <= K,\n"
        << "                            default --shell-from minus 1\n"
        << "  --shell-to K              last shell IN THE BUFFER, default 311\n"
        << "  --counterfactual-share F  share of each swept shell drawn from sibling\n"
        << "                            actions rather than chosen states, default 0.532\n"
        << "                            (1v1's realized mix; its RULE yields 0 here)\n"
        << "  --max-games N             use only the first N games of the corpus\n"
        << "  --no-backup               keep exact anchors, perform zero backups\n"
        << "  --retention-only          null control: baseline labels everywhere,\n"
        << "                            no exact labels, no backups\n"
        << "  --backup-to K             last shell to back up, default --shell-to;\n"
        << "                            lower it to shrink the SWEPT region without\n"
        << "                            shrinking the training distribution\n"
        << "  --steps-per-round N       training steps between shells, default 400\n"
        << "  --batch-size N            default 8192\n"
        << "  --learning-rate X         default 0.0001\n"
        << "  --eval-every-shells N     score held-out exact labels, default 10\n"
        << "  --holdout-fraction X      exact records reserved for scoring, default 0.2\n"
        << "  --holdout-cap N           exact scoring records per horizon, default 20000;\n"
        << "                            0 = unlimited\n"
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
        else if (arg == "--positions") opt.positions = next("--positions");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--positions-per-horizon") opt.positions_per_horizon = std::stoi(next("--positions-per-horizon"));
        else if (arg == "--exact-cap") opt.exact_cap = std::stoi(next("--exact-cap"));
        else if (arg == "--shell-from") opt.shell_from = std::stoi(next("--shell-from"));
        else if (arg == "--exact-through") opt.exact_through = std::stoi(next("--exact-through"));
        else if (arg == "--shell-to") opt.shell_to = std::stoi(next("--shell-to"));
        else if (arg == "--backup-to") opt.backup_to = std::stoi(next("--backup-to"));
        else if (arg == "--retention-only") opt.retention_only = true;
        else if (arg == "--no-backup") opt.no_backup = true;
        else if (arg == "--allow-incomplete-corpus") opt.allow_incomplete = true;
        else if (arg == "--max-games") opt.max_games = std::stoull(next("--max-games"));
        else if (arg == "--counterfactual-share") opt.counterfactual_share = std::stod(next("--counterfactual-share"));
        else if (arg == "--steps-per-round") opt.steps_per_round = std::stoi(next("--steps-per-round"));
        else if (arg == "--batch-size") opt.batch_size = std::stoi(next("--batch-size"));
        else if (arg == "--learning-rate") opt.learning_rate = std::stod(next("--learning-rate"));
        else if (arg == "--eval-every-shells") opt.eval_every_shells = std::stoi(next("--eval-every-shells"));
        else if (arg == "--holdout-fraction") opt.holdout_fraction = std::stod(next("--holdout-fraction"));
        else if (arg == "--holdout-cap") opt.holdout_cap = std::stoi(next("--holdout-cap"));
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
    if (opt.checkpoint.empty() || opt.positions.empty() || opt.out.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --positions, --out and a Lucky Yams rule are required");
    }
    if (opt.exact_through < 0) opt.exact_through = opt.shell_from - 1;
    if (opt.backup_to < 0) opt.backup_to = opt.shell_to;
    if (opt.backup_to > opt.shell_to || opt.backup_to < opt.shell_from) {
        throw std::runtime_error("--backup-to must lie between --shell-from and --shell-to");
    }
    if (opt.exact_through >= opt.shell_from) {
        throw std::runtime_error("--exact-through must be below --shell-from");
    }
    if (opt.shell_to < opt.shell_from || opt.shell_to >= G::kTotalCells ||
        opt.positions_per_horizon < 1 || opt.steps_per_round < 1 || opt.batch_size < 4 ||
        opt.learning_rate <= 0.0 || opt.holdout_fraction < 0.0 || opt.holdout_fraction > 0.5 ||
        opt.holdout_cap < 0) {
        throw std::runtime_error("sweep arguments are out of range");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct Entry {
    uint64_t game_id = 0;
    uint64_t root_id = 0;
    bool counterfactual = false;
    BoardStateT<G> board{};
    int8_t perspective_player = 0;
    double target = 0.5;
    // Whether `target` is exact V* rather than a network's opinion. Only these
    // may enter the held-out scoring set -- scoring a baseline-labelled
    // position as if it were truth would report a number that means nothing.
    bool exact = false;
};

void encode(const BoardStateT<G>& board, int perspective, const PrecomputedTables& tables,
            int width, float* out) {
    GameContextT<G> ctx;
    rebuild_context_from_board<G>(board, ctx);
    std::array<float, G::kTensorSize> full{};
    generate_tensor<G>(board, ctx, perspective, tables, full.data());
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
            const_cast<float*>(rows.data()) + static_cast<size_t>(begin) * G::kTensorSize,
            {take, G::kTensorSize}, torch::kFloat32);
        if (input_width < G::kTensorSize) t = t.slice(1, 0, input_width).contiguous();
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
                            int input_size) {
    // FNV-1a over the option bytes; a hash collision here would need a
    // deliberate effort and the per-horizon counts are checked separately.
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](const void* data, size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    };
    auto mix_i = [&mix](int64_t v) { mix(&v, sizeof(v)); };
    mix(pool_identity.data(), pool_identity.size());
    mix_i(opt.positions_per_horizon);
    mix_i(opt.exact_cap);
    mix_i(opt.shell_from);
    mix_i(opt.exact_through);
    mix_i(opt.shell_to);
    mix_i(opt.backup_to);
    mix_i(opt.retention_only ? 1 : 0);
    mix_i(opt.no_backup ? 1 : 0);
    mix(&opt.max_games, sizeof(opt.max_games));
    mix(&opt.counterfactual_share, sizeof(opt.counterfactual_share));
    mix_i(opt.steps_per_round);
    mix_i(opt.batch_size);
    mix(&opt.learning_rate, sizeof(opt.learning_rate));
    mix_i(opt.backup_chunk);
    mix_i(input_size);
    mix(&opt.seed, sizeof(opt.seed));
    mix(&opt.holdout_fraction, sizeof(opt.holdout_fraction));
    mix_i(opt.holdout_cap);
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
        const endgame_tool::BaselineContract baseline =
            endgame_tool::validate_baseline_contract<G>(opt.baseline_config, cfg);
        if (baseline.lucky_yams && *baseline.lucky_yams != opt.lucky_yams) {
            throw std::runtime_error(
                "requested Lucky Yams rule differs from the baseline YAML");
        }
        const std::string checkpoint_hash =
            endgame_tool::file_hash(opt.checkpoint + ".model");
        const std::string baseline_config_hash =
            endgame_tool::file_hash(opt.baseline_config);
        if (checkpoint_hash.size() != 16 || baseline_config_hash.size() != 16) {
            throw std::runtime_error("internal error: provenance hash is not 16 hex digits");
        }
        const torch::Device device =
            torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        // A sweep is a new optimisation run. Restoring the baseline's Adam
        // moments (and its decayed LR) silently couples the experiment to the
        // baseline training history and used to make --learning-rate a no-op.
        // Resume checkpoints below still restore optimizer state strictly.
        cfg.learning_rate = opt.learning_rate;
        ModelTrainer student(cfg, device);
        student.load_weights(opt.checkpoint);
        ModelTrainer teacher(cfg, device);
        teacher.load_weights(opt.checkpoint);
        teacher.model_mut().eval();

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        // One position file, written by endgame_gen_2v2 from a single network
        // and seed, so there is no cross-pool identity to reconcile — the
        // checks the 1v1 sweep performs (same baseline, same rules, same split
        // seed) are satisfied by construction here.
        std::vector<PoolRecord> pool_records;
        std::string identity;
        endgame2v2::PositionFileHeader corpus_header;
        {
            std::ifstream is(opt.positions, std::ios::binary);
            if (!is) throw std::runtime_error("cannot read " + opt.positions);
            endgame2v2::PositionFileHeader header;
            is.read(reinterpret_cast<char*>(&header), sizeof(header));
            if (!is) throw std::runtime_error("cannot read " + opt.positions);
            if (header.magic == endgame2v2::kPositionFileMagicV2) {
                throw std::runtime_error(
                    opt.positions + " is a v2 position file: it was generated with a pooled "
                    "inference stride bug (rows viewed at input_size 2126 while written at "
                    "kTensorSize 2174), so every row after the first in each batch was "
                    "mis-aligned and the recorded games are not the games the network would "
                    "have played. Regenerate with the fixed endgame_gen_2v2.");
            }
            if (header.magic == endgame2v2::kPositionFileMagicV1) {
                throw std::runtime_error(
                    opt.positions + " is a v1 position file: it records only the afterstate "
                    "the baseline SELECTED, with no sibling actions. Training on that "
                    "constrains the ranking at one point per decision and produced a network "
                    "115 ELO worse despite better endgame MAE. Regenerate with endgame_gen_2v2.");
            }
            if (header.magic == endgame2v2::kPositionFileMagicV3) {
                throw std::runtime_error(
                    opt.positions + " is a v3 position file: its inference stride is fixed, "
                    "but it does not record checkpoint/rule/tensor provenance or a payload "
                    "digest. Regenerate with the provenance-complete generator.");
            }
            if (header.magic != endgame2v2::kPositionFileMagic) {
                throw std::runtime_error(opt.positions + " is not a 2v2 position file");
            }
            if (header.schema_version != endgame2v2::kPositionFileSchemaVersion ||
                header.header_size != sizeof(header)) {
                throw std::runtime_error(opt.positions +
                    " has an unsupported or internally inconsistent header layout");
            }
            if (header.corpus_digest == 0 ||
                endgame2v2::compute_corpus_digest(header) != header.corpus_digest) {
                throw std::runtime_error(opt.positions +
                    " corpus digest does not match its provenance header");
            }
            if (header.rules_version != endgame2v2::kRulesVersion ||
                header.lucky_yams > 1 ||
                static_cast<bool>(header.lucky_yams) != opt.lucky_yams) {
                throw std::runtime_error(opt.positions +
                    " was generated under a different or unsupported rules contract");
            }
            if (header.tensor_version != static_cast<uint32_t>(cfg.tensor_version) ||
                header.tensor_width != static_cast<uint32_t>(cfg.input_size)) {
                throw std::runtime_error(opt.positions +
                    " tensor version/width does not match the sweep checkpoint");
            }
            if (header.checkpoint_hash[16] != '\0' ||
                header.baseline_config_hash[16] != '\0' ||
                std::string(header.checkpoint_hash) != checkpoint_hash ||
                std::string(header.baseline_config_hash) != baseline_config_hash) {
                throw std::runtime_error(opt.positions +
                    " was not generated by this checkpoint and baseline configuration");
            }
            // Structural validation, all of it required rather than advisory.
            // A corpus is expensive and a subtly wrong one costs far more than
            // a missing one, as this project has now demonstrated twice.
            if (header.requested_games == 0) {
                throw std::runtime_error(
                    opt.positions + " declares requested_games = 0, so it predates provenance "
                    "tracking and its completeness cannot be established. Regenerate.");
            }
            if (header.requested_games != header.completed_games && !opt.allow_incomplete) {
                throw std::runtime_error(
                    opt.positions + " is incomplete: " + std::to_string(header.completed_games) +
                    " of " + std::to_string(header.requested_games) +
                    " games finished. An interrupted generation is not a smaller corpus.");
            }
            if (header.solver_failures > 0 && !opt.allow_incomplete) {
                throw std::runtime_error(
                    opt.positions + " records " + std::to_string(header.solver_failures) +
                    " failed solves: those decisions contributed no complete action set, so "
                    "the ranking data is silently thinner than it looks. Regenerate, or pass "
                    "--allow-incomplete-corpus if that is genuinely acceptable.");
            }
            if (header.total_cells != static_cast<uint32_t>(G::kTotalCells)) {
                throw std::runtime_error("position file was written for a different board");
            }
            // Fail closed. The generator now writes .partial and renames only
            // on success, so a zero or inconsistent record_count means the file
            // is not what it claims. Silently falling back to the byte count
            // would train on a truncated corpus that looks fine.
            const auto bytes = std::filesystem::file_size(opt.positions);
            const uint64_t by_size =
                (bytes - sizeof(header)) / sizeof(endgame2v2::PositionRecord);
            // Exact size, not a floored record count: a trailing partial
            // record would otherwise be silently dropped and the file would
            // look consistent.
            const uint64_t exact_bytes =
                sizeof(header) + header.record_count * sizeof(endgame2v2::PositionRecord);
            if (bytes != exact_bytes) {
                throw std::runtime_error(
                    opt.positions + " has " + std::to_string(bytes) + " bytes but its header "
                    "implies exactly " + std::to_string(exact_bytes) +
                    ": truncated, appended to, or written by a different layout.");
            }
            const uint64_t count = header.record_count;
            if (count == 0 || count != by_size) {
                throw std::runtime_error(
                    opt.positions + " is incomplete: header says " + std::to_string(count) +
                    " records, file holds " + std::to_string(by_size) +
                    ". An interrupted generation leaves no usable corpus; regenerate.");
            }
            pool_records.reserve(static_cast<size_t>(count));
            std::vector<endgame2v2::PositionRecord> chunk(65536);
            uint64_t read_total = 0;
            uint64_t payload_digest = endgame2v2::kFnv1aOffset;
            while (read_total < count) {
                const uint64_t want = std::min<uint64_t>(chunk.size(), count - read_total);
                is.read(reinterpret_cast<char*>(chunk.data()),
                        static_cast<std::streamsize>(want * sizeof(endgame2v2::PositionRecord)));
                if (!is) throw std::runtime_error("position file truncated");
                payload_digest = endgame2v2::digest_bytes(
                    payload_digest, chunk.data(),
                    static_cast<size_t>(want) * sizeof(endgame2v2::PositionRecord));
                for (uint64_t i = 0; i < want; ++i) {
                    const auto& r = chunk[static_cast<size_t>(i)];
                    if (opt.max_games != 0 && r.game_id > opt.max_games) continue;
                    PoolRecord out;
                    out.board = r.board;
                    out.perspective_player = r.perspective_player;
                    out.horizon = static_cast<int>(r.horizon);
                    out.target = r.target;
                    out.exact = r.exact != 0;
                    out.game_id = r.game_id;
                    out.root_id = r.root_id;
                    out.origin = r.origin;
                    pool_records.push_back(out);
                }
                read_total += want;
            }
            if (payload_digest != header.payload_digest) {
                throw std::runtime_error(
                    opt.positions + " payload digest mismatch: expected " +
                    endgame_tool::hex_u64(header.payload_digest) + ", got " +
                    endgame_tool::hex_u64(payload_digest));
            }
            identity = checkpoint_hash + "|" + endgame_tool::hex_u64(header.corpus_digest) +
                       "|K" + std::to_string(header.exact_through) +
                       "|S" + std::to_string(header.sibling_through);
            corpus_header = header;
            if (static_cast<int>(header.exact_through) < opt.exact_through) {
                throw std::runtime_error(
                    "--exact-through " + std::to_string(opt.exact_through) +
                    " exceeds the file's exact frontier (" +
                    std::to_string(header.exact_through) + "): those labels do not exist");
            }
            std::cout << "  " << opt.positions << ": " << pool_records.size()
                      << " positions, complete sibling groups through D_" << header.sibling_through
                      << ", exact through D_" << header.exact_through << " ("
                      << header.root_count << " groups)\n";
        }
        std::cout << "Position file holds " << pool_records.size() << " records\n" << std::flush;
        // Computed here, while the pool identity and batch ids are in hand, and
        // checked on resume before any label is trusted.
        const uint64_t fingerprint =
            buffer_fingerprint(opt, identity, cfg.input_size);

        std::mt19937_64 rng(opt.seed);

        // -------------------------------------------------------------------
        // Buffer: m positions at every horizon. Exact values below
        // opt.exact_through, everything above seeded from the baseline network.
        // A slice of the exact records is withheld entirely for scoring.
        // -------------------------------------------------------------------
        std::map<int, std::vector<Entry>> buffer;
        std::map<int, std::vector<Entry>> holdout;
        // Split by GAME, not by record. Siblings of one decision are near
        // duplicates of each other, so a record split leaks the answer into the
        // holdout and the honest-test MAE measures memorisation.
        std::set<uint64_t> holdout_games;
        {
            std::set<uint64_t> all_games;
            for (const PoolRecord& r : pool_records) {
                if (r.game_id != 0) all_games.insert(r.game_id);
            }
            std::vector<uint64_t> gv(all_games.begin(), all_games.end());
            std::mt19937_64 split_rng(opt.seed ^ 0xA5A5A5A5A5A5A5A5ULL);
            std::shuffle(gv.begin(), gv.end(), split_rng);
            const size_t take = static_cast<size_t>(opt.holdout_fraction *
                                                    static_cast<double>(gv.size()));
            holdout_games.insert(gv.begin(), gv.begin() + std::min(take, gv.size()));
            std::cout << "Holdout split by game: " << holdout_games.size() << " of "
                      << gv.size() << " games reserved\n";
        }
        {
            std::map<int, std::vector<Entry>> candidates;
            for (const PoolRecord& record : pool_records) {
                const int h = record.horizon;
                if (h < 1 || h > opt.shell_to) continue;
                Entry e;
                e.game_id = record.game_id;
                e.root_id = record.root_id;
                e.board = record.board;
                e.perspective_player = record.perspective_player;
                e.target = record.target;
                e.exact = record.exact;
                e.counterfactual =
                    record.origin == static_cast<uint8_t>(endgame2v2::Origin::kSibling);
                if (holdout_games.count(record.game_id) != 0) {
                    // Exact records from a held-out game are the scoring set;
                    // its non-exact records are simply discarded so no position
                    // from a held-out game ever enters training.
                    if (record.exact) holdout[h].push_back(e);
                    continue;
                }
                if (h <= opt.exact_through || h == opt.shell_from) {
                    // Exact records here are either permanent labels or (at the
                    // first swept shell) the honest held-out test set.
                    if (record.exact) candidates[h].push_back(e);
                    else if (h > opt.exact_through) candidates[h].push_back(e);
                } else {
                    candidates[h].push_back(e);
                }
            }

            // Limit scoring memory and evaluation cost without weakening the
            // game-level isolation above. A per-horizon RNG makes the retained
            // set reproducible and prevents changing one horizon's population
            // from perturbing every later horizon.
            if (opt.holdout_cap > 0) {
                for (auto& [h, list] : holdout) {
                    std::mt19937_64 holdout_rng(
                        opt.seed ^ 0x484f4c444f555455ULL ^ static_cast<uint64_t>(h));
                    std::shuffle(list.begin(), list.end(), holdout_rng);
                    const size_t cap = static_cast<size_t>(opt.holdout_cap);
                    if (list.size() > cap) list.resize(cap);
                }
            }

            // Index parents by horizon in ONE pass. The previous code rescanned
            // the whole corpus for every shell -- O(shells x records), which is
            // 1.3e9 comparisons at 12k games and 8.2e9 at 80k, single-threaded
            // and paid on every sweep rather than once.
            std::map<int, std::vector<const PoolRecord*>> parents_by_horizon;
            for (const PoolRecord& record : pool_records) {
                if (holdout_games.count(record.game_id) != 0) continue;
                parents_by_horizon[record.horizon].push_back(&record);
            }

            // Counterfactual children of the shell above. These are not an
            // optional top-up: the network picks moves by RANKING an action
            // set, so a buffer of only the states the old policy CHOSE
            // constrains the ranking at one point per turn and lets every
            // rejected alternative drift. In 1v1 ~92% of the exact decision
            // data is counterfactual.
            //
            // The previous gate skipped generation whenever on-policy
            // candidates already reached positions_per_horizon * 2 — which the
            // 2v2 pool hit EXACTLY (20,000 vs 2 x 10,000), so no children were
            // ever produced and every shell was chosen-states-only. Instead of
            // gating on the total, trim the on-policy side and top up to a
            // target counterfactual share.
            const double cf_share = std::clamp(opt.counterfactual_share, 0.0, 0.95);
            const double cf_share_final = cf_share;
            for (int h = opt.exact_through + 1; h <= opt.shell_to; ++h) {
                if (cf_share <= 0.0) continue;
                const size_t want_total = static_cast<size_t>(opt.positions_per_horizon) * 2;
                const size_t want_cf = static_cast<size_t>(cf_share * static_cast<double>(want_total));
                const size_t keep_onpolicy = want_total - want_cf;
                if (candidates[h].size() > keep_onpolicy) {
                    std::shuffle(candidates[h].begin(), candidates[h].end(), rng);
                    candidates[h].resize(keep_onpolicy);
                }
                auto pit = parents_by_horizon.find(h + 1);
                std::vector<const PoolRecord*> parents =
                    (pit == parents_by_horizon.end()) ? std::vector<const PoolRecord*>{}
                                                      : pit->second;
                // Shuffle, and take a bounded number of children per parent.
                // Walking parents in file order drew every counterfactual from
                // the first ~29 games: 50% by record count, near-zero root
                // diversity.
                std::shuffle(parents.begin(), parents.end(), rng);
                const size_t per_parent =
                    parents.empty() ? 0
                                    : std::max<size_t>(1, (want_cf + parents.size() - 1) /
                                                              parents.size());
                size_t added = 0;
                for (const PoolRecord* parent : parents) {
                    if (added >= want_cf) break;
                    GameContextT<G> ctx;
                    rebuild_context_from_board<G>(parent->board, ctx);
                    GameStateT<G> live{};
                    live.board = parent->board;
                    live.rolls_left = 2;
                    SolverBuffers scratch{};
                    solver_get_requests<G>(live, ctx, tables, scratch);
                    // Randomise the starting index: solver_get_requests emits
                    // actions in a deterministic order, so always taking c = 0
                    // would sample the same slot of every action set and bake in
                    // an ordering bias.
                    size_t from_this_parent = 0;
                    const int rc = scratch.request_count;
                    const int start = rc > 0 ? static_cast<int>(rng() % static_cast<uint64_t>(rc)) : 0;
                    for (int k = 0; k < rc && added < want_cf &&
                                    from_this_parent < per_parent; ++k) {
                        const int c = (start + k) % rc;
                        const auto child = exact_make_canonical_afterstate<G>(
                            parent->board, ctx, scratch.requests[c]);
                        Entry e;
                        e.board = child.board;
                        e.perspective_player = child.perspective_player;
                        e.game_id = parent->game_id;
                        e.counterfactual = true;
                        candidates[h].push_back(e);
                        ++added;
                        ++from_this_parent;
                    }
                }
                if (h == opt.exact_through + 1 || h == opt.shell_to) {
                    std::cout << "  D_" << h << ": " << keep_onpolicy << " on-policy + "
                              << added << " counterfactual\n";
                }
            }
            for (auto& [h, list] : candidates) {
                std::shuffle(list.begin(), list.end(), rng);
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
                if (h <= opt.exact_through || cf_share_final <= 0.0) {
                    if (h <= opt.exact_through) {
                        buffer[h] = endgame_tool::sample_complete_groups(
                            list, cap, [](const Entry& e) { return e.root_id; });
                    } else {
                        for (size_t i = 0; i < list.size() && buffer[h].size() < cap; ++i) {
                            buffer[h].push_back(list[i]);
                        }
                    }
                } else {
                    // Explicit per-origin quotas. Shuffling a 50/50 candidate
                    // pool and taking the first N gives only an approximate
                    // ratio; the sweep should not have a sampling-noise knob
                    // where it means to have a design parameter.
                    const size_t target_size = std::min(cap, list.size());
                    const size_t want_cf_final = static_cast<size_t>(
                        cf_share_final * static_cast<double>(target_size));
                    buffer[h] = endgame_tool::sample_with_origin_quota(
                        list, cap, want_cf_final,
                        [](const Entry& e) { return e.counterfactual; });
                }
            }
        }

        pool_records.clear();
        pool_records.shrink_to_fit();

        // Realized composition, not the candidate pool: the quota sampler is
        // the thing that has to be right, and "200 on-policy + 200
        // counterfactual" describes what was available, not what was taken.
        {
            std::cout << "Realized buffer composition (share counterfactual, distinct games):\n";
            for (const int h : {opt.shell_from, opt.shell_from + 20,
                                (opt.shell_from + opt.shell_to) / 2, opt.shell_to}) {
                auto it = buffer.find(h);
                if (it == buffer.end() || it->second.empty()) continue;
                size_t cf = 0;
                std::set<uint64_t> src;
                for (const Entry& e : it->second) {
                    cf += e.counterfactual ? 1 : 0;
                    if (e.game_id != 0) src.insert(e.game_id);
                }
                std::cout << "  D_" << h << ": " << std::fixed << std::setprecision(3)
                          << (static_cast<double>(cf) / static_cast<double>(it->second.size()))
                          << " cf, " << src.size() << " distinct source games of "
                          << it->second.size() << " positions\n";
            }
        }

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
                if (!opt.retention_only && h <= opt.exact_through) continue;
                const size_t n = buffer[h].size();
                rows.resize(n * G::kTensorSize);
                parallel_for(n, opt.tensor_threads, [&](size_t i, SolverBuffers&) {
                    encode(buffer[h][i].board, buffer[h][i].perspective_player, tables,
                           G::kTensorSize, rows.data() + i * G::kTensorSize);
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
            holdout_rows[h].resize(list.size() * static_cast<size_t>(G::kTensorSize));
            parallel_for(list.size(), opt.tensor_threads, [&](size_t i, SolverBuffers&) {
                encode(list[i].board, list[i].perspective_player, tables,
                       G::kTensorSize, holdout_rows[h].data() + i * G::kTensorSize);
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
        report["schema_version"] = 2;
        report["tool"] = "endgame_sweep_2v2";
        report["git"] = endgame_tool::git_identity();
        report["input_checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        report["input_checkpoint_hash"] =
            Json{{"algorithm", "fnv1a64"}, {"value", checkpoint_hash}};
        report["baseline_config"] = std::filesystem::absolute(opt.baseline_config).string();
        report["baseline_config_hash"] =
            Json{{"algorithm", "fnv1a64"}, {"value", baseline_config_hash}};
        report["positions"] = std::filesystem::absolute(opt.positions).string();
        report["corpus"] = Json{
            {"schema_version", corpus_header.schema_version},
            {"corpus_digest", Json{{"algorithm", "fnv1a64"},
                                    {"value", endgame_tool::hex_u64(
                                         corpus_header.corpus_digest)}}},
            {"payload_digest", Json{{"algorithm", "fnv1a64"},
                                     {"value", endgame_tool::hex_u64(
                                          corpus_header.payload_digest)}}},
            {"checkpoint_hash", std::string(corpus_header.checkpoint_hash)},
            {"baseline_config_hash", std::string(corpus_header.baseline_config_hash)},
            {"tensor_version", corpus_header.tensor_version},
            {"tensor_width", corpus_header.tensor_width},
            {"rules_version", corpus_header.rules_version},
            {"lucky_yams", static_cast<bool>(corpus_header.lucky_yams)},
            {"seed", corpus_header.seed},
            {"cohort", corpus_header.cohort},
            {"solver_threads", corpus_header.solver_threads},
            {"inference_verified_games", corpus_header.inference_verified_games},
            {"exact_trajectory_verified_games",
             corpus_header.exact_trajectory_verified_games},
            {"policy_attribution_verified_games",
             corpus_header.policy_attribution_verified_games},
            {"inference_verified_turns", corpus_header.inference_verified_turns},
            {"attributed_policy_divergences",
             corpus_header.attributed_policy_divergences},
            {"inference_abs_tolerance", corpus_header.inference_abs_tolerance},
            {"policy_regret_tolerance", corpus_header.policy_regret_tolerance},
            {"max_inference_abs_delta", corpus_header.max_inference_abs_delta},
            {"max_policy_regret", corpus_header.max_policy_regret},
            {"decidedness_pruning", static_cast<bool>(corpus_header.decidedness_pruning)},
            {"requested_games", corpus_header.requested_games},
            {"completed_games", corpus_header.completed_games},
            {"record_count", corpus_header.record_count},
            {"root_count", corpus_header.root_count},
            {"solver_failures", corpus_header.solver_failures},
            {"sibling_through", corpus_header.sibling_through},
            {"exact_through", corpus_header.exact_through}};
        report["model"] = Json{{"game_variant", cfg.game_variant},
                                 {"tensor_version", cfg.tensor_version},
                                 {"input_width", cfg.input_size},
                                 {"architecture", cfg.architecture},
                                 {"hidden_layers", cfg.hidden_layers},
                                 {"hidden_width", cfg.hidden_width},
                                 {"output_activation", cfg.output_activation},
                                 {"loss_function", baseline.loss_function}};
        report["options"] = Json{
            {"positions_per_horizon", opt.positions_per_horizon},
            {"exact_cap", opt.exact_cap},
            {"shell_from", opt.shell_from},
            {"exact_through", opt.exact_through},
            {"shell_to", opt.shell_to},
            {"backup_to", opt.backup_to},
            {"retention_only", opt.retention_only},
            {"no_backup", opt.no_backup},
            {"allow_incomplete_corpus", opt.allow_incomplete},
            {"max_games", opt.max_games},
            {"counterfactual_share", opt.counterfactual_share},
            {"steps_per_round", opt.steps_per_round},
            {"batch_size", opt.batch_size},
            {"eval_every_shells", opt.eval_every_shells},
            {"tensor_threads", opt.tensor_threads},
            {"backup_chunk", opt.backup_chunk},
            {"learning_rate", opt.learning_rate},
            {"holdout_fraction", opt.holdout_fraction},
            {"holdout_cap", opt.holdout_cap},
            {"seed", opt.seed},
            {"lucky_yams", opt.lucky_yams},
            {"resume", opt.resume}};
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
            // Null control: leave every label as the baseline seeded it, so the
            // only thing this run does is train on the network's own opinions.
            const bool do_backup = !opt.retention_only && !opt.no_backup;
            if (do_backup) {
            // Chunked: children per position run ~20 at D_7 to ~390 at D_150,
            // so backing up a whole 30k slice in one allocation would ask for
            // tens of GB at depth.
            for (size_t begin = 0; begin < slice.size(); begin += opt.backup_chunk) {
                const size_t end =
                    std::min(slice.size(), begin + static_cast<size_t>(opt.backup_chunk));
                const size_t span = end - begin;
                std::vector<int> off(span), cnt(span);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContextT<G> ctx;
                    rebuild_context_from_board<G>(slice[begin + j].board, ctx);
                    GameStateT<G> live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<G>(live, ctx, tables, local);
                    cnt[j] = local.request_count;
                });
                int rows = 0;
                for (size_t j = 0; j < span; ++j) { off[j] = rows; rows += cnt[j]; }
                std::vector<float> pooled(static_cast<size_t>(rows) * G::kTensorSize);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContextT<G> ctx;
                    rebuild_context_from_board<G>(slice[begin + j].board, ctx);
                    GameStateT<G> live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<G>(live, ctx, tables, local);
                    for (int c = 0; c < local.request_count; ++c) {
                        const auto child = exact_make_canonical_afterstate<G>(
                            slice[begin + j].board, ctx, local.requests[c]);
                        encode(child.board, child.perspective_player, tables,
                               G::kTensorSize,
                               pooled.data() +
                                   static_cast<size_t>(off[j] + c) * G::kTensorSize);
                    }
                });
                const auto child_vals =
                    forward_rows(teacher.model_mut(), device, pooled, rows, cfg.input_size);
                std::vector<double> backed(span);
                parallel_for(span, opt.tensor_threads, [&](size_t j, SolverBuffers& local) {
                    GameContextT<G> ctx;
                    rebuild_context_from_board<G>(slice[begin + j].board, ctx);
                    GameStateT<G> live{};
                    live.board = slice[begin + j].board;
                    live.rolls_left = 2;
                    solver_get_requests<G>(live, ctx, tables, local);
                    for (int c = 0; c < local.request_count; ++c) {
                        local.evs[c] = child_vals[off[j] + c];
                    }
                    const double mover_value = solver_compute_pre_roll_ev<G>(
                        slice[begin + j].board, ctx, tables, local);
                    backed[j] = std::clamp(
                        endgame_value_for_player<G>(
                            mover_value,
                            slice[begin + j].board.current_player,
                            slice[begin + j].perspective_player),
                        0.0, 1.0);
                });
                for (size_t j = 0; j < span; ++j) {
                    move_sum += std::abs(backed[j] - slice[begin + j].target);
                    slice[begin + j].target = backed[j];
                }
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
