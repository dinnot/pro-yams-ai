// ---------------------------------------------------------------------------
// endgame_corpus_prep — shape a trainable corpus out of one or more raw pools.
//
// Generation and corpus preparation used to be one step, which meant that
// changing a pure filter (`--undecided-fraction`, `--min-horizon`) cost a full
// regeneration: 288 minutes and 92 solver core-hours for the 64k-game K=7 run.
// The split here follows the cost. Playing games and exact-solving them is slow
// and additive, so it lives in `endgame_exact_gen --pool-out` and its output is
// append-only. Filtering, deduplicating, balancing and splitting are seconds of
// work over a few million records, so they live here and are free to vary.
//
// A pool is raw on purpose: every shell down to terminal D_0, decided and
// undecided records alike, duplicates intact, both splits in one shard. Every
// choice this tool makes is therefore reversible without touching the solver.
//
// What still cannot vary, because it is baked into the games themselves: the
// baseline checkpoint (it is the policy that played them AND the source of the
// preservation targets), the ruleset, the split seed, and the solved frontier K
// — which can be narrowed here but never widened.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "endgame/corpus.h"
#include "endgame/decided_bound.h"
#include "engine/game_traits.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::CorpusShardMetadata;
using endgame::CorpusSplit;
using endgame::OriginKind;
using endgame::is_shell_target;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::vector<std::string> pools;
    std::string experiment_spec;
    std::string out;
    int min_horizon = 1;
    int max_horizon = -1;  // default: the pools' own frontier
    int preservation_per_game = -1;  // default: everything the pools hold
    double undecided_fraction = 0.85;
    // Optional per-shell targets, indexed by horizon. The natural undecided
    // fraction climbs steeply with depth (D_1 11%, D_6 55%), so one global
    // target distorts the shallow shells far more than the deep ones.
    std::map<int, double> undecided_fraction_by_horizon;
    // Data-scaling experiments: keep a deterministic fraction of the TRAIN
    // exact records and leave validation untouched, so best-achievable
    // validation KL can be compared across dataset sizes on one yardstick.
    double train_fraction = 1.0;
    bool deduplicate = true;
};

void usage() {
    std::cout
        << "endgame_corpus_prep — merge raw pools into a trainable corpus\n\n"
        << "Required:\n"
        << "  --pool DIR                 raw pool batch directory; repeatable\n"
        << "  --experiment-spec PATH     preflight JSON freezing trainer arguments\n"
        << "  --out DIR                  new corpus output directory\n\n"
        << "Options:\n"
        << "  --min-horizon N            shallowest shell, default 1 (skips terminal D_0)\n"
        << "  --max-horizon K            default: the pools' solved frontier\n"
        << "  --undecided-fraction X     undecided target, default 0.85 (0 disables); also\n"
        << "                             accepts per-shell 'h=x,h=y' e.g. 1=0.3,2=0.42\n"
        << "  --keep-duplicates          keep repeated positions (strict corpus for child closure)\n"
        << "  --preservation-per-game N  subsample preservation, default: keep all\n"
        << "  --train-fraction X         keep this fraction of train exact records,\n"
        << "                             default 1.0; validation is never subsampled\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--pool") opt.pools.push_back(next("--pool"));
        else if (arg == "--experiment-spec") opt.experiment_spec = next("--experiment-spec");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--min-horizon") opt.min_horizon = std::stoi(next("--min-horizon"));
        else if (arg == "--max-horizon") opt.max_horizon = std::stoi(next("--max-horizon"));
        else if (arg == "--undecided-fraction") {
            const std::string value = next("--undecided-fraction");
            if (value.find(',') == std::string::npos) {
                opt.undecided_fraction = std::stod(value);
            } else {
                // "h=x,h=y,..." — per-shell targets. Shells left out fall back
                // to --undecided-fraction's scalar value.
                size_t begin = 0;
                while (begin <= value.size()) {
                    const size_t comma = value.find(',', begin);
                    const std::string item = value.substr(
                        begin, comma == std::string::npos ? std::string::npos : comma - begin);
                    const size_t eq = item.find('=');
                    if (eq == std::string::npos) {
                        throw std::runtime_error(
                            "per-shell --undecided-fraction wants horizon=value pairs");
                    }
                    opt.undecided_fraction_by_horizon[std::stoi(item.substr(0, eq))] =
                        std::stod(item.substr(eq + 1));
                    if (comma == std::string::npos) break;
                    begin = comma + 1;
                }
            }
        }
        else if (arg == "--keep-duplicates") opt.deduplicate = false;
        else if (arg == "--preservation-per-game") opt.preservation_per_game = std::stoi(next("--preservation-per-game"));
        else if (arg == "--train-fraction") opt.train_fraction = std::stod(next("--train-fraction"));
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (opt.pools.empty() || opt.experiment_spec.empty() || opt.out.empty()) {
        throw std::runtime_error("--pool, --experiment-spec and --out are required");
    }
    if (opt.train_fraction <= 0.0 || opt.train_fraction > 1.0 ||
        opt.min_horizon < 0 || opt.undecided_fraction < 0.0 ||
        opt.undecided_fraction >= 1.0 ||
        (opt.preservation_per_game == 0 || opt.preservation_per_game < -1)) {
        throw std::runtime_error("prep counts are invalid");
    }
    return opt;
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

// ---------------------------------------------------------------------------
// Pool identity. Batches merge only if they describe the same experiment: the
// same policy played the games, the same rules scored them, and the same split
// function decided which games are held out. Anything looser silently mixes
// distributions or leaks the validation set.
// ---------------------------------------------------------------------------
struct PoolIdentity {
    std::string checkpoint_hash;
    std::string config_hash;
    bool lucky_yams = true;
    uint64_t split_seed = 0;
    int scoring_format_version = 0;
    int game_seed_scheme = 0;
};

bool operator==(const PoolIdentity& a, const PoolIdentity& b) {
    return a.checkpoint_hash == b.checkpoint_hash &&
           a.config_hash == b.config_hash && a.lucky_yams == b.lucky_yams &&
           a.split_seed == b.split_seed &&
           a.scoring_format_version == b.scoring_format_version &&
           a.game_seed_scheme == b.game_seed_scheme;
}

struct LoadedPool {
    std::filesystem::path dir;
    Json manifest;
    PoolIdentity identity;
    uint32_t batch_id = 0;
    int min_exact_horizon = 1;
    int max_exact_horizon = 0;
    uint64_t games = 0;
    std::vector<CorpusRecord> records;
};

PoolIdentity identity_of(const Json& manifest) {
    PoolIdentity id;
    id.checkpoint_hash =
        manifest.at("baseline").at("checkpoint_hash").at("value").get<std::string>();
    id.config_hash =
        manifest.at("baseline").at("config_hash").at("value").get<std::string>();
    id.lucky_yams = manifest.at("rules").at("lucky_yams").get<bool>();
    id.scoring_format_version =
        manifest.at("rules").at("scoring_format_version").get<int>();
    id.split_seed = manifest.at("seeds").at("split").get<uint64_t>();
    id.game_seed_scheme = manifest.at("batch").at("game_seed_scheme").get<int>();
    return id;
}

LoadedPool load_pool(const std::string& dir) {
    LoadedPool pool;
    pool.dir = dir;
    pool.manifest = endgame_tool::load_json(pool.dir / "pool_manifest.json");
    if (pool.manifest.value("schema_version", 0) !=
            endgame_tool::kManifestSchemaVersion ||
        pool.manifest.value("pool_schema_version", 0) !=
            endgame_tool::kPoolSchemaVersion ||
        pool.manifest.value("game_variant", 0) != 1) {
        throw std::runtime_error("unsupported pool manifest: " + dir);
    }
    pool.identity = identity_of(pool.manifest);
    pool.batch_id = pool.manifest.at("batch").at("batch_id").get<uint32_t>();
    pool.min_exact_horizon =
        pool.manifest.at("batch").value("min_exact_horizon", 1);
    pool.max_exact_horizon =
        pool.manifest.at("batch").at("max_exact_horizon").get<int>();
    pool.games = pool.manifest.at("batch").at("games").get<uint64_t>();

    endgame::CorpusReadRequirements requirements;
    requirements.game_variant = endgame::kCorpusGameVariant1v1;
    requirements.scoring_format_version =
        static_cast<uint32_t>(pool.identity.scoring_format_version);
    requirements.lucky_yams = pool.identity.lucky_yams;
    requirements.max_exact_horizon =
        static_cast<uint16_t>(pool.max_exact_horizon);
    for (const Json& shard : pool.manifest.at("pool").at("shards")) {
        const std::filesystem::path path =
            pool.dir / shard.at("path").get<std::string>();
        if (endgame_tool::file_hash(path) != shard.at("hash").get<std::string>()) {
            throw std::runtime_error("pool shard hash mismatch: " + path.string());
        }
        CorpusShard loaded = endgame::read_corpus_shard(path.string(), requirements);
        pool.records.insert(pool.records.end(),
                            std::make_move_iterator(loaded.records.begin()),
                            std::make_move_iterator(loaded.records.end()));
    }
    if (pool.records.empty()) throw std::runtime_error("pool holds no records: " + dir);
    return pool;
}

// ---------------------------------------------------------------------------
// Shaping
// ---------------------------------------------------------------------------
/// Byte-for-byte the order endgame_exact_gen uses, so a corpus prepped from one
/// pool is identical to the one the old single-shot path produced from the same
/// games — which is what makes the split safe to adopt. Game ids are globally
/// unique across batches, so this is a total order and the result does not
/// depend on the sequence the --pool flags were written in.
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

/// Keep at most `per_game` preservation records per originating game, in the
/// records' existing deterministic order. Pools are generated with a generous
/// preservation budget precisely so this can be tightened later.
size_t subsample_preservation(std::vector<CorpusRecord>& records, int per_game) {
    if (per_game < 0) return 0;
    std::unordered_map<uint64_t, int> kept;
    size_t dropped = 0;
    std::vector<CorpusRecord> out;
    out.reserve(records.size());
    for (CorpusRecord& record : records) {
        if (record.target_kind == TargetKind::kPreserveBaseline) {
            int& count = kept[record.origin_game_id];
            if (count >= per_game) {
                ++dropped;
                continue;
            }
            ++count;
        }
        out.push_back(std::move(record));
    }
    records = std::move(out);
    return dropped;
}

// Kept identical to endgame_exact_gen's so the two manifests stay diffable.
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

// Kept identical to endgame_exact_gen's, same reason as count_records.
Json exact_target_summary(const std::vector<CorpusRecord>& records) {
    uint64_t count = 0;
    uint64_t draws = 0;
    double sum = 0.0;
    Json histogram = Json::array();
    for (int i = 0; i < 10; ++i) histogram.push_back(0);
    for (const CorpusRecord& record : records) {
        if (!is_shell_target(record.target_kind)) continue;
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

// Kept identical to endgame_exact_gen's, same reason as count_records.
Json decided_summary(const std::vector<CorpusRecord>& records) {
    struct ShellCounts {
        uint64_t total = 0;
        uint64_t decided = 0;
        uint64_t saturated = 0;
    };
    std::map<uint16_t, ShellCounts> by_horizon;
    for (const CorpusRecord& record : records) {
        if (!is_shell_target(record.target_kind)) continue;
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

Json balance_json(const std::vector<endgame::ShellBalance>& balances) {
    Json out = Json::object();
    for (const endgame::ShellBalance& shell : balances) {
        const size_t total = shell.undecided + shell.decided_kept;
        out[std::to_string(shell.horizon)] = Json{
            {"undecided", shell.undecided},
            {"decided_before", shell.decided_before},
            {"decided_kept", shell.decided_kept},
            {"decided_dropped", shell.decided_before - shell.decided_kept},
            {"achieved_undecided_fraction",
             total == 0 ? 0.0
                        : static_cast<double>(shell.undecided) /
                              static_cast<double>(total)}};
    }
    return out;
}

Json validate_experiment_spec(const std::string& path, int min_horizon,
                              int max_horizon) {
    Json spec = endgame_tool::load_json(path);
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
        training.at("min_horizon").get<int>() != min_horizon ||
        training.at("max_horizon").get<int>() != max_horizon ||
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
    return spec;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options opt = parse_options(argc, argv);
        const Json source_git = endgame_tool::git_identity();

        std::vector<LoadedPool> pools;
        pools.reserve(opt.pools.size());
        std::set<uint32_t> batch_ids;
        for (const std::string& dir : opt.pools) {
            LoadedPool pool = load_pool(dir);
            if (!pools.empty() && !(pool.identity == pools.front().identity)) {
                throw std::runtime_error(
                    "pool '" + dir +
                    "' disagrees with the first pool on baseline checkpoint, rules, "
                    "split seed or seed scheme — these are baked into the games and "
                    "cannot be reconciled here");
            }
            if (!batch_ids.insert(pool.batch_id).second) {
                throw std::runtime_error(
                    "duplicate --batch-id " + std::to_string(pool.batch_id) +
                    ": merged batches would share game ids, corrupting the "
                    "train/validation split and every provenance field");
            }
            pools.push_back(std::move(pool));
        }
        // Merge in batch-id order so the result never depends on the order the
        // --pool flags happened to be written in.
        std::sort(pools.begin(), pools.end(),
                  [](const LoadedPool& a, const LoadedPool& b) {
                      return a.batch_id < b.batch_id;
                  });

        int pool_frontier = pools.front().max_exact_horizon;
        int pool_floor = pools.front().min_exact_horizon;
        uint64_t total_games = 0;
        for (const LoadedPool& pool : pools) {
            pool_frontier = std::min(pool_frontier, pool.max_exact_horizon);
            pool_floor = std::max(pool_floor, pool.min_exact_horizon);
            total_games += pool.games;
        }
        if (opt.min_horizon < pool_floor) {
            throw std::runtime_error(
                "--min-horizon " + std::to_string(opt.min_horizon) +
                " is below the pools' shallowest stored shell (D_" +
                std::to_string(pool_floor) +
                "). D_0 is deliberately not stored: a terminal value is one "
                "compute_duel call, so it is recomputed rather than shipped");
        }
        if (opt.max_horizon < 0) opt.max_horizon = pool_frontier;
        if (opt.max_horizon <= 0 || opt.max_horizon > pool_frontier) {
            throw std::runtime_error(
                "--max-horizon must be within the shallowest pool's solved frontier (" +
                std::to_string(pool_frontier) + ")");
        }
        if (opt.min_horizon > opt.max_horizon) {
            throw std::runtime_error("--min-horizon exceeds --max-horizon");
        }
        const Json experiment_spec = validate_experiment_spec(
            opt.experiment_spec, opt.min_horizon, opt.max_horizon);
        const std::string experiment_spec_hash =
            endgame_tool::file_hash(opt.experiment_spec);
        require_new_output_dir(opt.out);

        // Freeze the trainer arguments before a single record is written, and
        // hash the result into the corpus manifest. Splitting prep out of
        // generation makes re-shaping cheap, so this is the only thing left
        // standing between a result and a hyperparameter chosen after seeing
        // it: the declaration has to precede the corpus, and the corpus names
        // which declaration it was built under.
        const std::filesystem::path out(opt.out);
        const std::filesystem::path preflight_path = out / "preflight_manifest.json";
        Json preflight;
        preflight["schema_version"] = endgame_tool::kManifestSchemaVersion;
        preflight["tool"] = "endgame_corpus_prep_preflight";
        preflight["experiment_id"] =
            experiment_spec.at("experiment_id").get<std::string>();
        preflight["git"] = source_git;
        preflight["game_variant"] = 1;
        preflight["baseline"] = pools.front().manifest.at("baseline");
        preflight["rules"] = pools.front().manifest.at("rules");
        preflight["shells"] = Json{{"min_exact_horizon", opt.min_horizon},
                                    {"max_exact_horizon", opt.max_horizon},
                                    {"undecided_fraction_target",
                                     opt.undecided_fraction},
                                    {"deduplicated", opt.deduplicate},
                                    {"preservation_per_game",
                                     opt.preservation_per_game}};
        preflight["source_pool_batch_ids"] =
            std::vector<uint32_t>(batch_ids.begin(), batch_ids.end());
        preflight["planned_training"] = experiment_spec.at("training");
        preflight["experiment_spec"] = Json{
            {"path", std::filesystem::absolute(opt.experiment_spec).string()},
            {"hash", Json{{"algorithm", "fnv1a64"}, {"value", experiment_spec_hash}}},
            {"raw", experiment_spec}};
        endgame_tool::write_json_atomic(preflight_path, preflight);
        const std::string preflight_hash = endgame_tool::file_hash(preflight_path);

        CorpusShardMetadata metadata;
        metadata.lucky_yams = pools.front().identity.lucky_yams;
        metadata.max_exact_horizon = static_cast<uint16_t>(opt.max_horizon);

        // Filter to the requested window. Counterfactuals at exactly
        // --max-horizon are dropped: they are children of roots one shell
        // deeper than the corpus claims to solve, and keeping them would break
        // the shard invariant that a counterfactual sits strictly below the
        // frontier. Nothing is lost when --max-horizon is the pool frontier,
        // because no root above it was ever solved.
        std::vector<CorpusRecord> merged;
        size_t dropped_out_of_window = 0;
        size_t dropped_frontier_counterfactuals = 0;
        for (LoadedPool& pool : pools) {
            for (CorpusRecord& record : pool.records) {
                if (is_shell_target(record.target_kind)) {
                    if (record.horizon < opt.min_horizon ||
                        record.horizon > opt.max_horizon) {
                        ++dropped_out_of_window;
                        continue;
                    }
                    if (record.horizon == opt.max_horizon &&
                        record.origin_kind == OriginKind::kImmediateCounterfactual) {
                        ++dropped_frontier_counterfactuals;
                        continue;
                    }
                } else if (record.horizon <= opt.max_horizon) {
                    // Preservation inside a narrowed exact window would be a
                    // baseline-labelled duplicate of a position we now have an
                    // exact label for.
                    ++dropped_out_of_window;
                    continue;
                }
                merged.push_back(std::move(record));
            }
            pool.records.clear();
            pool.records.shrink_to_fit();
        }
        if (merged.empty()) throw std::runtime_error("no records survived the horizon window");
        sort_records(merged);
        const size_t preservation_dropped =
            subsample_preservation(merged, opt.preservation_per_game);

        // Cross-split isolation, over the merged pool rather than one batch:
        // a validation game that reaches any position a training game also
        // reaches is dropped whole.
        std::unordered_set<uint64_t> train_keys;
        for (const CorpusRecord& record : merged) {
            if (record.split == CorpusSplit::kTrain) {
                train_keys.insert(endgame::canonical_afterstate_hash(record, metadata));
            }
        }
        std::set<uint64_t> overlapping_games;
        for (const CorpusRecord& record : merged) {
            if (record.split == CorpusSplit::kValidation &&
                train_keys.contains(
                    endgame::canonical_afterstate_hash(record, metadata))) {
                overlapping_games.insert(record.origin_game_id);
            }
        }

        std::vector<CorpusRecord> train_records;
        std::vector<CorpusRecord> validation_records;
        for (CorpusRecord& record : merged) {
            if (record.split == CorpusSplit::kTrain) {
                train_records.push_back(std::move(record));
            } else if (!overlapping_games.contains(record.origin_game_id)) {
                validation_records.push_back(std::move(record));
            }
        }
        merged.clear();
        merged.shrink_to_fit();
        if (train_records.empty() || validation_records.empty()) {
            throw std::runtime_error(
                "train or validation corpus is empty; merge more pool batches");
        }

        const size_t train_duplicates =
            opt.deduplicate ? endgame::corpus_deduplicate(train_records, metadata) : 0;
        const size_t validation_duplicates =
            opt.deduplicate ? endgame::corpus_deduplicate(validation_records, metadata) : 0;
        // Per-shell targets are applied by splitting the shell out, balancing it
        // with the library's tested stride, and re-sorting the union — rather
        // than reimplementing the drop rule and risking divergence from it.
        auto balance = [&](std::vector<CorpusRecord>& records) {
            if (opt.undecided_fraction_by_horizon.empty()) {
                return endgame::corpus_balance_decidedness(records,
                                                           opt.undecided_fraction);
            }
            std::map<int, std::vector<CorpusRecord>> by_shell;
            std::vector<CorpusRecord> rest;
            for (CorpusRecord& record : records) {
                if (is_shell_target(record.target_kind)) {
                    by_shell[record.horizon].push_back(std::move(record));
                } else {
                    rest.push_back(std::move(record));
                }
            }
            std::vector<endgame::ShellBalance> merged;
            for (auto& [horizon, shell] : by_shell) {
                const auto found = opt.undecided_fraction_by_horizon.find(horizon);
                const double target = found == opt.undecided_fraction_by_horizon.end()
                                          ? opt.undecided_fraction
                                          : found->second;
                for (const endgame::ShellBalance& b :
                     endgame::corpus_balance_decidedness(shell, target)) {
                    merged.push_back(b);
                }
                for (CorpusRecord& record : shell) rest.push_back(std::move(record));
            }
            records = std::move(rest);
            sort_records(records);
            return merged;
        };
        const std::vector<endgame::ShellBalance> train_balance = balance(train_records);
        const std::vector<endgame::ShellBalance> validation_balance =
            balance(validation_records);
        if (train_records.empty() || validation_records.empty()) {
            throw std::runtime_error(
                "decidedness balancing emptied a split; merge more pool batches or "
                "lower --undecided-fraction");
        }
        // Fail here rather than several minutes into a training run. A shell
        // empties when it holds no undecided records at all — balancing then
        // has nothing to hold the target against and drops every decided one.
        for (int h = opt.min_horizon; h <= opt.max_horizon; ++h) {
            for (const auto& [name, split] :
                 {std::pair{"train", &train_records},
                  std::pair{"validation", &validation_records}}) {
                const bool present = std::any_of(
                    split->begin(), split->end(), [&](const CorpusRecord& record) {
                        return is_shell_target(record.target_kind) &&
                               record.horizon == h;
                    });
                if (!present) {
                    throw std::runtime_error(
                        std::string("shell D_") + std::to_string(h) + " has no " +
                        name + " records after balancing; merge more pool batches, "
                        "lower --undecided-fraction, or narrow the horizon window");
                }
            }
        }

        // Deterministic stride over the existing order, per shell, exact records
        // only — preservation and validation are untouched so the comparison
        // isolates exact-data volume.
        size_t train_records_dropped = 0;
        if (opt.train_fraction < 1.0) {
            std::map<uint16_t, size_t> seen;
            std::map<uint16_t, size_t> kept;
            std::map<uint16_t, size_t> shell_total;
            for (const CorpusRecord& record : train_records) {
                if (is_shell_target(record.target_kind)) shell_total[record.horizon] += 1;
            }
            std::vector<CorpusRecord> subsampled;
            subsampled.reserve(train_records.size());
            for (CorpusRecord& record : train_records) {
                if (!is_shell_target(record.target_kind)) {
                    subsampled.push_back(std::move(record));
                    continue;
                }
                const uint16_t h = record.horizon;
                const size_t target = static_cast<size_t>(
                    opt.train_fraction * static_cast<double>(shell_total[h]));
                const size_t index = seen[h]++;
                const size_t want =
                    (index + 1) * target / std::max<size_t>(1, shell_total[h]);
                if (want > kept[h]) {
                    kept[h] = want;
                    subsampled.push_back(std::move(record));
                } else {
                    ++train_records_dropped;
                }
            }
            train_records = std::move(subsampled);
        }

        const std::filesystem::path train_path = out / "train_000.exactdb";
        const std::filesystem::path valid_path = out / "valid_000.exactdb";
        endgame::write_corpus_shard(train_path.string(), metadata, train_records);
        endgame::write_corpus_shard(valid_path.string(), metadata, validation_records);

        Json source_pools = Json::array();
        for (const LoadedPool& pool : pools) {
            source_pools.push_back(Json{
                {"path", std::filesystem::absolute(pool.dir).string()},
                {"batch_id", pool.batch_id},
                {"games", pool.games},
                {"max_exact_horizon", pool.max_exact_horizon},
                {"experiment_id", pool.manifest.value("experiment_id", "")},
                {"record_hash", pool.manifest.at("pool").at("record_hash")},
                {"git", pool.manifest.at("git")}});
        }

        Json manifest;
        manifest["schema_version"] = endgame_tool::kManifestSchemaVersion;
        manifest["tool"] = "endgame_corpus_prep";
        manifest["experiment_id"] = experiment_spec.at("experiment_id").get<std::string>();
        manifest["git"] = source_git;
        manifest["game_variant"] = 1;
        manifest["baseline"] = pools.front().manifest.at("baseline");
        manifest["rules"] = pools.front().manifest.at("rules");
        manifest["seeds"] = Json{
            {"split", pools.front().identity.split_seed},
            {"game_seed_scheme", pools.front().identity.game_seed_scheme}};
        manifest["benchmark"] = pools.front().manifest.at("benchmark");
        manifest["source_pools"] = source_pools;
        manifest["generator"] = Json{
            {"pool_batches", pools.size()},
            {"games", total_games},
            {"pool_frontier", pool_frontier}};
        manifest["experiment_spec"] = Json{
            {"path", std::filesystem::absolute(opt.experiment_spec).string()},
            {"hash", Json{{"algorithm", "fnv1a64"}, {"value", experiment_spec_hash}}},
            {"raw", experiment_spec}};
        manifest["planned_training"] = experiment_spec.at("training");
        manifest["preflight_manifest"] = Json{
            {"path", preflight_path.filename().string()},
            {"hash", Json{{"algorithm", "fnv1a64"}, {"value", preflight_hash}}}};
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
            {"undecided_fraction_by_horizon", opt.undecided_fraction_by_horizon},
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
            {"dropped_validation_games",
             std::vector<uint64_t>(overlapping_games.begin(), overlapping_games.end())},
            {"preservation_per_game", opt.preservation_per_game},
            {"preservation_records_dropped", preservation_dropped},
            {"train_fraction", opt.train_fraction},
            {"train_records_subsampled_away", train_records_dropped},
            {"records_outside_window", dropped_out_of_window},
            {"frontier_counterfactuals_dropped", dropped_frontier_counterfactuals}};
        endgame_tool::write_json_atomic(out / "manifest.json", manifest);

        std::cout << "Merged " << pools.size() << " pool batch(es), "
                  << total_games << " games, frontier K=" << pool_frontier << "\n"
                  << "Wrote " << train_records.size() << " train and "
                  << validation_records.size() << " validation records to "
                  << out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_corpus_prep: " << error.what() << "\n";
        return 1;
    }
}
