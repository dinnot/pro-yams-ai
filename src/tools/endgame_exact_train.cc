#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ATen/Parallel.h>
#include <torch/torch.h>

#include "endgame/corpus.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusSplit;
using endgame::OriginKind;
using endgame::is_shell_target;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string corpus_manifest;
    std::string out;
    int min_horizon = -1;
    int max_horizon = -1;
    int steps_per_stage = 10000;
    int batch_size = 8192;
    int eval_every = 1000;
    int eval_chunk = 8192;
    int eval_cap_per_pool = 50000;
    int tensor_threads = std::max(1u, std::thread::hardware_concurrency());
    double learning_rate = 1e-4;
    double max_preservation_p95 = 0.20;
    // Ratio, not an absolute: the acceptable decided error depends on how good
    // the baseline already is, and §3.1 puts this checkpoint at MAE 0.0029.
    double max_decided_mae_ratio = 1.5;
    // Share of every batch reserved for preservation. The default 0.25 is what
    // batch/2 newest + batch/4 older leaves over; exposing it makes the
    // preservation term's contribution to the validation floor measurable.
    double preservation_share = 0.25;
    double max_record_repeat = 100.0;
    uint64_t seed = 1701;
};

struct Dataset {
    std::vector<CorpusRecord> records;
    std::vector<float> states;
    int input_width = 0;
    std::vector<std::vector<const CorpusRecord*>> train_exact;
    std::vector<std::vector<const CorpusRecord*>> valid_exact;
    std::vector<const CorpusRecord*> train_preserve;
    std::vector<const CorpusRecord*> valid_preserve;
};

struct EvalStats {
    size_t count = 0;
    double bce = std::numeric_limits<double>::quiet_NaN();
    double mean_abs_error = std::numeric_limits<double>::quiet_NaN();
    double p95_abs_error = std::numeric_limits<double>::quiet_NaN();
    double prediction_mean = std::numeric_limits<double>::quiet_NaN();
    size_t saturated_low = 0;
    size_t saturated_high = 0;
};

void usage() {
    std::cout
        << "endgame_exact_train — offline exact-tail warm-start trainer\n\n"
        << "Required:\n"
        << "  --checkpoint STEM       baseline checkpoint stem\n"
        << "  --corpus MANIFEST       corpus manifest.json\n"
        << "  --out DIR               new output directory\n\n"
        << "Options:\n"
        << "  --baseline-config PATH  source training config (default checkpoint-dir/config.yaml)\n"
        << "  --min-horizon N         first shell to train (default corpus min, normally 1)\n"
        << "  --max-horizon K         train through K (default corpus K)\n"
        << "  --steps-per-stage N     default 10000\n"
        << "  --batch-size N          default 8192\n"
        << "  --learning-rate X       default 0.0001\n"
        << "  --eval-every N          default 1000\n"
        << "  --eval-chunk N          default 8192\n"
        << "  --eval-cap-per-pool N   default 50000, 0 means unlimited\n"
        << "  --tensor-threads N      tensor materialization workers\n"
        << "  --max-preservation-p95 X default 0.20\n"
        << "  --preservation-share X  fraction of each batch held for preservation,\n"
        << "                          default 0.25; 0 disables the leash entirely\n"
        << "  --max-decided-mae-ratio X reject a checkpoint whose decided-position MAE\n"
        << "                          exceeds the baseline's by this factor, default 1.5\n"
        << "  --max-record-repeat X   per-stage cap on how often one record is drawn, default 100\n"
        << "  --seed N                default 1701\n";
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
        else if (arg == "--corpus") opt.corpus_manifest = next("--corpus");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--min-horizon") opt.min_horizon = std::stoi(next("--min-horizon"));
        else if (arg == "--max-horizon") opt.max_horizon = std::stoi(next("--max-horizon"));
        else if (arg == "--steps-per-stage") opt.steps_per_stage = std::stoi(next("--steps-per-stage"));
        else if (arg == "--batch-size") opt.batch_size = std::stoi(next("--batch-size"));
        else if (arg == "--learning-rate") opt.learning_rate = std::stod(next("--learning-rate"));
        else if (arg == "--eval-every") opt.eval_every = std::stoi(next("--eval-every"));
        else if (arg == "--eval-chunk") opt.eval_chunk = std::stoi(next("--eval-chunk"));
        else if (arg == "--eval-cap-per-pool") opt.eval_cap_per_pool = std::stoi(next("--eval-cap-per-pool"));
        else if (arg == "--tensor-threads") opt.tensor_threads = std::stoi(next("--tensor-threads"));
        else if (arg == "--max-preservation-p95") opt.max_preservation_p95 = std::stod(next("--max-preservation-p95"));
        else if (arg == "--max-decided-mae-ratio") opt.max_decided_mae_ratio = std::stod(next("--max-decided-mae-ratio"));
        else if (arg == "--preservation-share") opt.preservation_share = std::stod(next("--preservation-share"));
        else if (arg == "--max-record-repeat") opt.max_record_repeat = std::stod(next("--max-record-repeat"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.corpus_manifest.empty() || opt.out.empty()) {
        throw std::runtime_error("--checkpoint, --corpus, and --out are required");
    }
    if (opt.steps_per_stage <= 0 || opt.batch_size < 4 || opt.eval_every <= 0 ||
        opt.eval_chunk <= 0 || opt.tensor_threads <= 0 || opt.learning_rate <= 0.0 ||
        opt.max_record_repeat < 1.0 || opt.max_preservation_p95 < 0.0 ||
        opt.max_preservation_p95 > 1.0 || opt.max_decided_mae_ratio < 1.0 ||
        opt.preservation_share < 0.0 || opt.preservation_share >= 1.0) {
        throw std::runtime_error("training counts and rates must be positive");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

std::filesystem::path resolve_shard(const std::filesystem::path& manifest_path,
                                    const Json& entry) {
    const std::string value = entry.is_string() ? entry.get<std::string>()
                                                 : entry.at("path").get<std::string>();
    std::filesystem::path path(value);
    if (path.is_relative()) path = manifest_path.parent_path() / path;
    return path;
}

struct RootAudit {
    uint64_t game_id = 0;
    CorpusSplit split = CorpusSplit::kTrain;
    bool initialized = false;
    int root_horizon = -1;
    std::unordered_set<uint64_t> requests;
};

uint64_t request_key(const CorpusRecord& record) {
    return static_cast<uint64_t>(static_cast<uint8_t>(record.request_column)) |
           (static_cast<uint64_t>(static_cast<uint8_t>(record.request_row)) << 8) |
           (static_cast<uint64_t>(static_cast<uint8_t>(record.request_score)) << 16);
}

void validate_dataset_isolation(const Dataset& ds,
                                const endgame::CorpusShardMetadata& metadata,
                                bool corpus_is_balanced) {
    std::unordered_map<uint64_t, CorpusSplit> game_splits;
    std::unordered_map<uint64_t, RootAudit> roots;
    std::unordered_set<uint64_t> train_afterstates;
    std::unordered_set<uint64_t> validation_afterstates;

    for (const CorpusRecord& record : ds.records) {
        const auto [game_it, inserted] =
            game_splits.emplace(record.origin_game_id, record.split);
        if (!inserted && game_it->second != record.split) {
            throw std::runtime_error("one origin game appears in both corpus splits");
        }

        RootAudit& root = roots[record.root_id];
        if (!root.initialized) {
            root.game_id = record.origin_game_id;
            root.split = record.split;
            root.initialized = true;
        } else if (root.game_id != record.origin_game_id ||
                   root.split != record.split) {
            throw std::runtime_error(
                "root_id is shared across games or corpus splits");
        }

        const uint64_t canonical =
            endgame::canonical_afterstate_hash(record, metadata);
        auto& own = record.split == CorpusSplit::kTrain
                        ? train_afterstates
                        : validation_afterstates;
        auto& other = record.split == CorpusSplit::kTrain
                          ? validation_afterstates
                          : train_afterstates;
        if (other.contains(canonical)) {
            throw std::runtime_error(
                "canonical afterstate occurs in both train and validation splits");
        }
        own.insert(canonical);

        if (record.origin_kind == OriginKind::kOnPolicyRoot) {
            if (root.root_horizon >= 0) {
                throw std::runtime_error(
                    "exact request group contains multiple on-policy roots");
            }
            root.root_horizon = record.horizon;
        } else if (record.origin_kind ==
                   OriginKind::kImmediateCounterfactual) {
            if (!root.requests.insert(request_key(record)).second) {
                throw std::runtime_error(
                    "exact request group contains a duplicate request");
            }
        }
    }

    // Group completeness only holds for an unbalanced corpus. Decidedness
    // balancing drops records shell by shell, so a group's on-policy root can
    // be trimmed while undecided siblings survive. Everything above (split
    // isolation, canonical de-duplication, duplicate requests) still applies.
    if (corpus_is_balanced) return;
    for (const auto& [root_id, root] : roots) {
        (void)root_id;
        if (!root.requests.empty() && root.root_horizon < 1) {
            throw std::runtime_error(
                "counterfactual group is missing its on-policy live root");
        }
    }
    for (const CorpusRecord& record : ds.records) {
        if (record.origin_kind != OriginKind::kImmediateCounterfactual) continue;
        const RootAudit& root = roots.at(record.root_id);
        if (static_cast<int>(record.horizon) + 1 != root.root_horizon) {
            throw std::runtime_error(
                "counterfactual shell is not exactly one below its live root");
        }
    }
}

Dataset load_dataset(const std::filesystem::path& manifest_path,
                     const Json& manifest, int min_horizon, int max_horizon,
                     bool corpus_is_balanced) {
    Dataset ds;
    ds.train_exact.resize(static_cast<size_t>(max_horizon + 1));
    ds.valid_exact.resize(static_cast<size_t>(max_horizon + 1));

    const auto load_split = [&](const char* field, CorpusSplit expected_split) {
        for (const Json& entry : manifest.at("corpus").at(field)) {
            const std::filesystem::path path = resolve_shard(manifest_path, entry);
            endgame::CorpusReadRequirements requirements;
            requirements.game_variant = endgame::kCorpusGameVariant1v1;
            requirements.scoring_format_version = endgame::kScoringFormatVersion;
            requirements.lucky_yams = manifest.at("rules").at("lucky_yams").get<bool>();
            requirements.max_exact_horizon = static_cast<uint16_t>(
                manifest.at("corpus").at("max_exact_horizon").get<int>());
            endgame::CorpusShard shard = endgame::read_corpus_shard(path.string(), requirements);
            if (entry.is_object() && entry.contains("records") &&
                entry.at("records").get<size_t>() != shard.records.size()) {
                throw std::runtime_error("corpus shard record count mismatch: " +
                                         path.string());
            }
            if (entry.is_object() && entry.contains("hash")) {
                const std::string actual = endgame_tool::file_hash(path);
                if (actual != entry.at("hash").get<std::string>()) {
                    throw std::runtime_error("corpus shard hash mismatch: " + path.string());
                }
            }
            const size_t base = ds.records.size();
            ds.records.insert(ds.records.end(),
                              std::make_move_iterator(shard.records.begin()),
                              std::make_move_iterator(shard.records.end()));
            for (size_t i = base; i < ds.records.size(); ++i) {
                if (ds.records[i].split != expected_split) {
                    throw std::runtime_error("record split does not match manifest shard");
                }
            }
        }
    };

    load_split("train_shards", CorpusSplit::kTrain);
    load_split("validation_shards", CorpusSplit::kValidation);

    endgame::CorpusShardMetadata metadata;
    metadata.lucky_yams = manifest.at("rules").at("lucky_yams").get<bool>();
    metadata.max_exact_horizon = static_cast<uint16_t>(
        manifest.at("corpus").at("max_exact_horizon").get<int>());
    validate_dataset_isolation(ds, metadata, corpus_is_balanced);

    std::erase_if(ds.records, [min_horizon, max_horizon](const CorpusRecord& record) {
        return is_shell_target(record.target_kind) &&
               (record.horizon > max_horizon || record.horizon < min_horizon);
    });

    for (const CorpusRecord& record : ds.records) {
        if (is_shell_target(record.target_kind)) {
            auto& pools = record.split == CorpusSplit::kTrain ? ds.train_exact
                                                               : ds.valid_exact;
            pools[record.horizon].push_back(&record);
        } else {
            auto& pool = record.split == CorpusSplit::kTrain ? ds.train_preserve
                                                              : ds.valid_preserve;
            pool.push_back(&record);
        }
    }
    for (int h = min_horizon; h <= max_horizon; ++h) {
        if (ds.train_exact[static_cast<size_t>(h)].empty() ||
            ds.valid_exact[static_cast<size_t>(h)].empty()) {
            throw std::runtime_error("train/validation exact pool is empty for D_" +
                                     std::to_string(h));
        }
    }
    if (ds.train_preserve.empty() || ds.valid_preserve.empty()) {
        throw std::runtime_error("train/validation preservation pools must be non-empty");
    }
    return ds;
}

std::vector<const CorpusRecord*> capped(
    const std::vector<const CorpusRecord*>& records, int cap) {
    if (cap <= 0 || records.size() <= static_cast<size_t>(cap)) return records;
    std::vector<const CorpusRecord*> out;
    out.reserve(static_cast<size_t>(cap));
    for (int i = 0; i < cap; ++i) {
        const size_t index = static_cast<size_t>(
            (static_cast<uint64_t>(i) * records.size()) / static_cast<uint64_t>(cap));
        out.push_back(records[index]);
    }
    return out;
}

std::vector<const CorpusRecord*> cumulative_exact(
    const std::vector<std::vector<const CorpusRecord*>>& pools, int min_horizon,
    int horizon, int cap_per_pool) {
    std::vector<const CorpusRecord*> result;
    for (int h = min_horizon; h <= horizon; ++h) {
        auto selected = capped(pools[static_cast<size_t>(h)], cap_per_pool);
        result.insert(result.end(), selected.begin(), selected.end());
    }
    return result;
}

void encode_record(const CorpusRecord& record, const PrecomputedTables& tables,
                   int input_width, float* out) {
    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(record.board, ctx);
    std::array<float, Yams1v1::kTensorSize> full{};
    generate_tensor<Yams1v1>(record.board, ctx, record.perspective_player,
                             tables, full.data());
    std::memcpy(out, full.data(), static_cast<size_t>(input_width) * sizeof(float));
}

void materialize_tensors(Dataset& dataset, const PrecomputedTables& tables,
                         int input_width, int requested_threads) {
    if (dataset.records.size() >
        std::numeric_limits<size_t>::max() / static_cast<size_t>(input_width)) {
        throw std::runtime_error("corpus tensor materialization size overflow");
    }
    dataset.input_width = input_width;
    dataset.states.resize(dataset.records.size() * static_cast<size_t>(input_width));
    std::atomic<size_t> next{0};
    const int threads = std::min<int>(requested_threads,
                                      std::max<size_t>(1, dataset.records.size()));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(threads));
    for (int worker = 0; worker < threads; ++worker) {
        workers.emplace_back([&]() {
            while (true) {
                const size_t index = next.fetch_add(1);
                if (index >= dataset.records.size()) break;
                encode_record(dataset.records[index], tables, input_width,
                              dataset.states.data() + index * input_width);
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
}

const float* stored_tensor(const Dataset& dataset,
                           const CorpusRecord* record) {
    const ptrdiff_t index = record - dataset.records.data();
    if (index < 0 || static_cast<size_t>(index) >= dataset.records.size()) {
        throw std::runtime_error("corpus pool contains a foreign record pointer");
    }
    return dataset.states.data() +
           static_cast<size_t>(index) * dataset.input_width;
}

EvalStats evaluate(ProYamsNet& model, torch::Device device,
                   const std::vector<const CorpusRecord*>& records,
                   const Dataset& dataset, int input_width, int chunk_size) {
    EvalStats stats;
    if (records.empty()) return stats;
    model.eval();
    torch::NoGradGuard no_grad;
    std::vector<float> input(static_cast<size_t>(chunk_size) * input_width);
    std::vector<double> errors;
    errors.reserve(records.size());
    double bce_sum = 0.0;
    double pred_sum = 0.0;
    constexpr double eps = 1e-7;

    for (size_t begin = 0; begin < records.size(); begin += chunk_size) {
        const int n = static_cast<int>(std::min<size_t>(chunk_size, records.size() - begin));
        for (int i = 0; i < n; ++i) {
            std::memcpy(input.data() + static_cast<size_t>(i) * input_width,
                        stored_tensor(dataset,
                                      records[begin + static_cast<size_t>(i)]),
                        static_cast<size_t>(input_width) * sizeof(float));
        }
        auto tensor = torch::from_blob(input.data(), {n, input_width}, torch::kFloat32).to(device);
        auto output = model.forward(tensor).to(torch::kCPU).contiguous().view({-1});
        const float* ptr = output.data_ptr<float>();
        for (int i = 0; i < n; ++i) {
            const double target = records[begin + static_cast<size_t>(i)]->target;
            const double pred = std::clamp(static_cast<double>(ptr[i]), eps, 1.0 - eps);
            bce_sum += -target * std::log(pred) - (1.0 - target) * std::log1p(-pred);
            const double error = std::abs(pred - target);
            errors.push_back(error);
            pred_sum += pred;
            if (pred <= 0.01) ++stats.saturated_low;
            if (pred >= 0.99) ++stats.saturated_high;
        }
    }
    stats.count = records.size();
    stats.bce = bce_sum / static_cast<double>(stats.count);
    stats.mean_abs_error = std::accumulate(errors.begin(), errors.end(), 0.0) /
                           static_cast<double>(errors.size());
    const size_t p95_index = static_cast<size_t>(0.95 * static_cast<double>(errors.size() - 1));
    std::nth_element(errors.begin(), errors.begin() + static_cast<ptrdiff_t>(p95_index), errors.end());
    stats.p95_abs_error = errors[p95_index];
    stats.prediction_mean = pred_sum / static_cast<double>(stats.count);
    return stats;
}

Json stats_json(const EvalStats& stats) {
    return Json{{"count", stats.count},
                {"bce", stats.bce},
                {"mean_abs_error", stats.mean_abs_error},
                {"p95_abs_error", stats.p95_abs_error},
                {"prediction_mean", stats.prediction_mean},
                {"saturated_low", stats.saturated_low},
                {"saturated_high", stats.saturated_high}};
}

// ---------------------------------------------------------------------------
// Decided / undecided split.
//
// The two halves of the tail fail in different ways, and the pilot's first run
// showed why that matters: exact supervision closed 20-55% of the reducible
// undecided error while regressing decided-position MAE 2.2x (doc 20 §11.3).
// Nothing in this loop measured the second number, so the trade was only
// visible afterwards, by hand, through endgame_decided_probe. Preservation
// does not cover it — that pool is horizon > K by construction, and this
// damage is inside the tail.
// ---------------------------------------------------------------------------
struct DecidednessStats {
    EvalStats decided;
    EvalStats undecided;
};

std::vector<const CorpusRecord*> filter_decidedness(
    const std::vector<const CorpusRecord*>& records, bool want_decided) {
    std::vector<const CorpusRecord*> out;
    for (const CorpusRecord* record : records) {
        if (endgame::corpus_record_is_decided(*record) == want_decided) {
            out.push_back(record);
        }
    }
    return out;
}

// Positions the policy chose, versus siblings it rejected. Expectimax queries
// ~18 rejected placements for every one it takes, so accuracy on the rejected
// population is what a backed-up target actually rests on. 98% of the corpus is
// already counterfactual; this measures whether that translates into equal
// accuracy, which is the assumption doc 19's backup silently depends on.
std::vector<const CorpusRecord*> filter_origin(
    const std::vector<const CorpusRecord*>& records, OriginKind kind) {
    std::vector<const CorpusRecord*> out;
    for (const CorpusRecord* record : records) {
        if (record->origin_kind == kind) out.push_back(record);
    }
    return out;
}

Json origin_json(ProYamsNet& model, torch::Device device,
                 const std::vector<const CorpusRecord*>& records,
                 const Dataset& dataset, int input_width, int chunk_size) {
    const auto on_policy = filter_origin(records, OriginKind::kOnPolicyRoot);
    const auto counterfactual =
        filter_origin(records, OriginKind::kImmediateCounterfactual);
    Json out = Json::object();
    if (!on_policy.empty()) {
        out["on_policy"] = stats_json(evaluate(model, device, on_policy, dataset,
                                               input_width, chunk_size));
    }
    if (!counterfactual.empty()) {
        out["counterfactual"] = stats_json(evaluate(
            model, device, counterfactual, dataset, input_width, chunk_size));
    }
    return out;
}

DecidednessStats evaluate_by_decidedness(
    ProYamsNet& model, torch::Device device,
    const std::vector<const CorpusRecord*>& records, const Dataset& dataset,
    int input_width, int chunk_size) {
    DecidednessStats out;
    out.decided = evaluate(model, device, filter_decidedness(records, true),
                           dataset, input_width, chunk_size);
    out.undecided = evaluate(model, device, filter_decidedness(records, false),
                             dataset, input_width, chunk_size);
    return out;
}

Json decidedness_json(const DecidednessStats& stats) {
    return Json{{"decided", stats_json(stats.decided)},
                {"undecided", stats_json(stats.undecided)}};
}

template <typename RNGType>
void sample_pool(const std::vector<const CorpusRecord*>& pool, int count,
                 RNGType& rng, std::vector<const CorpusRecord*>& out) {
    if (count <= 0) return;
    if (pool.empty()) throw std::runtime_error("attempted to sample an empty pool");
    std::uniform_int_distribution<size_t> pick(0, pool.size() - 1);
    for (int i = 0; i < count; ++i) out.push_back(pool[pick(rng)]);
}

class BalancedSampler {
public:
    BalancedSampler(const std::vector<const CorpusRecord*>& pool,
                    std::mt19937_64& rng)
        : order_(pool), rng_(&rng) {
        if (order_.empty()) {
            throw std::runtime_error("balanced sampler received an empty pool");
        }
        std::shuffle(order_.begin(), order_.end(), *rng_);
    }

    void sample(int count, std::vector<const CorpusRecord*>& out) {
        for (int i = 0; i < count; ++i) {
            if (cursor_ == order_.size()) {
                std::shuffle(order_.begin(), order_.end(), *rng_);
                cursor_ = 0;
            }
            out.push_back(order_[cursor_++]);
        }
    }

private:
    std::vector<const CorpusRecord*> order_;
    std::mt19937_64* rng_;
    size_t cursor_ = 0;
};

struct StageSchedule {
    int steps = 0;
    int newest = 0;
    int older = 0;
    int preservation = 0;
    std::vector<int> older_by_shell;   // indexed by horizon
    double newest_repeats = 0.0;
};

// Reserve for later rehearsal: a shell trained as "newest" will also be drawn
// as "older" in every later stage, and both draws count against the same
// per-record budget. Without a reservation the newest stage spends the whole
// budget and rehearsal is squeezed to nothing.
constexpr double kNewestBudgetShare = 0.5;

// Plan one stage against a per-record draw budget that spans the whole run.
//
// The budget is a property of the shell, not of the bucket it happens to be
// sampled from. A record can be drawn as "newest" during its own stage and as
// "older" in every later one, and both count. Charging only the newest bucket
// (the earlier design) left D_1 at ~3,000 effective repeats while it sat alone
// in the older pool of stage 2.
//
// The older bucket is allocated per shell rather than by sampling the union
// uniformly. Uniform sampling gives every record in the union the same draw
// rate, so the single most-exhausted shell gates rehearsal for all the others;
// per-shell allocation lets each spend its own remaining budget. Slots that no
// shell can afford fall through to preservation, which is uncapped: its targets
// are the frozen baseline's own predictions, so re-drawing them reinforces
// behaviour the model already has rather than memorising something new.
StageSchedule plan_stage(const Options& opt, int h, int min_horizon,
                         int max_horizon,
                         const std::vector<size_t>& shell_size,
                         std::vector<double>& consumed_repeats) {
    StageSchedule schedule;
    schedule.steps = opt.steps_per_stage;
    schedule.older_by_shell.assign(shell_size.size(), 0);
    const double steps = static_cast<double>(schedule.steps);

    // Exact share splits 2:1 newest:older, matching the historical
    // batch/2 + batch/4 when preservation_share is its 0.25 default.
    const int exact_budget = static_cast<int>(
        static_cast<double>(opt.batch_size) * (1.0 - opt.preservation_share));
    int newest_target = exact_budget * 2 / 3;
    int older_target = exact_budget - newest_target;
    const bool has_older = h > min_horizon;
    if (!has_older) {
        // Nothing to rehearse yet, so the older share folds into the newest
        // pool, giving the 75/25 newest/preservation mix.
        newest_target += older_target;
        older_target = 0;
    }

    const size_t newest_size = shell_size[static_cast<size_t>(h)];
    if (newest_size == 0) throw std::runtime_error("empty newest shell");
    const double newest_budget =
        opt.max_record_repeat - consumed_repeats[static_cast<size_t>(h)];
    // The frontier is never rehearsed later, so it may spend everything.
    const double newest_allowance =
        h == max_horizon ? newest_budget : newest_budget * kNewestBudgetShare;
    schedule.newest = static_cast<int>(std::min<double>(
        newest_target, newest_allowance * static_cast<double>(newest_size) / steps));
    if (schedule.newest <= 0) {
        throw std::runtime_error(
            "repeat budget leaves no newest examples for D_" + std::to_string(h) +
            "; raise --max-record-repeat or lower --steps-per-stage");
    }
    schedule.newest_repeats =
        steps * schedule.newest / static_cast<double>(newest_size);
    consumed_repeats[static_cast<size_t>(h)] += schedule.newest_repeats;

    if (older_target > 0) {
        double union_size = 0.0;
        for (int g = min_horizon; g < h; ++g) {
            union_size += static_cast<double>(shell_size[static_cast<size_t>(g)]);
        }
        for (int g = min_horizon; g < h && union_size > 0.0; ++g) {
            const double size = static_cast<double>(shell_size[static_cast<size_t>(g)]);
            if (size == 0.0) continue;
            // Keep the natural size-proportional mix, then clip to what this
            // shell can still afford.
            const double want = older_target * size / union_size;
            const double room =
                (opt.max_record_repeat - consumed_repeats[static_cast<size_t>(g)]) *
                size / steps;
            const int take = static_cast<int>(std::max(0.0, std::min(want, room)));
            schedule.older_by_shell[static_cast<size_t>(g)] = take;
            schedule.older += take;
            consumed_repeats[static_cast<size_t>(g)] += steps * take / size;
        }
    }
    schedule.preservation = opt.batch_size - schedule.newest - schedule.older;
    return schedule;
}

void require_new_output_dir(const std::filesystem::path& out,
                            const std::filesystem::path& checkpoint) {
    std::error_code ec;
    if (std::filesystem::exists(out, ec) &&
        std::filesystem::directory_iterator(out) != std::filesystem::directory_iterator{}) {
        throw std::runtime_error("output directory is not empty: " + out.string());
    }
    const auto absolute_out = std::filesystem::absolute(out).lexically_normal();
    const auto absolute_checkpoint = std::filesystem::absolute(checkpoint).lexically_normal();
    if (absolute_checkpoint.string().rfind(absolute_out.string(), 0) == 0) {
        throw std::runtime_error("output directory may not contain the baseline checkpoint");
    }
    std::filesystem::create_directories(out);
}

void validate_planned_training(const Json& manifest, const Options& opt,
                               int min_horizon, int max_horizon) {
    if (!manifest.contains("planned_training") ||
        !manifest.at("planned_training").is_object() ||
        !manifest.contains("experiment_spec") ||
        manifest.at("experiment_spec").at("hash").at("algorithm") !=
            "fnv1a64") {
        throw std::runtime_error(
            "corpus manifest lacks a frozen experiment training spec");
    }
    const Json& planned = manifest.at("planned_training");
    const Json& raw_spec = manifest.at("experiment_spec").at("raw");
    if (raw_spec.at("training") != planned ||
        raw_spec.at("experiment_id") != manifest.at("experiment_id")) {
        throw std::runtime_error(
            "corpus manifest experiment spec and planned training disagree");
    }
    const auto same_double = [](double a, double b) {
        return std::abs(a - b) <=
               1e-15 * std::max({1.0, std::abs(a), std::abs(b)});
    };
    if (planned.at("min_horizon").get<int>() != min_horizon ||
        planned.at("max_horizon").get<int>() != max_horizon ||
        planned.at("steps_per_stage").get<int>() != opt.steps_per_stage ||
        planned.at("batch_size").get<int>() != opt.batch_size ||
        !same_double(planned.at("learning_rate").get<double>(),
                     opt.learning_rate) ||
        planned.at("eval_every").get<int>() != opt.eval_every ||
        planned.at("eval_chunk").get<int>() != opt.eval_chunk ||
        planned.at("eval_cap_per_pool").get<int>() != opt.eval_cap_per_pool ||
        planned.at("tensor_threads").get<int>() != opt.tensor_threads ||
        !same_double(planned.at("max_preservation_p95").get<double>(),
                     opt.max_preservation_p95) ||
        !same_double(planned.at("max_record_repeat").get<double>(),
                     opt.max_record_repeat) ||
        // Optional: specs written before the decided gate existed do not carry
        // it, and defaulting is preferable to invalidating those corpora. When
        // a spec does declare it, it is binding like every other argument.
        !same_double(planned.value("max_decided_mae_ratio",
                                   opt.max_decided_mae_ratio),
                     opt.max_decided_mae_ratio) ||
        !same_double(planned.value("preservation_share", opt.preservation_share),
                     opt.preservation_share) ||
        planned.at("seed").get<uint64_t>() != opt.seed) {
        throw std::runtime_error(
            "trainer arguments differ from the corpus experiment preflight spec");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        // --tensor-threads governs one-time materialisation and, via torch's
        // intraop pool, the per-step batch gather.
        {
            // torch's intraop pool serves the per-step batch gather AND torch's
            // own CPU ops inside train_step. Those pull in opposite directions:
            // measured over 1,000 steps at batch 8192, the gather falls from
            // 2.26s at one thread to ~0.99s at six, while train_step rises from
            // 2.10s to 2.38s and keeps rising. Net ms/step: 4.36 at 1, 3.37 at
            // 6, 3.87 at 24 — so sizing this from --tensor-threads (24 in every
            // documented run) gave back nearly all of the gain. Cap it.
            // PRO_YAMS_GATHER_THREADS overrides for re-measuring, since the
            // experiment spec pins --tensor-threads and cannot be A/B'd.
            constexpr int kMaxGatherThreads = 6;
            const char* override_threads = std::getenv("PRO_YAMS_GATHER_THREADS");
            torch::set_num_threads(
                override_threads != nullptr && override_threads[0] != '\0'
                    ? std::atoi(override_threads)
                    : std::min(opt.tensor_threads, kMaxGatherThreads));
        }
        const std::filesystem::path manifest_path(opt.corpus_manifest);
        Json manifest = endgame_tool::load_json(manifest_path);
        endgame_tool::require_manifest_base(manifest);
        const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
        if (no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error(
                "PRO_YAMS_NO_DP must be unset: it changes baseline tensor features");
        }
        if (manifest.at("baseline").at("checkpoint_hash").at("algorithm") !=
                "fnv1a64" ||
            manifest.at("corpus").at("hash_algorithm") != "fnv1a64") {
            throw std::runtime_error("unsupported manifest hash algorithm");
        }
        if (!manifest.contains("preflight_manifest") ||
            manifest.at("preflight_manifest").at("hash").at("algorithm") !=
                "fnv1a64") {
            throw std::runtime_error(
                "corpus manifest lacks a hashed preflight identity");
        }
        const std::filesystem::path preflight_path = resolve_shard(
            manifest_path, manifest.at("preflight_manifest"));
        if (endgame_tool::file_hash(preflight_path) !=
            manifest.at("preflight_manifest")
                .at("hash")
                .at("value")
                .get<std::string>()) {
            throw std::runtime_error("corpus preflight manifest hash mismatch");
        }
        const Json preflight = endgame_tool::load_json(preflight_path);
        if (preflight.at("experiment_id") != manifest.at("experiment_id") ||
            preflight.at("planned_training") !=
                manifest.at("planned_training") ||
            preflight.at("rules") != manifest.at("rules") ||
            preflight.at("baseline").at("checkpoint_hash") !=
                manifest.at("baseline").at("checkpoint_hash")) {
            throw std::runtime_error(
                "corpus manifest differs from its frozen preflight identity");
        }
        if (manifest.at("rules").at("scoring_format_version").get<int>() !=
                static_cast<int>(endgame::kScoringFormatVersion) ||
            manifest.at("corpus").at("schema_version").get<int>() !=
                static_cast<int>(endgame::kCorpusSchemaVersion)) {
            throw std::runtime_error(
                "manifest scoring or corpus schema version is unsupported");
        }

        const int corpus_k = manifest.at("corpus").at("max_exact_horizon").get<int>();
        const int max_horizon = opt.max_horizon < 0 ? corpus_k : opt.max_horizon;
        if (max_horizon < 0 || max_horizon > corpus_k) {
            throw std::runtime_error("--max-horizon must be within the corpus exact frontier");
        }
        // Corpora written before the shell knobs existed carry every shell,
        // including terminal D_0; default those to 1 rather than resurrecting it.
        const int corpus_min =
            manifest.at("corpus").value("min_exact_horizon", 1);
        const int min_horizon = opt.min_horizon < 0 ? corpus_min : opt.min_horizon;
        if (min_horizon < corpus_min || min_horizon > max_horizon) {
            throw std::runtime_error(
                "--min-horizon must lie between the corpus minimum shell and --max-horizon");
        }
        const bool corpus_is_balanced =
            manifest.at("corpus").value("undecided_fraction_target", 0.0) > 0.0 ||
            manifest.at("corpus").value("deduplicated", false);
        validate_planned_training(manifest, opt, min_horizon, max_horizon);

        const std::string expected_checkpoint_hash =
            manifest.at("baseline").at("checkpoint_hash").at("value").get<std::string>();
        const std::string actual_checkpoint_hash =
            endgame_tool::file_hash(opt.checkpoint + ".model");
        if (expected_checkpoint_hash != actual_checkpoint_hash) {
            throw std::runtime_error("baseline checkpoint hash does not match corpus manifest");
        }

        ModelConfig checkpoint_cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            checkpoint_cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config)
                    .output_activation;
        }
        const endgame_tool::BaselineContract contract =
            endgame_tool::validate_baseline_contract(opt.baseline_config,
                                                      checkpoint_cfg);
        if (contract.lucky_yams &&
            *contract.lucky_yams !=
                manifest.at("rules").at("lucky_yams").get<bool>()) {
            throw std::runtime_error(
                "corpus Lucky Yams rule differs from the baseline YAML");
        }
        const std::string expected_config_hash =
            manifest.at("baseline").at("config_hash").at("value").get<std::string>();
        if (manifest.at("baseline").at("config_hash").at("algorithm") !=
                "fnv1a64" ||
            endgame_tool::file_hash(opt.baseline_config) != expected_config_hash) {
            throw std::runtime_error("baseline YAML hash does not match corpus manifest");
        }
        const Json& baseline_identity = manifest.at("baseline");
        if (!is_compatible_tensor_layout<Yams1v1>(checkpoint_cfg.tensor_version,
                                                  checkpoint_cfg.input_size) ||
            checkpoint_cfg.input_size != baseline_identity.at("input_width").get<int>() ||
            checkpoint_cfg.tensor_version !=
                baseline_identity.at("tensor_version").get<int>() ||
            checkpoint_cfg.game_variant !=
                baseline_identity.at("game_variant").get<int>() ||
            checkpoint_cfg.architecture !=
                baseline_identity.at("architecture").get<std::string>() ||
            checkpoint_cfg.hidden_layers !=
                baseline_identity.at("hidden_layers").get<int>() ||
            checkpoint_cfg.hidden_width !=
                baseline_identity.at("hidden_width").get<int>() ||
            checkpoint_cfg.output_activation !=
                baseline_identity.at("output_activation").get<std::string>() ||
            contract.loss_function !=
                baseline_identity.at("loss_function").get<std::string>()) {
            throw std::runtime_error(
                "checkpoint/model semantics do not match the corpus manifest");
        }

        require_new_output_dir(opt.out, opt.checkpoint + ".model");
        Dataset dataset = load_dataset(manifest_path, manifest, min_horizon,
                                       max_horizon, corpus_is_balanced);
        std::cout << "Loaded " << dataset.records.size() << " records, shells D_"
                  << min_horizon << "..D_" << max_horizon
                  << (corpus_is_balanced ? " (decidedness-balanced)" : "") << "\n";

        GameRules rules;
        rules.yams_first_roll_bonus = manifest.at("rules").at("lucky_yams").get<bool>();
        set_game_rules(rules);
        PrecomputedTables tables;
        init_precomputed_tables(tables);
        const auto tensor_started = std::chrono::steady_clock::now();
        materialize_tensors(dataset, tables, checkpoint_cfg.input_size,
                            opt.tensor_threads);
        const double tensor_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tensor_started).count();
        std::cout << "Materialized " << dataset.records.size() << " tensors ("
                  << (dataset.states.size() * sizeof(float) / (1024 * 1024))
                  << " MiB) in " << tensor_seconds << "s\n";

        checkpoint_cfg.learning_rate = opt.learning_rate;
        checkpoint_cfg.output_activation = "sigmoid";
        checkpoint_cfg.loss_function = "bce";
        torch::manual_seed(static_cast<int64_t>(opt.seed));
        const torch::Device device = get_device();
        ModelTrainer trainer(checkpoint_cfg, device);
        trainer.load_weights(opt.checkpoint);
        ModelTrainer baseline(checkpoint_cfg, device);
        baseline.load_weights(opt.checkpoint);
        baseline.model_mut().eval();

        Json report;
        report["schema_version"] = 1;
        report["tool"] = "endgame_exact_train";
        report["git"] = endgame_tool::git_identity();
        report["input_manifest"] = std::filesystem::absolute(manifest_path).string();
        report["input_manifest_hash"] = endgame_tool::file_hash(manifest_path);
        report["input_checkpoint"] = opt.checkpoint;
        report["input_checkpoint_hash"] = actual_checkpoint_hash;
        report["device"] = device.is_cuda() ? "cuda" : "cpu";
        report["seed"] = opt.seed;
        report["min_horizon"] = min_horizon;
        report["max_horizon"] = max_horizon;
        report["corpus_is_balanced"] = corpus_is_balanced;
        report["arguments"] = Json{{"steps_per_stage", opt.steps_per_stage},
                                    {"batch_size", opt.batch_size},
                                    {"learning_rate", opt.learning_rate},
                                    {"eval_every", opt.eval_every},
                                    {"eval_chunk", opt.eval_chunk},
                                    {"eval_cap_per_pool", opt.eval_cap_per_pool},
                                    {"tensor_threads", opt.tensor_threads},
                                    {"tensor_materialization_seconds", tensor_seconds},
                                    {"tensor_materialization_bytes",
                                     dataset.states.size() * sizeof(float)},
                                    {"max_preservation_p95", opt.max_preservation_p95},
                                    {"max_decided_mae_ratio", opt.max_decided_mae_ratio},
                                    {"preservation_share", opt.preservation_share},
                                    {"max_record_repeat", opt.max_record_repeat},
                                    {"loss_function", "bce"},
                                    {"output_activation", "sigmoid"}};
        report["stages"] = Json::array();

        std::mt19937_64 rng(opt.seed);
        // Per-record draw budget, spent across every stage that touches a shell.
        std::vector<size_t> shell_size(static_cast<size_t>(max_horizon) + 1, 0);
        for (int h = min_horizon; h <= max_horizon; ++h) {
            shell_size[static_cast<size_t>(h)] =
                dataset.train_exact[static_cast<size_t>(h)].size();
        }
        std::vector<double> consumed_repeats(
            static_cast<size_t>(max_horizon) + 1, 0.0);
        std::vector<float> batch_states(
            static_cast<size_t>(opt.batch_size) * checkpoint_cfg.input_size);
        std::vector<double> batch_targets(static_cast<size_t>(opt.batch_size));
        int global_step = 0;

        for (int h = min_horizon; h <= max_horizon; ++h) {
            const auto stage_started = std::chrono::steady_clock::now();
            const auto& newest = dataset.train_exact[static_cast<size_t>(h)];
            std::vector<const CorpusRecord*> older;
            for (int old_h = min_horizon; old_h < h; ++old_h) {
                const auto& pool = dataset.train_exact[static_cast<size_t>(old_h)];
                older.insert(older.end(), pool.begin(), pool.end());
            }

            const StageSchedule schedule = plan_stage(
                opt, h, min_horizon, max_horizon, shell_size, consumed_repeats);
            const int newest_count = schedule.newest;
            const int old_count = schedule.older;
            const int preserve_count = schedule.preservation;
            const int steps = schedule.steps;
            const auto valid_exact = cumulative_exact(dataset.valid_exact,
                                                       min_horizon, h,
                                                       opt.eval_cap_per_pool);
            const auto valid_preserve = capped(dataset.valid_preserve,
                                               opt.eval_cap_per_pool);
            const EvalStats baseline_exact = evaluate(
                baseline.model_mut(), device, valid_exact, dataset,
                checkpoint_cfg.input_size, opt.eval_chunk);
            const DecidednessStats baseline_decidedness =
                evaluate_by_decidedness(baseline.model_mut(), device, valid_exact,
                                        dataset, checkpoint_cfg.input_size,
                                        opt.eval_chunk);
            // The gate is relative to the baseline on this stage's own pool, so
            // it tracks whatever shells are in scope rather than a global number.
            const double decided_mae_budget =
                baseline_decidedness.decided.count == 0
                    ? std::numeric_limits<double>::infinity()
                    : baseline_decidedness.decided.mean_abs_error *
                          opt.max_decided_mae_ratio;
            Json baseline_by_horizon = Json::object();
            for (int eval_h = min_horizon; eval_h <= h; ++eval_h) {
                const auto selected = capped(
                    dataset.valid_exact[static_cast<size_t>(eval_h)],
                    opt.eval_cap_per_pool);
                Json baseline_shell = stats_json(
                    evaluate(baseline.model_mut(), device, selected, dataset,
                             checkpoint_cfg.input_size, opt.eval_chunk));
                baseline_shell["by_origin"] = origin_json(
                    baseline.model_mut(), device, selected, dataset,
                    checkpoint_cfg.input_size, opt.eval_chunk);
                baseline_by_horizon[std::to_string(eval_h)] =
                    std::move(baseline_shell);
            }

            const int audit_cap = opt.eval_cap_per_pool <= 0
                                      ? 5000
                                      : std::min(opt.eval_cap_per_pool, 5000);
            const auto audit_newest = capped(newest, audit_cap);
            const auto audit_older = capped(older, audit_cap);
            const auto audit_preserve = capped(dataset.train_preserve, audit_cap);

            Json stage;
            stage["horizon"] = h;
            stage["steps_planned"] = steps;
            stage["newest_repeats"] = schedule.newest_repeats;
            Json older_split = Json::object();
            for (int g = min_horizon; g < h; ++g) {
                const int take = schedule.older_by_shell[static_cast<size_t>(g)];
                if (take > 0) older_split[std::to_string(g)] = take;
            }
            stage["older_batch_by_shell"] = std::move(older_split);
            Json repeats = Json::object();
            for (int g = min_horizon; g <= max_horizon; ++g) {
                repeats[std::to_string(g)] =
                    consumed_repeats[static_cast<size_t>(g)];
            }
            stage["cumulative_repeats_by_shell"] = std::move(repeats);
            stage["pool_counts"] = Json{{"newest", newest.size()},
                                         {"older", older.size()},
                                         {"preservation", dataset.train_preserve.size()}};
            stage["batch_counts"] = Json{{"newest", newest_count},
                                          {"older", old_count},
                                          {"preservation", preserve_count}};
            stage["baseline_exact_validation"] = stats_json(baseline_exact);
            stage["baseline_exact_validation_by_decidedness"] =
                decidedness_json(baseline_decidedness);
            stage["decided_mae_budget"] = decided_mae_budget;
            stage["baseline_exact_validation_by_horizon"] =
                std::move(baseline_by_horizon);
            stage["examples_consumed"] =
                Json{{"newest", static_cast<uint64_t>(steps) * newest_count},
                     {"older", static_cast<uint64_t>(steps) * old_count},
                     {"preservation", static_cast<uint64_t>(steps) * preserve_count}};
            stage["evaluations"] = Json::array();

            double best_bce = std::numeric_limits<double>::infinity();
            int best_step = -1;
            std::filesystem::path best_stem =
                std::filesystem::path(opt.out) / ("stage_h" + std::to_string(h) + "_best");
            double best_exact_unconstrained_bce =
                std::numeric_limits<double>::infinity();
            int best_exact_unconstrained_step = -1;
            std::filesystem::path best_exact_unconstrained_stem =
                std::filesystem::path(opt.out) /
                ("stage_h" + std::to_string(h) + "_best_exact");
            double last_train_loss = std::numeric_limits<double>::quiet_NaN();
            BalancedSampler newest_sampler(newest, rng);
            double t_sample = 0.0, t_gather = 0.0, t_step = 0.0;
            auto clock_now = []{ return std::chrono::steady_clock::now(); };

            for (int local_step = 1; local_step <= steps; ++local_step) {
                const auto t0 = clock_now();
                std::vector<const CorpusRecord*> batch;
                batch.reserve(static_cast<size_t>(opt.batch_size));
                newest_sampler.sample(newest_count, batch);
                for (int g = min_horizon; g < h; ++g) {
                    const int take = schedule.older_by_shell[static_cast<size_t>(g)];
                    if (take > 0) {
                        sample_pool(dataset.train_exact[static_cast<size_t>(g)],
                                    take, rng, batch);
                    }
                }
                sample_pool(dataset.train_preserve, preserve_count, rng, batch);
                std::shuffle(batch.begin(), batch.end(), rng);
                const auto t1 = clock_now();
                // Gathering the batch is ~32 MB of scattered reads out of a
                // multi-GB materialised dataset, and single-threaded it was the
                // step's bottleneck -- the GPU sat at ~40% waiting on it. Rows
                // are independent, so this is a plain parallel copy. Uses
                // torch's intraop pool (sized from --tensor-threads at startup)
                // rather than a private one, since a per-step thread launch
                // would cost more than the copy it parallelises.
                const int input_width = checkpoint_cfg.input_size;
                at::parallel_for(
                    0, opt.batch_size, /*grain_size=*/128,
                    [&](int64_t begin, int64_t end) {
                        for (int64_t i = begin; i < end; ++i) {
                            const CorpusRecord& record =
                                *batch[static_cast<size_t>(i)];
                            std::memcpy(
                                batch_states.data() +
                                    static_cast<size_t>(i) * input_width,
                                stored_tensor(dataset, &record),
                                static_cast<size_t>(input_width) * sizeof(float));
                            batch_targets[static_cast<size_t>(i)] = record.target;
                        }
                    });
                const auto t2 = clock_now();
                const double loss = trainer.train_step(batch_states.data(),
                                                       batch_targets.data(),
                                                       opt.batch_size);
                const auto t3 = clock_now();
                t_sample += std::chrono::duration<double>(t1 - t0).count();
                t_gather += std::chrono::duration<double>(t2 - t1).count();
                t_step   += std::chrono::duration<double>(t3 - t2).count();
                if (!std::isnan(loss)) last_train_loss = loss;
                ++global_step;

                if (local_step % opt.eval_every == 0 || local_step == steps) {
                    last_train_loss = trainer.wait_until_step_complete();
                    const EvalStats exact = evaluate(
                        trainer.model_mut(), device, valid_exact, dataset,
                        checkpoint_cfg.input_size, opt.eval_chunk);
                    const EvalStats preserve = evaluate(
                        trainer.model_mut(), device, valid_preserve, dataset,
                        checkpoint_cfg.input_size, opt.eval_chunk);
                    Json exact_by_horizon = Json::object();
                    for (int eval_h = min_horizon; eval_h <= h; ++eval_h) {
                        const auto selected = capped(
                            dataset.valid_exact[static_cast<size_t>(eval_h)],
                            opt.eval_cap_per_pool);
                        Json shell = stats_json(
                            evaluate(trainer.model_mut(), device, selected, dataset,
                                     checkpoint_cfg.input_size, opt.eval_chunk));
                        shell["by_decidedness"] = decidedness_json(
                            evaluate_by_decidedness(
                                trainer.model_mut(), device, selected, dataset,
                                checkpoint_cfg.input_size, opt.eval_chunk));
                        shell["by_origin"] = origin_json(
                            trainer.model_mut(), device, selected, dataset,
                            checkpoint_cfg.input_size, opt.eval_chunk);
                        exact_by_horizon[std::to_string(eval_h)] = std::move(shell);
                    }
                    const DecidednessStats decidedness = evaluate_by_decidedness(
                        trainer.model_mut(), device, valid_exact, dataset,
                        checkpoint_cfg.input_size, opt.eval_chunk);
                    Json training_audit;
                    training_audit["newest_exact"] = stats_json(evaluate(
                        trainer.model_mut(), device, audit_newest, dataset,
                        checkpoint_cfg.input_size, opt.eval_chunk));
                    if (!audit_older.empty()) {
                        training_audit["older_exact"] = stats_json(evaluate(
                            trainer.model_mut(), device, audit_older, dataset,
                            checkpoint_cfg.input_size, opt.eval_chunk));
                    }
                    training_audit["preservation"] = stats_json(evaluate(
                        trainer.model_mut(), device, audit_preserve, dataset,
                        checkpoint_cfg.input_size, opt.eval_chunk));
                    const bool preservation_ok =
                        preserve.p95_abs_error <= opt.max_preservation_p95;
                    // Exact supervision can buy undecided accuracy by selling
                    // decided accuracy; the first pilot run did exactly that and
                    // the tournament came back a coin flip. A checkpoint that has
                    // forgotten the half it already knew is not an improvement,
                    // whatever its pooled BCE says.
                    const bool decided_ok =
                        decidedness.decided.count == 0 ||
                        decidedness.decided.mean_abs_error <= decided_mae_budget;
                    const bool improved_exact_unconstrained =
                        exact.bce < best_exact_unconstrained_bce;
                    if (improved_exact_unconstrained) {
                        best_exact_unconstrained_bce = exact.bce;
                        best_exact_unconstrained_step = global_step;
                        trainer.save_checkpoint(
                            best_exact_unconstrained_stem.string(), global_step,
                            0.0, 0.0);
                    }
                    const bool improved =
                        preservation_ok && decided_ok && exact.bce < best_bce;
                    if (improved) {
                        best_bce = exact.bce;
                        best_step = global_step;
                        trainer.save_checkpoint(best_stem.string(), global_step, 0.0, 0.0);
                    }
                    stage["evaluations"].push_back(
                        Json{{"local_step", local_step},
                             {"global_step", global_step},
                             {"training_bce", last_train_loss},
                             {"training_audit", std::move(training_audit)},
                             {"exact_validation", stats_json(exact)},
                             {"exact_validation_by_horizon",
                              std::move(exact_by_horizon)},
                             {"exact_validation_by_decidedness",
                              decidedness_json(decidedness)},
                             {"decided_ok", decided_ok},
                             {"preservation_validation", stats_json(preserve)},
                             {"preservation_ok", preservation_ok},
                             {"saved_best_exact_unconstrained",
                              improved_exact_unconstrained},
                             {"saved_best", improved}});
                    std::cout << "D_" << h << " step " << local_step << "/" << steps
                              << " train " << last_train_loss << " valid " << exact.bce
                              << " undec-mae " << decidedness.undecided.mean_abs_error
                              << " dec-mae " << decidedness.decided.mean_abs_error
                              << "/" << decided_mae_budget
                              << (decided_ok ? "" : "!")
                              << " preserve-p95 " << preserve.p95_abs_error
                              << (improved ? " *" : "") << "\n" << std::flush;
                    if (std::getenv("PRO_YAMS_GATHER_THREADS") != nullptr)
                    std::cout << "    [timing] sample " << t_sample << "s gather "
                              << t_gather << "s train_step " << t_step
                              << "s  intraop=" << torch::get_num_threads() << "\n"
                              << std::flush;
                }
            }

            trainer.wait_until_step_complete();
            const std::filesystem::path final_stem =
                std::filesystem::path(opt.out) / ("stage_h" + std::to_string(h) + "_final");
            trainer.save_checkpoint(final_stem.string(), global_step, 0.0, 0.0);
            stage["best_global_step"] = best_step;
            stage["best_exact_bce"] = std::isfinite(best_bce) ? Json(best_bce) : Json(nullptr);
            stage["best_checkpoint"] = best_step >= 0 ? best_stem.string() : "";
            stage["best_exact_unconstrained_global_step"] =
                best_exact_unconstrained_step;
            stage["best_exact_unconstrained_bce"] =
                std::isfinite(best_exact_unconstrained_bce)
                    ? Json(best_exact_unconstrained_bce)
                    : Json(nullptr);
            stage["best_exact_unconstrained_checkpoint"] =
                best_exact_unconstrained_step >= 0
                    ? best_exact_unconstrained_stem.string()
                    : "";
            if (best_exact_unconstrained_step >= 0) {
                stage["best_exact_unconstrained_checkpoint_hash"] =
                    endgame_tool::file_hash(
                        best_exact_unconstrained_stem.string() + ".model");
                stage["best_exact_unconstrained_optimizer_hash"] =
                    endgame_tool::file_hash(
                        best_exact_unconstrained_stem.string() + ".optimizer");
            }
            stage["final_checkpoint"] = final_stem.string();
            stage["final_checkpoint_hash"] =
                endgame_tool::file_hash(final_stem.string() + ".model");
            stage["final_optimizer_hash"] =
                endgame_tool::file_hash(final_stem.string() + ".optimizer");
            stage["wall_seconds"] = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - stage_started).count();

            if (best_step >= 0) {
                stage["acceptance_ambiguous"] = false;
                int restored_step = 0;
                double temperature = 0.0;
                double epsilon = 0.0;
                trainer.load_checkpoint(best_stem.string(), restored_step,
                                        temperature, epsilon,
                                        /*strict_optimizer=*/true);
                global_step = restored_step;
                stage["accepted_checkpoint"] = best_stem.string();
                stage["accepted_checkpoint_hash"] =
                    endgame_tool::file_hash(best_stem.string() + ".model");
                stage["accepted_optimizer_hash"] =
                    endgame_tool::file_hash(best_stem.string() + ".optimizer");
            } else {
                stage["acceptance_ambiguous"] = true;
                stage["accepted_checkpoint"] = final_stem.string();
                stage["accepted_checkpoint_hash"] = stage["final_checkpoint_hash"];
                stage["accepted_optimizer_hash"] = stage["final_optimizer_hash"];
            }
            report["stages"].push_back(std::move(stage));
            endgame_tool::write_json_atomic(
                std::filesystem::path(opt.out) / "training_report.json", report);
        }

        const Json& accepted = report["stages"].back();
        report["final_checkpoint"] = accepted["accepted_checkpoint"];
        report["final_checkpoint_hash"] = accepted["accepted_checkpoint_hash"];
        report["final_optimizer_hash"] = accepted["accepted_optimizer_hash"];
        if (endgame_tool::file_hash(opt.checkpoint + ".model") !=
            actual_checkpoint_hash) {
            throw std::runtime_error("baseline checkpoint changed during offline training");
        }
        report["baseline_checkpoint_unchanged"] = true;
        endgame_tool::write_json_atomic(
            std::filesystem::path(opt.out) / "training_report.json", report);
        const std::filesystem::path training_report_path =
            std::filesystem::path(opt.out) / "training_report.json";
        Json artifact_manifest;
        artifact_manifest["schema_version"] =
            endgame_tool::kManifestSchemaVersion;
        artifact_manifest["tool"] = "endgame_exact_train";
        artifact_manifest["experiment_id"] =
            manifest.at("experiment_id");
        artifact_manifest["artifact_id"] =
            std::filesystem::path(opt.out).filename().string();
        artifact_manifest["git"] = report["git"];
        artifact_manifest["game_variant"] = 1;
        artifact_manifest["baseline"] = manifest.at("baseline");
        artifact_manifest["rules"] = manifest.at("rules");
        artifact_manifest["experiment_spec"] =
            manifest.at("experiment_spec");
        artifact_manifest["preflight_manifest"] =
            manifest.at("preflight_manifest");
        artifact_manifest["preflight_manifest"]["path"] =
            std::filesystem::absolute(preflight_path).string();
        artifact_manifest["corpus"] = Json{
            {"source_manifest", std::filesystem::absolute(manifest_path).string()},
            {"source_manifest_hash", Json{{"algorithm", "fnv1a64"},
                                            {"value", endgame_tool::file_hash(manifest_path)}}},
            {"max_exact_horizon", corpus_k},
            {"trained_from_horizon", min_horizon},
            {"trained_through_horizon", max_horizon},
            {"source_corpus", manifest.at("corpus")}};
        artifact_manifest["model"] = Json{
            {"checkpoint_stem", std::filesystem::absolute(
                                    report["final_checkpoint"].get<std::string>())
                                    .string()},
            {"checkpoint_hash", Json{{"algorithm", "fnv1a64"},
                                       {"value", report["final_checkpoint_hash"]}}},
            {"optimizer_hash", Json{{"algorithm", "fnv1a64"},
                                      {"value", report["final_optimizer_hash"]}}},
            {"game_variant", checkpoint_cfg.game_variant},
            {"tensor_version", checkpoint_cfg.tensor_version},
            {"input_width", checkpoint_cfg.input_size},
            {"architecture", checkpoint_cfg.architecture},
            {"hidden_layers", checkpoint_cfg.hidden_layers},
            {"hidden_width", checkpoint_cfg.hidden_width},
            {"output_activation", checkpoint_cfg.output_activation},
            {"loss_function", checkpoint_cfg.loss_function}};
        artifact_manifest["training"] = Json{
            {"report_path", std::filesystem::absolute(training_report_path).string()},
            {"report_hash", Json{{"algorithm", "fnv1a64"},
                                   {"value", endgame_tool::file_hash(training_report_path)}}},
            {"seed", opt.seed},
            {"arguments", report["arguments"]},
            {"stages", report["stages"].size()}};
        endgame_tool::write_json_atomic(
            std::filesystem::path(opt.out) / "manifest.json", artifact_manifest);
        std::cout << "Final accepted checkpoint: "
                  << report["final_checkpoint"].get<std::string>() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_exact_train: " << error.what() << "\n";
        return 1;
    }
}
