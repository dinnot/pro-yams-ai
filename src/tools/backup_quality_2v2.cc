// Measure whether one-step network backups improve exact 2v2 labels.
// Sampling is held out by source game and uses reservoir sampling, so neither
// file order nor a large corpus biases the diagnostic toward early games.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <torch/torch.h>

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
#include "tools/endgame_position_file_2v2.h"
#include "tools/pooled_inference.h"

namespace {

using G = Yams2v2;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string positions;
    std::string out = "backup_quality_2v2.json";
    int horizon = -1;
    int limit = 2000;
    int batch = 128;
    int bootstrap_replicates = 1000;
    double holdout_fraction = 0.2;
    uint64_t seed = 1701;
    bool lucky_yams = true;
    bool rule_set = false;
};

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing ") + name);
            return std::string(argv[++i]);
        };
        if (arg == "--checkpoint") opt.checkpoint = next("--checkpoint");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--positions") opt.positions = next("--positions");
        else if (arg == "--out") opt.out = next("--out");
        else if (arg == "--horizon") opt.horizon = std::stoi(next("--horizon"));
        else if (arg == "--limit") opt.limit = std::stoi(next("--limit"));
        else if (arg == "--batch") opt.batch = std::stoi(next("--batch"));
        else if (arg == "--bootstrap-replicates") {
            opt.bootstrap_replicates = std::stoi(next("--bootstrap-replicates"));
        } else if (arg == "--holdout-fraction") {
            opt.holdout_fraction = std::stod(next("--holdout-fraction"));
        } else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_set = true; }
        else if (arg == "-h" || arg == "--help") {
            std::cout
                << "backup_quality_2v2 --checkpoint STEM --positions FILE "
                   "--lucky-yams|--no-lucky-yams [options]\n"
                << "  --baseline-config FILE       default checkpoint-dir/config.yaml\n"
                << "  --out FILE                   default backup_quality_2v2.json\n"
                << "  --horizon D                 default corpus exact frontier\n"
                << "  --limit N                   reservoir sample size, default 2000\n"
                << "  --holdout-fraction F        source-game holdout, default 0.2\n"
                << "  --bootstrap-replicates N    game-cluster bootstrap, default 1000\n"
                << "  --batch N                   inference chunk, default 128\n"
                << "  --seed N                    default 1701\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.positions.empty() || !opt.rule_set) {
        throw std::runtime_error(
            "--checkpoint, --positions and an explicit Lucky Yams rule are required");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    if (opt.limit < 1 || opt.batch < 1 || opt.bootstrap_replicates < 0 ||
        !(opt.holdout_fraction > 0.0 && opt.holdout_fraction <= 1.0)) {
        throw std::runtime_error("diagnostic options are out of range");
    }
    return opt;
}

std::string origin_name(uint8_t origin) {
    switch (static_cast<endgame2v2::Origin>(origin)) {
        case endgame2v2::Origin::kChosen: return "chosen";
        case endgame2v2::Origin::kSibling: return "sibling";
        case endgame2v2::Origin::kRootPre: return "root_pre";
    }
    return "invalid";
}

void validate_header(const Options& opt,
                     const endgame2v2::PositionFileHeader& header,
                     const ModelConfig& cfg) {
    if (header.magic != endgame2v2::kPositionFileMagic ||
        header.schema_version != endgame2v2::kPositionFileSchemaVersion ||
        header.header_size != sizeof(header)) {
        throw std::runtime_error("position file is not provenance-complete v4");
    }
    if (header.corpus_digest == 0 ||
        endgame2v2::compute_corpus_digest(header) != header.corpus_digest) {
        throw std::runtime_error("position corpus provenance digest mismatch");
    }
    if (header.total_cells != G::kTotalCells || header.rules_version != endgame2v2::kRulesVersion ||
        header.lucky_yams > 1 || static_cast<bool>(header.lucky_yams) != opt.lucky_yams) {
        throw std::runtime_error("position file has the wrong game/rules contract");
    }
    if (header.tensor_version != static_cast<uint32_t>(cfg.tensor_version) ||
        header.tensor_width != static_cast<uint32_t>(cfg.input_size)) {
        throw std::runtime_error("position file tensor contract differs from the checkpoint");
    }
    if (header.requested_games == 0 || header.completed_games != header.requested_games ||
        header.solver_failures != 0 || header.record_count == 0 ||
        header.payload_digest == 0) {
        throw std::runtime_error("position file is incomplete or records failed solves");
    }
    const uint64_t expected_bytes = sizeof(header) +
        header.record_count * sizeof(endgame2v2::PositionRecord);
    if (std::filesystem::file_size(opt.positions) != expected_bytes) {
        throw std::runtime_error("position file size disagrees with its header");
    }
}

bool is_held_out(uint64_t seed, uint64_t game_id, double fraction) {
    const uint64_t hash = endgame_tool::stable_split_hash(seed, game_id);
    constexpr uint64_t scale = UINT64_C(1000000000);
    return hash % scale < static_cast<uint64_t>(fraction * static_cast<double>(scale));
}

void encode(const BoardStateT<G>& board, int perspective,
            const PrecomputedTables& tables, float* destination) {
    GameContextT<G> context;
    rebuild_context_from_board<G>(board, context);
    generate_tensor<G>(board, context, perspective, tables, destination);
}

struct Measurement {
    uint64_t game_id = 0;
    uint8_t origin = 0;
    double exact = 0.0;
    double network = 0.0;
    double backup = 0.0;
    double network_error = 0.0;
    double backup_error = 0.0;
    double delta = 0.0;
};

double quantile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double position = p * static_cast<double>(values.size() - 1);
    const size_t lower = static_cast<size_t>(std::floor(position));
    const size_t upper = static_cast<size_t>(std::ceil(position));
    const double weight = position - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

struct CoreStats {
    double mean_delta = 0.0;
    double fraction_worse = 0.0;
    double backup_bias = 0.0;
    double network_bias = 0.0;
    double mean_backup_error = 0.0;
    double mean_network_error = 0.0;
    double median_delta = 0.0;
};

CoreStats core_stats(const std::vector<const Measurement*>& rows) {
    CoreStats stats;
    if (rows.empty()) return stats;
    std::vector<double> deltas;
    deltas.reserve(rows.size());
    for (const Measurement* row : rows) {
        stats.mean_delta += row->delta;
        stats.fraction_worse += row->delta > 0.0 ? 1.0 : 0.0;
        stats.backup_bias += row->backup - row->exact;
        stats.network_bias += row->network - row->exact;
        stats.mean_backup_error += row->backup_error;
        stats.mean_network_error += row->network_error;
        deltas.push_back(row->delta);
    }
    const double n = static_cast<double>(rows.size());
    stats.mean_delta /= n;
    stats.fraction_worse /= n;
    stats.backup_bias /= n;
    stats.network_bias /= n;
    stats.mean_backup_error /= n;
    stats.mean_network_error /= n;
    stats.median_delta = quantile(std::move(deltas), 0.5);
    return stats;
}

Json stats_json(const std::vector<const Measurement*>& rows,
                int bootstrap_replicates, std::mt19937_64& rng) {
    if (rows.empty()) return Json{{"count", 0}};
    const CoreStats stats = core_stats(rows);
    std::set<uint64_t> games;
    std::vector<double> deltas;
    for (const Measurement* row : rows) {
        games.insert(row->game_id);
        deltas.push_back(row->delta);
    }
    Json result{{"count", rows.size()},
                {"source_games", games.size()},
                {"mean_delta", stats.mean_delta},
                {"fraction_worse", stats.fraction_worse},
                {"signed_backup_bias", stats.backup_bias},
                {"signed_network_bias", stats.network_bias},
                {"mean_backup_abs_error", stats.mean_backup_error},
                {"mean_network_abs_error", stats.mean_network_error},
                {"delta_quantiles", Json{{"p50", quantile(deltas, 0.50)},
                                          {"p90", quantile(deltas, 0.90)},
                                          {"p95", quantile(deltas, 0.95)},
                                          {"p99", quantile(deltas, 0.99)}}}};

    if (bootstrap_replicates == 0 || games.empty()) return result;
    std::map<uint64_t, std::vector<const Measurement*>> by_game;
    for (const Measurement* row : rows) by_game[row->game_id].push_back(row);
    std::vector<uint64_t> game_ids(games.begin(), games.end());
    std::uniform_int_distribution<size_t> pick(0, game_ids.size() - 1);
    std::map<std::string, std::vector<double>> samples;
    for (int b = 0; b < bootstrap_replicates; ++b) {
        std::vector<const Measurement*> replicate;
        for (size_t i = 0; i < game_ids.size(); ++i) {
            const auto& group = by_game[game_ids[pick(rng)]];
            replicate.insert(replicate.end(), group.begin(), group.end());
        }
        const CoreStats s = core_stats(replicate);
        samples["mean_delta"].push_back(s.mean_delta);
        samples["fraction_worse"].push_back(s.fraction_worse);
        samples["signed_backup_bias"].push_back(s.backup_bias);
        samples["median_delta"].push_back(s.median_delta);
    }
    Json cis = Json::object();
    for (auto& [name, values] : samples) {
        cis[name] = Json{{"lower", quantile(values, 0.025)},
                         {"upper", quantile(values, 0.975)}};
    }
    result["game_cluster_bootstrap_95ci"] = std::move(cis);
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        if (const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
            no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset: it changes tensor features");
        }
        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const auto contract =
            endgame_tool::validate_baseline_contract<G>(opt.baseline_config, cfg);
        if (contract.lucky_yams && *contract.lucky_yams != opt.lucky_yams) {
            throw std::runtime_error("Lucky Yams rule differs from baseline YAML");
        }
        const torch::Device device = torch::cuda::is_available()
            ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        ModelTrainer holder(cfg, device);
        holder.load_weights(opt.checkpoint);
        holder.model_mut().eval();

        std::ifstream input(opt.positions, std::ios::binary);
        if (!input) throw std::runtime_error("cannot read " + opt.positions);
        endgame2v2::PositionFileHeader header;
        input.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!input) throw std::runtime_error("cannot read position header");
        validate_header(opt, header, cfg);
        const int horizon = opt.horizon < 0 ? static_cast<int>(header.exact_through) : opt.horizon;
        if (horizon < 1 || horizon > static_cast<int>(header.exact_through)) {
            throw std::runtime_error("requested horizon has no exact labels");
        }

        std::mt19937_64 sample_rng(opt.seed);
        std::vector<endgame2v2::PositionRecord> sample;
        sample.reserve(static_cast<size_t>(opt.limit));
        uint64_t eligible = 0;
        uint64_t digest = endgame2v2::kFnv1aOffset;
        std::vector<endgame2v2::PositionRecord> chunk(8192);
        uint64_t read = 0;
        while (read < header.record_count) {
            const uint64_t count = std::min<uint64_t>(chunk.size(), header.record_count - read);
            input.read(reinterpret_cast<char*>(chunk.data()),
                       static_cast<std::streamsize>(count * sizeof(chunk[0])));
            if (!input) throw std::runtime_error("position file truncated");
            digest = endgame2v2::digest_bytes(
                digest, chunk.data(), static_cast<size_t>(count) * sizeof(chunk[0]));
            for (uint64_t i = 0; i < count; ++i) {
                const auto& record = chunk[static_cast<size_t>(i)];
                if (record.exact == 0 || record.horizon != horizon ||
                    !is_held_out(opt.seed, record.game_id, opt.holdout_fraction)) {
                    continue;
                }
                ++eligible;
                if (sample.size() < static_cast<size_t>(opt.limit)) {
                    sample.push_back(record);
                } else {
                    std::uniform_int_distribution<uint64_t> pick(0, eligible - 1);
                    const uint64_t chosen = pick(sample_rng);
                    if (chosen < sample.size()) sample[static_cast<size_t>(chosen)] = record;
                }
            }
            read += count;
        }
        if (digest != header.payload_digest) {
            throw std::runtime_error("position payload digest mismatch");
        }
        if (sample.empty()) throw std::runtime_error("held-out sample contains no exact records");
        std::shuffle(sample.begin(), sample.end(), sample_rng);

        PrecomputedTables tables;
        init_precomputed_tables(tables);
        std::vector<Measurement> measurements;
        measurements.reserve(sample.size());
        for (size_t begin = 0; begin < sample.size(); begin += static_cast<size_t>(opt.batch)) {
            const size_t end = std::min(sample.size(), begin + static_cast<size_t>(opt.batch));
            const size_t n = end - begin;
            std::vector<float> own_rows(n * G::kTensorSize);
            std::vector<int> offsets(n), counts(n);
            std::vector<std::unique_ptr<SolverBuffers>> buffers;
            buffers.reserve(n);
            int child_count = 0;
            for (size_t i = 0; i < n; ++i) {
                const auto& record = sample[begin + i];
                encode(record.board, record.perspective_player, tables,
                       own_rows.data() + i * G::kTensorSize);
                auto solver_buffers = std::make_unique<SolverBuffers>();
                GameContextT<G> context;
                rebuild_context_from_board<G>(record.board, context);
                GameStateT<G> live{};
                live.board = record.board;
                live.rolls_left = 2;
                solver_get_requests<G>(live, context, tables, *solver_buffers);
                offsets[i] = child_count;
                counts[i] = solver_buffers->request_count;
                child_count += counts[i];
                buffers.push_back(std::move(solver_buffers));
            }
            std::vector<float> child_rows(static_cast<size_t>(child_count) * G::kTensorSize);
            for (size_t i = 0; i < n; ++i) {
                const auto& record = sample[begin + i];
                GameContextT<G> context;
                rebuild_context_from_board<G>(record.board, context);
                for (int c = 0; c < counts[i]; ++c) {
                    const auto child = exact_make_canonical_afterstate<G>(
                        record.board, context, buffers[i]->requests[c]);
                    encode(child.board, child.perspective_player, tables,
                           child_rows.data() +
                               static_cast<size_t>(offsets[i] + c) * G::kTensorSize);
                }
            }
            std::vector<float> own_values, child_values;
            endgame_tool::pooled_forward<G>(holder.model_mut(), device, own_rows.data(),
                                            static_cast<int>(n), cfg.input_size, own_values);
            endgame_tool::pooled_forward<G>(holder.model_mut(), device, child_rows.data(),
                                            child_count, cfg.input_size, child_values);
            for (size_t i = 0; i < n; ++i) {
                const auto& record = sample[begin + i];
                for (int c = 0; c < counts[i]; ++c) {
                    buffers[i]->evs[c] = child_values[static_cast<size_t>(offsets[i] + c)];
                }
                GameContextT<G> context;
                rebuild_context_from_board<G>(record.board, context);
                const double mover = solver_compute_pre_roll_ev<G>(
                    record.board, context, tables, *buffers[i]);
                const double backup = std::clamp(
                    endgame_value_for_player<G>(mover, record.board.current_player,
                                                record.perspective_player),
                    0.0, 1.0);
                Measurement row;
                row.game_id = record.game_id;
                row.origin = record.origin;
                row.exact = record.target;
                row.network = own_values[i];
                row.backup = backup;
                row.network_error = std::abs(row.network - row.exact);
                row.backup_error = std::abs(row.backup - row.exact);
                row.delta = row.backup_error - row.network_error;
                measurements.push_back(row);
            }
        }

        std::vector<const Measurement*> all;
        std::map<uint8_t, std::vector<const Measurement*>> by_origin;
        std::map<uint64_t, std::vector<const Measurement*>> by_game;
        for (const auto& row : measurements) {
            all.push_back(&row);
            by_origin[row.origin].push_back(&row);
            by_game[row.game_id].push_back(&row);
        }
        std::mt19937_64 bootstrap_rng(opt.seed ^ UINT64_C(0x42535452504c4349));
        Json report;
        report["schema_version"] = 1;
        report["tool"] = "backup_quality_2v2";
        report["git"] = endgame_tool::git_identity();
        report["checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        report["checkpoint_hash"] = Json{{"algorithm", "fnv1a64"},
                                           {"value", endgame_tool::file_hash(
                                                opt.checkpoint + ".model")}};
        report["positions"] = std::filesystem::absolute(opt.positions).string();
        report["corpus_payload_digest"] = endgame_tool::hex_u64(header.payload_digest);
        report["corpus_digest"] = endgame_tool::hex_u64(header.corpus_digest);
        report["corpus_checkpoint_hash"] = std::string(header.checkpoint_hash);
        report["horizon"] = horizon;
        report["seed"] = opt.seed;
        report["holdout_fraction"] = opt.holdout_fraction;
        report["eligible_records"] = eligible;
        report["sample_size"] = measurements.size();
        report["bootstrap_replicates"] = opt.bootstrap_replicates;
        report["overall"] = stats_json(all, opt.bootstrap_replicates, bootstrap_rng);
        report["by_origin"] = Json::object();
        for (auto& [origin, rows] : by_origin) {
            report["by_origin"][origin_name(origin)] =
                stats_json(rows, opt.bootstrap_replicates, bootstrap_rng);
        }
        report["by_source_game"] = Json::array();
        for (auto& [game_id, rows] : by_game) {
            Json entry = stats_json(rows, 0, bootstrap_rng);
            entry["game_id"] = game_id;
            report["by_source_game"].push_back(std::move(entry));
        }
        endgame_tool::write_json_atomic(opt.out, report);
        std::cout << "D_" << horizon << ": " << measurements.size() << " records from "
                  << by_game.size() << " held-out games\n"
                  << "  mean delta (backup error - network error): "
                  << report["overall"]["mean_delta"] << "\n"
                  << "  fraction worse: " << report["overall"]["fraction_worse"] << "\n"
                  << "Wrote " << opt.out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "backup_quality_2v2: " << error.what() << "\n";
        return 1;
    }
}
