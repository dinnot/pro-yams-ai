// Fail-closed structural/provenance gate for a generated 2v2 position corpus.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/constants.h"
#include "engine/game_traits.h"
#include "model/trainer.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/endgame_position_file_2v2.h"

namespace {

using G = Yams2v2;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string positions;
    std::string out = "endgame_verify_2v2.json";
    int require_cohort = 0;
    int min_inference_verified_games = 0;
    int min_exact_trajectory_games = 0;
    bool require_policy_attribution = false;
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
        else if (arg == "--require-cohort") opt.require_cohort = std::stoi(next("--require-cohort"));
        else if (arg == "--min-verified-games" ||
                 arg == "--min-inference-verified-games") {
            opt.min_inference_verified_games = std::stoi(next(arg.c_str()));
        } else if (arg == "--min-exact-trajectory-games") {
            opt.min_exact_trajectory_games =
                std::stoi(next("--min-exact-trajectory-games"));
        } else if (arg == "--require-policy-attribution") {
            opt.require_policy_attribution = true;
        } else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_set = true; }
        else if (arg == "-h" || arg == "--help") {
            std::cout
                << "endgame_verify_2v2 --checkpoint STEM --positions FILE "
                   "--lucky-yams|--no-lucky-yams [options]\n"
                << "  --baseline-config FILE   default checkpoint-dir/config.yaml\n"
                << "  --out FILE               default endgame_verify_2v2.json\n"
                << "  --require-cohort N       require generator cohort >= N\n"
                << "  --min-inference-verified-games N\n"
                << "                           require N tensor/EV-verified games\n"
                << "  --min-exact-trajectory-games N\n"
                << "                           require N exact cohort-1 ordinary trajectories\n"
                << "  --require-policy-attribution\n"
                << "                           require near-tie attribution at production cohort\n";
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
    if (opt.require_cohort < 0 || opt.min_inference_verified_games < 0 ||
        opt.min_exact_trajectory_games < 0) {
        throw std::runtime_error("gate thresholds cannot be negative");
    }
    return opt;
}

struct RootGroup {
    uint64_t game_id = 0;
    uint16_t horizon = 0;
    uint32_t records = 0;
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void validate_coefficients(const BoardStateT<G>& board) {
    std::array<int, kNumColumns> actual{};
    std::array<int, kNumColumns> expected{};
    for (int i = 0; i < kNumColumns; ++i) {
        actual[static_cast<size_t>(i)] = board.coefficients[i];
        expected[static_cast<size_t>(i)] = kCoefficients[i];
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    require(actual == expected, "record has an invalid coefficient permutation");
}

double quantile(std::vector<uint32_t> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(
        p * static_cast<double>(values.size() - 1));
    return values[index];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const auto contract =
            endgame_tool::validate_baseline_contract<G>(opt.baseline_config, cfg);
        if (contract.lucky_yams) {
            require(*contract.lucky_yams == opt.lucky_yams,
                    "Lucky Yams rule differs from baseline YAML");
        }
        const std::string checkpoint_hash =
            endgame_tool::file_hash(opt.checkpoint + ".model");
        const std::string config_hash = endgame_tool::file_hash(opt.baseline_config);

        std::ifstream input(opt.positions, std::ios::binary);
        require(static_cast<bool>(input), "cannot open position file");
        endgame2v2::PositionFileHeader header;
        input.read(reinterpret_cast<char*>(&header), sizeof(header));
        require(static_cast<bool>(input), "cannot read position header");
        require(header.magic == endgame2v2::kPositionFileMagic &&
                    header.schema_version == endgame2v2::kPositionFileSchemaVersion &&
                    header.header_size == sizeof(header),
                "position file is not provenance-complete v4");
        require(header.corpus_digest != 0 &&
                    endgame2v2::compute_corpus_digest(header) == header.corpus_digest,
                "corpus provenance digest mismatch");
        require(header.total_cells == G::kTotalCells,
                "position file is for a different board");
        require(header.rules_version == endgame2v2::kRulesVersion &&
                    header.lucky_yams <= 1 &&
                    static_cast<bool>(header.lucky_yams) == opt.lucky_yams,
                "position file rules contract does not match");
        require(header.tensor_version == static_cast<uint32_t>(cfg.tensor_version) &&
                    header.tensor_width == static_cast<uint32_t>(cfg.input_size),
                "position tensor contract does not match checkpoint");
        require(header.checkpoint_hash[16] == '\0' &&
                    header.baseline_config_hash[16] == '\0' &&
                    std::string(header.checkpoint_hash) == checkpoint_hash &&
                    std::string(header.baseline_config_hash) == config_hash,
                "position provenance hashes do not match inputs");
        require(header.requested_games > 0 &&
                    header.completed_games == header.requested_games &&
                    header.solver_failures == 0 && header.record_count > 0,
                "corpus is incomplete or contains failed solves");
        require(header.sibling_through <= header.exact_through &&
                    header.exact_through < G::kTotalCells,
                "corpus frontiers are invalid");
        require(header.cohort >= static_cast<uint32_t>(opt.require_cohort),
                "generator cohort is below the hard-gate requirement");
        require(header.inference_verified_games >=
                    static_cast<uint32_t>(opt.min_inference_verified_games),
                "too few games received tensor/EV verification");
        require(header.exact_trajectory_verified_games >=
                    static_cast<uint32_t>(opt.min_exact_trajectory_games),
                "too few cohort-1 trajectories matched ordinary gameplay exactly");
        if (opt.require_policy_attribution) {
            require(header.policy_attribution_verified_games >=
                        static_cast<uint32_t>(opt.min_inference_verified_games) &&
                        header.policy_attribution_verified_games > 0,
                    "production-cohort policy attribution was not run");
        }
        require(std::isfinite(header.max_inference_abs_delta) &&
                    header.max_inference_abs_delta <= header.inference_abs_tolerance,
                "recorded pooled-vs-per-game EV delta exceeds its tolerance");
        require(std::isfinite(header.max_policy_regret) &&
                    header.max_policy_regret <= header.policy_regret_tolerance,
                "recorded policy regret exceeds its near-tie tolerance");
        const uint64_t expected_size = sizeof(header) +
            header.record_count * sizeof(endgame2v2::PositionRecord);
        require(std::filesystem::file_size(opt.positions) == expected_size,
                "file size disagrees with record_count");

        const size_t horizons = static_cast<size_t>(G::kTotalCells + 1);
        const size_t game_horizons =
            static_cast<size_t>(header.requested_games) * horizons;
        std::vector<uint8_t> chosen(game_horizons, 0);
        std::vector<uint16_t> siblings(game_horizons, 0);
        std::vector<uint8_t> sibling_roots(game_horizons, 0);
        std::vector<uint8_t> root_pre(static_cast<size_t>(header.requested_games), 0);
        std::vector<uint64_t> horizon_total(horizons, 0);
        std::vector<uint64_t> horizon_exact(horizons, 0);
        std::array<uint64_t, 3> origin_total{0, 0, 0};
        std::unordered_map<uint64_t, RootGroup> root_groups;
        root_groups.reserve(static_cast<size_t>(header.root_count));

        uint64_t digest = endgame2v2::kFnv1aOffset;
        std::vector<endgame2v2::PositionRecord> chunk(8192);
        uint64_t read = 0;
        while (read < header.record_count) {
            const uint64_t count = std::min<uint64_t>(chunk.size(), header.record_count - read);
            input.read(reinterpret_cast<char*>(chunk.data()),
                       static_cast<std::streamsize>(count * sizeof(chunk[0])));
            require(static_cast<bool>(input), "position payload is truncated");
            digest = endgame2v2::digest_bytes(
                digest, chunk.data(), static_cast<size_t>(count) * sizeof(chunk[0]));
            for (uint64_t i = 0; i < count; ++i) {
                const auto& record = chunk[static_cast<size_t>(i)];
                require(record.game_id >= 1 && record.game_id <= header.requested_games,
                        "record game_id is outside the declared source games");
                require(record.horizon <= G::kTotalCells &&
                            record.horizon == G::kTotalCells - record.board.cells_filled,
                        "record horizon disagrees with its board");
                require(record.board.current_player >= 0 &&
                            record.board.current_player < G::kNumPlayers &&
                            record.perspective_player >= 0 &&
                            record.perspective_player < G::kNumPlayers,
                        "record has an invalid player index");
                require(record.exact <= 1 && record.origin <=
                            static_cast<uint8_t>(endgame2v2::Origin::kRootPre),
                        "record has an invalid boolean/origin tag");
                if (record.exact) {
                    require(std::isfinite(record.target) && record.target >= 0.0 &&
                                record.target <= 1.0,
                            "exact target is not a probability");
                } else {
                    require(record.target == 0.5, "unset target must retain the 0.5 sentinel");
                }
                validate_coefficients(record.board);

                const size_t game = static_cast<size_t>(record.game_id - 1);
                const size_t key = game * horizons + record.horizon;
                ++horizon_total[record.horizon];
                if (record.exact) ++horizon_exact[record.horizon];
                ++origin_total[record.origin];
                const auto origin = static_cast<endgame2v2::Origin>(record.origin);
                if (origin == endgame2v2::Origin::kRootPre) {
                    require(record.horizon == G::kTotalCells && record.root_id == 0 &&
                                !record.exact &&
                                record.perspective_player == record.board.current_player,
                            "root-pre record has invalid topology");
                    require(++root_pre[game] == 1, "duplicate root-pre record for a game");
                } else {
                    if (record.horizon > 0) {
                        const int expected_perspective =
                            (record.board.current_player + G::kNumPlayers - 1) %
                            G::kNumPlayers;
                        require(record.perspective_player == expected_perspective,
                                "afterstate perspective is not the player who placed");
                    }
                    require(record.root_id != 0, "afterstate has no root_id");
                    if (origin == endgame2v2::Origin::kChosen) {
                        const bool should_be_exact =
                            record.horizon >= 1 &&
                            record.horizon <= header.exact_through;
                        require(static_cast<bool>(record.exact) == should_be_exact,
                                "chosen record exactness disagrees with the frontier");
                        require(++chosen[key] == 1,
                                "duplicate chosen record at a game/horizon");
                        if (record.horizon >= 1 &&
                            record.horizon <= header.sibling_through) {
                            auto [it, inserted] = root_groups.emplace(
                                record.root_id,
                                RootGroup{record.game_id, record.horizon, 0});
                            require(inserted || (it->second.game_id == record.game_id &&
                                                 it->second.horizon == record.horizon),
                                    "root_id crosses games or horizons");
                            if (inserted) {
                                require(++sibling_roots[key] == 1,
                                        "multiple sibling roots at a game/horizon");
                            }
                            ++it->second.records;
                        }
                    } else {
                        require(record.horizon >= 1 &&
                                    record.horizon <= header.sibling_through && record.exact,
                                "sibling record is outside the exact sibling frontier");
                        require(siblings[key] < UINT16_MAX,
                                "implausibly large sibling group");
                        ++siblings[key];
                        auto [it, inserted] = root_groups.emplace(
                            record.root_id,
                            RootGroup{record.game_id, record.horizon, 0});
                        require(inserted || (it->second.game_id == record.game_id &&
                                             it->second.horizon == record.horizon),
                                "root_id crosses games or horizons");
                        if (inserted) {
                            require(++sibling_roots[key] == 1,
                                    "multiple sibling roots at a game/horizon");
                        }
                        ++it->second.records;
                    }
                }
            }
            read += count;
        }
        require(digest == header.payload_digest, "payload digest mismatch");

        for (uint64_t game_id = 1; game_id <= header.requested_games; ++game_id) {
            const size_t game = static_cast<size_t>(game_id - 1);
            require(root_pre[game] == 1, "source game lacks one opening root");
            for (int h = 0; h < G::kTotalCells; ++h) {
                const size_t key = game * horizons + static_cast<size_t>(h);
                require(chosen[key] == 1,
                        "source game lacks exactly one chosen action at a horizon");
                if (h >= 1 && h <= static_cast<int>(header.sibling_through)) {
                    require(sibling_roots[key] == 1,
                            "source game lacks one complete sibling root");
                } else {
                    require(sibling_roots[key] == 0 && siblings[key] == 0,
                            "source game has siblings outside the sibling frontier");
                }
            }
        }
        require(root_groups.size() == header.root_count,
                "distinct sibling root count disagrees with header");
        const uint64_t expected_roots =
            header.requested_games * static_cast<uint64_t>(header.sibling_through);
        require(header.root_count == expected_roots,
                "root_count is not games times sibling frontier");
        std::vector<uint32_t> group_sizes;
        group_sizes.reserve(root_groups.size());
        for (const auto& [id, group] : root_groups) {
            (void)id;
            require(group.records >= 1 && group.records <= kMaxAfterstateRequests,
                    "sibling group size is outside the legal action-set bound");
            group_sizes.push_back(group.records);
        }

        Json horizon_json = Json::object();
        for (size_t h = 0; h < horizons; ++h) {
            if (horizon_total[h] == 0) continue;
            horizon_json[std::to_string(h)] =
                Json{{"records", horizon_total[h]}, {"exact", horizon_exact[h]}};
        }
        Json report;
        report["schema_version"] = 1;
        report["tool"] = "endgame_verify_2v2";
        report["git"] = endgame_tool::git_identity();
        report["positions"] = std::filesystem::absolute(opt.positions).string();
        report["checkpoint_hash"] = checkpoint_hash;
        report["payload_digest"] = endgame_tool::hex_u64(header.payload_digest);
        report["corpus_digest"] = endgame_tool::hex_u64(header.corpus_digest);
        report["source_games"] = header.requested_games;
        report["record_count"] = header.record_count;
        report["root_count"] = header.root_count;
        report["cohort"] = header.cohort;
        report["inference_verified_games"] = header.inference_verified_games;
        report["exact_trajectory_verified_games"] =
            header.exact_trajectory_verified_games;
        report["policy_attribution_verified_games"] =
            header.policy_attribution_verified_games;
        report["inference_verified_turns"] = header.inference_verified_turns;
        report["attributed_policy_divergences"] =
            header.attributed_policy_divergences;
        report["inference_abs_tolerance"] = header.inference_abs_tolerance;
        report["policy_regret_tolerance"] = header.policy_regret_tolerance;
        report["max_inference_abs_delta"] = header.max_inference_abs_delta;
        report["max_policy_regret"] = header.max_policy_regret;
        report["origin_counts"] = Json{{"chosen", origin_total[0]},
                                         {"sibling", origin_total[1]},
                                         {"root_pre", origin_total[2]}};
        report["horizons"] = std::move(horizon_json);
        report["sibling_group_size"] = Json{{"min", quantile(group_sizes, 0.0)},
                                              {"median", quantile(group_sizes, 0.5)},
                                              {"p90", quantile(group_sizes, 0.9)},
                                              {"max", quantile(group_sizes, 1.0)}};
        report["passed"] = true;
        endgame_tool::write_json_atomic(opt.out, report);
        std::cout << "PASS: " << header.record_count << " records, "
                  << header.requested_games << " source games, " << header.root_count
                  << " complete sibling groups; digest/provenance/composition valid\n"
                  << "Wrote " << opt.out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_verify_2v2: " << error.what() << "\n";
        return 1;
    }
}
