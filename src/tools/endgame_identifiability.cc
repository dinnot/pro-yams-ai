// ---------------------------------------------------------------------------
// endgame_identifiability — does the input tensor determine V*?
//
// Doc 21 §4.2. Every error budget in the endgame programme assumes the network
// could in principle reach V* exactly. That is only true if the input actually
// distinguishes positions with different values. If two boards with different
// V* produce the same tensor, no network of any width can separate them, and
// the error on that pair is a hard floor.
//
// Method: generate each exact validation record's tensor, hash it, and group.
// Any hash appearing more than once is re-generated and compared byte-for-byte,
// so a 64-bit collision cannot be mistaken for a real one.
//
// The headline number is the irreducible KL. Within a group of records sharing
// one tensor, the best any model can do is predict the group mean — cross
// entropy is minimised at p = mean(y). So the floor that identifiability alone
// imposes is
//
//     E[ H(mean of group) ] - E[ H(y) ]
//
// which is the Jensen gap, in the same KL units as the ~0.016 the trained model
// currently sits at. If this comes back near zero, identifiability is fine and
// the remaining error is capacity or optimisation. If it comes back near 0.016,
// it is the whole answer and a wider network is pointless.
//
// The DP tables must be live: PRO_YAMS_NO_DP=1 zeroes DP-derived features, which
// would manufacture collisions that do not exist.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "endgame/corpus.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::is_shell_target;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string corpus_manifest;
    std::string json_out;
    int width = Yams1v1::kTensorSize;
    int min_horizon = 1;
    int max_horizon = -1;
    bool validation = true;
};

void usage() {
    std::cout
        << "endgame_identifiability — do different V* share an input tensor?\n\n"
        << "Required:\n"
        << "  --corpus MANIFEST      corpus manifest.json\n\n"
        << "Options:\n"
        << "  --width N              input width to test, default full tensor ("
        << Yams1v1::kTensorSize << ")\n"
        << "                         SP10-256 uses 986, RunB-512 uses 1010\n"
        << "  --train                test the train split instead of validation\n"
        << "  --min-horizon N        default 1\n"
        << "  --max-horizon K        default: the corpus frontier\n"
        << "  --json-out PATH        machine-readable report\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--corpus") opt.corpus_manifest = next("--corpus");
        else if (arg == "--width") opt.width = std::stoi(next("--width"));
        else if (arg == "--train") opt.validation = false;
        else if (arg == "--min-horizon") opt.min_horizon = std::stoi(next("--min-horizon"));
        else if (arg == "--max-horizon") opt.max_horizon = std::stoi(next("--max-horizon"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (opt.corpus_manifest.empty()) throw std::runtime_error("--corpus is required");
    if (opt.width <= 0 || opt.width > Yams1v1::kTensorSize) {
        throw std::runtime_error("--width is outside the tensor");
    }
    return opt;
}

void require_full_dp_tables() {
    const char* value = std::getenv("PRO_YAMS_NO_DP");
    if (value != nullptr && value[0] != '\0' && value[0] != '0') {
        throw std::runtime_error(
            "PRO_YAMS_NO_DP must be unset: zeroed DP features would fabricate collisions");
    }
}

double binary_entropy(double y) {
    if (y <= 0.0 || y >= 1.0) return 0.0;
    return -(y * std::log(y) + (1.0 - y) * std::log1p(-y));
}

void encode(const CorpusRecord& record, const PrecomputedTables& tables,
            int width, std::vector<float>& out) {
    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(record.board, ctx);
    std::array<float, Yams1v1::kTensorSize> full{};
    generate_tensor<Yams1v1>(record.board, ctx, record.perspective_player,
                             tables, full.data());
    out.assign(full.begin(), full.begin() + width);
}

uint64_t hash_tensor(const std::vector<float>& tensor) {
    return endgame_tool::fnv1a_bytes(
        reinterpret_cast<const char*>(tensor.data()),
        tensor.size() * sizeof(float));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        require_full_dp_tables();

        const std::filesystem::path manifest_path(opt.corpus_manifest);
        const Json manifest = endgame_tool::load_json(manifest_path);
        GameRules rules;
        rules.yams_first_roll_bonus =
            manifest.at("rules").at("lucky_yams").get<bool>();
        set_game_rules(rules);
        const int corpus_k =
            manifest.at("corpus").at("max_exact_horizon").get<int>();
        const int max_horizon = opt.max_horizon < 0 ? corpus_k : opt.max_horizon;

        std::vector<CorpusRecord> records;
        const char* key = opt.validation ? "validation_shards" : "train_shards";
        for (const Json& entry : manifest.at("corpus").at(key)) {
            std::filesystem::path path(entry.at("path").get<std::string>());
            if (path.is_relative()) path = manifest_path.parent_path() / path;
            CorpusShard shard = endgame::read_corpus_shard(path.string(), {});
            for (CorpusRecord& record : shard.records) {
                if (!is_shell_target(record.target_kind)) continue;
                if (record.horizon < opt.min_horizon ||
                    record.horizon > max_horizon) {
                    continue;
                }
                records.push_back(std::move(record));
            }
        }
        if (records.empty()) throw std::runtime_error("no exact records in window");

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        std::cout << "Hashing " << records.size() << " tensors at width "
                  << opt.width << " ...\n" << std::flush;
        std::unordered_map<uint64_t, std::vector<size_t>> by_hash;
        by_hash.reserve(records.size() * 2);
        std::vector<float> tensor;
        for (size_t i = 0; i < records.size(); ++i) {
            encode(records[i], tables, opt.width, tensor);
            by_hash[hash_tensor(tensor)].push_back(i);
        }

        // Re-generate every candidate group and split it by exact bytes, so a
        // 64-bit hash collision is never reported as an identifiability failure.
        std::vector<std::vector<size_t>> groups;
        for (auto& [hash, indices] : by_hash) {
            if (indices.size() < 2) continue;
            std::vector<std::vector<float>> tensors;
            std::vector<std::vector<size_t>> buckets;
            for (const size_t index : indices) {
                encode(records[index], tables, opt.width, tensor);
                bool placed = false;
                for (size_t b = 0; b < tensors.size(); ++b) {
                    if (tensors[b] == tensor) {
                        buckets[b].push_back(index);
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    tensors.push_back(tensor);
                    buckets.push_back({index});
                }
            }
            for (auto& bucket : buckets) {
                if (bucket.size() >= 2) groups.push_back(std::move(bucket));
            }
        }

        size_t colliding_records = 0;
        size_t distinct_board_groups = 0;
        double max_spread = 0.0;
        double kl_sum = 0.0;
        double mae_sum = 0.0;
        std::map<int, size_t> groups_by_horizon;
        for (const std::vector<size_t>& group : groups) {
            colliding_records += group.size();
            double mean = 0.0;
            double lo = 1.0;
            double hi = 0.0;
            for (const size_t index : group) {
                const double y = records[index].target;
                mean += y;
                lo = std::min(lo, y);
                hi = std::max(hi, y);
            }
            mean /= static_cast<double>(group.size());
            max_spread = std::max(max_spread, hi - lo);
            const double group_entropy = binary_entropy(mean);
            for (const size_t index : group) {
                const double y = records[index].target;
                kl_sum += group_entropy - binary_entropy(y);
                mae_sum += std::abs(y - mean);
            }
            groups_by_horizon[records[group.front()].horizon] += 1;
            bool distinct_boards = false;
            for (size_t a = 1; a < group.size(); ++a) {
                if (std::memcmp(&records[group[a]].board,
                                &records[group[0]].board,
                                sizeof(BoardState)) != 0) {
                    distinct_boards = true;
                    break;
                }
            }
            if (distinct_boards) ++distinct_board_groups;
        }

        const double n = static_cast<double>(records.size());
        const double irreducible_kl = kl_sum / n;
        const double irreducible_mae = mae_sum / n;

        std::cout << std::fixed;
        std::cout << "\nrecords tested       " << records.size() << "\n"
                  << "input width          " << opt.width << "\n"
                  << "colliding groups     " << groups.size() << "\n"
                  << "  of which distinct boards " << distinct_board_groups << "\n"
                  << "colliding records    " << colliding_records << " ("
                  << std::setprecision(4)
                  << (100.0 * static_cast<double>(colliding_records) / n) << "%)\n"
                  << "max target spread    " << std::setprecision(6) << max_spread << "\n"
                  << "irreducible KL       " << std::setprecision(8) << irreducible_kl << "\n"
                  << "irreducible MAE      " << irreducible_mae << "\n";
        if (!groups_by_horizon.empty()) {
            std::cout << "groups by horizon   ";
            for (const auto& [horizon, count] : groups_by_horizon) {
                std::cout << " D_" << horizon << ":" << count;
            }
            std::cout << "\n";
        }
        std::cout << "\nInterpretation: irreducible KL is the floor identifiability alone\n"
                     "imposes, in the same units as the trained model's ~0.016 (doc 21 §4.1).\n";

        if (!opt.json_out.empty()) {
            Json report;
            report["tool"] = "endgame_identifiability";
            report["corpus"] = std::filesystem::absolute(manifest_path).string();
            report["split"] = opt.validation ? "validation" : "train";
            report["input_width"] = opt.width;
            report["min_horizon"] = opt.min_horizon;
            report["max_horizon"] = max_horizon;
            report["records"] = records.size();
            report["colliding_groups"] = groups.size();
            report["colliding_groups_with_distinct_boards"] = distinct_board_groups;
            report["colliding_records"] = colliding_records;
            report["max_target_spread"] = max_spread;
            report["irreducible_kl"] = irreducible_kl;
            report["irreducible_mae"] = irreducible_mae;
            Json by_horizon = Json::object();
            for (const auto& [horizon, count] : groups_by_horizon) {
                by_horizon[std::to_string(horizon)] = count;
            }
            report["groups_by_horizon"] = std::move(by_horizon);
            endgame_tool::write_json_atomic(opt.json_out, report);
            std::cout << "wrote " << opt.json_out << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_identifiability: " << error.what() << "\n";
        return 1;
    }
}
