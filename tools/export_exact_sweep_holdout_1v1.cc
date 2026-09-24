// Reproduce Sweep-v1's D1..D7 position holdouts with its original pool order,
// GCC std::shuffle and seed. Never train or simulate gameplay.
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <unordered_set>
#include <vector>
#include <nlohmann/json.hpp>
#include "endgame/corpus.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: export_exact_sweep_holdout_1v1 OUTPUT_STEM");
    const std::string output = argv[1];
    for (const auto suffix : {".f32", ".labels.csv", ".json"})
        if (std::filesystem::exists(output + suffix)) throw std::runtime_error("refusing overwrite");
    std::map<int, std::vector<endgame::CorpusRecord>> candidates;
    nlohmann::json inputs = nlohmann::json::array();
    endgame::CorpusShardMetadata metadata;
    size_t total_read = 0;
    for (const std::string name : {"pool_k7_b0", "pool_k8_b1", "pool_k8_b2", "pool_k8_b3"}) {
        const auto dir = std::filesystem::path("artifacts/endgame_pilot") / name;
        nlohmann::json manifest;
        std::ifstream(dir / "pool_manifest.json") >> manifest;
        if (!manifest.at("rules").at("lucky_yams").get<bool>()) throw std::runtime_error("wrong rules");
        for (const auto& shard : manifest.at("pool").at("shards")) {
            const auto path = dir / shard.at("path").get<std::string>();
            auto loaded = endgame::read_corpus_shard(path.string(), {});
            if (!loaded.metadata.lucky_yams || loaded.metadata.game_variant != 1)
                throw std::runtime_error("wrong corpus metadata");
            metadata = loaded.metadata;
            total_read += loaded.records.size();
            for (const auto& record : loaded.records)
                if (record.horizon >= 1 && record.horizon <= 7 && record.target_kind == endgame::TargetKind::kExact)
                    candidates[record.horizon].push_back(record);
            inputs.push_back({{"path",path.string()},{"records",loaded.records.size()},
                              {"manifest_fnv1a64",shard.at("hash")}});
        }
    }
    if (total_read != 9655949 || candidates.size() != 7) throw std::runtime_error("pool counts differ from Sweep-v1");
    // Check the reconstruction against the original run's persisted exact
    // training labels, rather than assuming the shuffle implementation agrees.
    std::ifstream saved_labels("checkpoints/endgame_pilot/sweep_v1/labels.bin",std::ios::binary);
    uint64_t header[4]{};
    saved_labels.read(reinterpret_cast<char*>(header),sizeof(header));
    if (header[0] != 0x594d53574c424c31ULL || header[2] != 155 || header[3] != 5488266)
        throw std::runtime_error("unexpected original label-file header");
    std::map<int,uint64_t> saved_counts;
    for (uint64_t i=0;i<header[2];++i) {
        int32_t h; uint64_t count;
        saved_labels.read(reinterpret_cast<char*>(&h),sizeof(h));
        saved_labels.read(reinterpret_cast<char*>(&count),sizeof(count));
        saved_counts[h]=count;
    }
    size_t checked_training_labels=0;
    std::mt19937_64 rng(1701);
    std::vector<endgame::CorpusRecord> selected;
    nlohmann::json shells;
    for (auto& [h, list] : candidates) {
        std::shuffle(list.begin(), list.end(), rng);
        const size_t hold = std::min<size_t>(20000, static_cast<size_t>(.2 * list.size()));
        const size_t train_end = std::min(list.size(), hold + 150000);
        if (saved_counts[h] != train_end-hold) throw std::runtime_error("original training count differs");
        for (size_t i=hold;i<train_end;++i) {
            double original;
            saved_labels.read(reinterpret_cast<char*>(&original),sizeof(original));
            if (!saved_labels || original != list[i].target)
                throw std::runtime_error("reconstructed order differs from persisted exact training labels");
            ++checked_training_labels;
        }
        std::unordered_set<uint64_t> training_keys;
        for (size_t i = hold; i < train_end; ++i)
            training_keys.insert(endgame::canonical_afterstate_hash(list[i], metadata));
        size_t kept = 0, duplicate_train = 0;
        std::unordered_set<uint64_t> selected_keys;
        for (size_t i = 0; i < hold && kept < 2048; ++i) {
            auto key = endgame::canonical_afterstate_hash(list[i], metadata);
            if (training_keys.contains(key)) { ++duplicate_train; continue; }
            if (!selected_keys.insert(key).second) continue;
            selected.push_back(list[i]); ++kept;
        }
        shells[std::to_string(h)] = {{"candidates",list.size()},{"original_holdout",hold},
            {"original_training",train_end-hold},{"selected",kept},{"excluded_training_overlap",duplicate_train}};
        if (kept != 2048) throw std::runtime_error("insufficient holdout rows");
    }
    candidates.clear();
    auto tables = std::make_unique<PrecomputedTables>();
    set_game_rules({true}); init_precomputed_tables(*tables);
    std::ofstream states(output + ".f32",std::ios::binary);
    std::ofstream labels(output + ".labels.csv");
    labels.precision(17);
    labels << "index,horizon,target,origin_game_id,root_id,canonical_hash\n";
    size_t index = 0;
    for (const auto& record : selected) {
        GameContext ctx{}; rebuild_context_from_board<Yams1v1>(record.board,ctx);
        std::array<float,Yams1v1::kTensorSize> x{};
        generate_tensor<Yams1v1>(record.board,ctx,record.perspective_player,*tables,x.data());
        states.write(reinterpret_cast<const char*>(x.data()),sizeof(x));
        labels << index++ << ',' << record.horizon << ',' << record.target << ',' << record.origin_game_id
               << ',' << record.root_id << ',' << endgame::canonical_afterstate_hash(record,metadata) << '\n';
    }
    states.close(); labels.close();
    if (!states || !labels) throw std::runtime_error("output write failed");
    nlohmann::json result = {{"rows",selected.size()},{"input_width",Yams1v1::kTensorSize},
        {"sweep_seed",1701},{"pools",inputs},{"shells",shells},
        {"original_training_labels_matched",checked_training_labels},
        {"scope","Exact D1..D7 per-position holdouts reconstructed from Sweep-v1 pool order and shuffle seed. Excludes canonical matches to its selected training buffer at the same horizon. Related positions from the same game can occur in training; these are not game-disjoint holdouts. Diagnostic is not full-game strength."}};
    std::ofstream(output + ".json") << result.dump(2) << '\n';
    std::cout << result.dump(2) << '\n';
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
