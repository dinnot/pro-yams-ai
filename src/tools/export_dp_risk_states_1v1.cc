// Augment a saved V1 tensor dataset using lossless board reconstruction.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include "engine/game_rules.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("usage: export_dp_risk_states_1v1 STATES_F32 OUTPUT_PREFIX");
    const std::string source = argv[1], output = argv[2];
    constexpr size_t width = Yams1v1::kTensorSizeV1;
    const size_t bytes = std::filesystem::file_size(source);
    if (!bytes || bytes % (width*sizeof(float))) throw std::runtime_error("invalid V1 state file size");
    if (std::filesystem::exists(output+".f32") || std::filesystem::exists(output+".json"))
        throw std::runtime_error("refusing to overwrite output");
    set_game_rules(GameRules{});
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    if (tables->dp_tables.dp_t5.empty() || tables->dp_tables.distilled)
        throw std::runtime_error("dense second moments required");
    std::ifstream input(source, std::ios::binary);
    std::ofstream risk(output+".f32", std::ios::binary);
    std::array<float, width> x;
    std::array<float, Yams1v1::kTensorSize> regenerated;
    const size_t rows = bytes/(width*sizeof(float));
    double max_error = 0;
    size_t verified = 0;
    for (size_t row = 0; row < rows; ++row) {
        input.read(reinterpret_cast<char*>(x.data()), sizeof(x));
        if (!input) throw std::runtime_error("state read failed");
        const auto values = dp_risk::from_v1(x.data(), tables->dp_tables);
        risk.write(reinterpret_cast<const char*>(values.data()), sizeof(values));
        // Broad, evenly spaced independent round trips, including both ends.
        if (row % std::max<size_t>(1, rows/1024) == 0 || row+1 == rows) {
            const auto board = dp_risk::board_from_v1(x.data());
            GameContextT<Yams1v1> ctx{};
            rebuild_context_from_board<Yams1v1>(board, ctx);
            generate_tensor<Yams1v1>(board, ctx, 0, *tables, regenerated.data());
            for (size_t i = 0; i < width; ++i)
                max_error = std::max(max_error, std::abs(static_cast<double>(x[i])-regenerated[i]));
            if (max_error > 1e-6) throw std::runtime_error("V1 round-trip tensor mismatch");
            ++verified;
        }
        if ((row+1) % 100000 == 0) std::cout << "exported " << row+1 << '/' << rows << std::endl;
    }
    risk.close();
    if (!risk) throw std::runtime_error("feature write failed");
    const nlohmann::json report{{"complete", true}, {"source", source}, {"rows", rows},
        {"width", dp_risk::kWidth}, {"source_width", width}, {"round_trip_rows", verified},
        {"max_round_trip_error", max_error}, {"dp_mode", "dense"}};
    std::ofstream metadata(output+".json"); metadata << report.dump(2) << '\n';
    if (!metadata) throw std::runtime_error("metadata write failed");
    std::cout << report.dump() << std::endl;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
