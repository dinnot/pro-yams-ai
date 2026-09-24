// Export dense-DP risk features for already captured legal branch afterstates.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/placement.h"
#include "engine/scoring.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_features_1v1.h"

using G = Yams1v1;
using Json = nlohmann::json;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }

int main(int argc, char** argv) try {
    require(argc == 3, "usage: export_dp_risk_1v1 POSITIONS OUTPUT_PREFIX");
    const std::string output = argv[2];
    require(!std::filesystem::exists(output+".json") && !std::filesystem::exists(output+".f32"),
            "refusing to overwrite output");
    Json roots; std::ifstream input(argv[1]); input >> roots;
    require(roots.is_array() && !roots.empty(), "empty positions");
    set_game_rules(GameRules{});
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    require(!tables->dp_tables.dp_t5.empty() && !tables->dp_tables.distilled,
            "dense DP moments required");
    std::ofstream data(output+".f32", std::ios::binary);
    Json identities = Json::array();
    size_t rows = 0;
    double max_sigma = 0;
    for (size_t ri = 0; ri < roots.size(); ++ri) {
        const auto& root = roots[ri];
        BoardStateT<G> board{};
        int filled = 0;
        for (int p = 0; p < 2; ++p) for (int c = 0; c < 6; ++c) for (int r = 0; r < 13; ++r) {
            const int value = root.at("cells").at(p).at(c).at(r);
            require(value >= -1 && value <= 100, "invalid cell");
            board.cells[p][c][r] = value; filled += value != kCellEmpty;
        }
        board.cells_filled = filled;
        require(filled == root.at("cells_filled"), "filled count mismatch");
        const int actor = root.at("current_player");
        require(actor == 0 || actor == 1, "invalid actor");
        board.current_player = actor;
        int8_t dice[5];
        for (int d = 0; d < 5; ++d) dice[d] = root.at("dice").at(d);
        for (int c = 0; c < 6; ++c) board.coefficients[c] = root.at("coefficients").at(c);
        GameContextT<G> ctx{}; rebuild_context_from_board<G>(board, ctx);
        for (size_t ai = 0; ai < root.at("alternatives").size(); ++ai) {
            const auto& action = root.at("alternatives").at(ai);
            const int col = action.at("column"), row = action.at("row"), score = action.at("score");
            require(col >= 0 && col < 6 && row >= 0 && row < 13, "invalid action");
            require(ctx.legal_no_turbo[actor].is_legal[col][row], "illegal final-roll action");
            require(calculate_score<G>(row, dice, actor, col, board, ctx) == score, "score mismatch");
            auto after = board; auto after_ctx = ctx;
            apply_placement<G>(actor, col, row, score, after, after_ctx, false);
            const auto features = dp_risk::features(after, after_ctx, actor, tables->dp_tables);
            // Perspective reversal must swap sigmas and directional crush gaps.
            const auto opposite = dp_risk::features(after, after_ctx, 1-actor, tables->dp_tables);
            for (int offset = 0; offset < dp_risk::kWidth; offset += 11) {
                require(features[offset] == opposite[offset+1] && features[offset+1] == opposite[offset],
                        "sigma perspective mismatch");
                require(features[offset+2] == -opposite[offset+2], "gap perspective mismatch");
                for (int k = 0; k < 4; ++k)
                    require(features[offset+3+k] == opposite[offset+7+k] &&
                            features[offset+7+k] == opposite[offset+3+k], "crush perspective mismatch");
                max_sigma = std::max(max_sigma, 1000.0*std::max(features[offset], features[offset+1]));
            }
            data.write(reinterpret_cast<const char*>(features.data()), sizeof(features));
            identities.push_back({{"root", ri}, {"action", ai}, {"game_seed", root.at("game_seed")}});
            ++rows;
        }
    }
    data.close(); require(bool(data), "feature write failed");
    Json report{{"complete", true}, {"positions", argv[1]}, {"rows", rows}, {"width", dp_risk::kWidth},
                {"max_sigma", max_sigma}, {"dp_mode", "dense"}, {"perspective_checks", rows},
                {"layout", "column,horizon(min/mid/max): sigma_actor/1000,sigma_opponent/1000,clipped_z_win/8,clipped_z_actor_crush_2..5/8,clipped_z_opponent_crush_2..5/8"},
                {"identities", identities}};
    std::ofstream metadata(output+".json"); metadata << report.dump(2) << '\n';
    require(bool(metadata), "metadata write failed");
    std::cout << "Exported " << rows << " rows, max DP sigma " << max_sigma << '\n';
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
