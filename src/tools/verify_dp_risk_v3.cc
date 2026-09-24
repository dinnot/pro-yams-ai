// Compare optimized V3 generation against frozen V1 data and the independent
// DP-risk prototype; exercise batch updates that alter both players' columns.
#include <fstream>
#include <iostream>
#include <memory>
#include "engine/placement.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"

using G = Yams1v1;
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: verify_dp_risk_v3 V1_STATES_F32");
    static_assert(G::kTensorSize == 1208);
    static_assert(Yams2v2::kTensorSize == 2174);
    auto tables = std::make_unique<PrecomputedTables>(); init_precomputed_tables(*tables);
    std::ifstream input(argv[1], std::ios::binary);
    std::array<float, 986> old;
    std::array<float, G::kTensorSize> single, expected;
    std::vector<float> batch(5*G::kTensorSize);
    size_t states = 0, actions = 0;
    double prefix_error = 0, risk_error = 0, batch_error = 0;
    while (input.read(reinterpret_cast<char*>(old.data()), sizeof(old))) {
        const auto board = dp_risk::board_from_v1(old.data());
        GameContextT<G> ctx{}; rebuild_context_from_board<G>(board, ctx);
        generate_tensor<G>(board, ctx, 0, *tables, single.data());
        const auto risk = dp_risk::features(board, ctx, 0, tables->dp_tables);
        for (int i = 0; i < 986; ++i)
            prefix_error = std::max(prefix_error, std::abs(double(old[i])-single[i]));
        for (int i = 0; i < 198; ++i)
            risk_error = std::max(risk_error, std::abs(double(risk[i])-single[1010+i]));
        const int count = std::min<int>(5, ctx.legal_no_turbo[0].count);
        AfterstateRequest requests[5];
        const int8_t dice[5] = {1,2,3,4,5};
        for (int i = 0; i < count; ++i) {
            const auto p = ctx.legal_no_turbo[0].placements[i];
            requests[i] = {p, static_cast<int8_t>(calculate_score<G>(p.row, dice, 0, p.column, board, ctx))};
        }
        generate_tensor_batch<G>(board, ctx, 0, requests, count, *tables, batch.data());
        for (int i = 0; i < count; ++i) {
            auto after = board; auto after_ctx = ctx;
            const auto request = requests[i];
            apply_placement<G>(0, request.placement.column, request.placement.row, request.score, after, after_ctx, false);
            generate_tensor<G>(after, after_ctx, 0, *tables, expected.data());
            for (int j = 0; j < G::kTensorSize; ++j)
                batch_error = std::max(batch_error, std::abs(double(expected[j])-batch[i*G::kTensorSize+j]));
            ++actions;
        }
        ++states;
    }
    if (!input.eof() || input.gcount() || !states) throw std::runtime_error("invalid input file");
    if (prefix_error > 1e-6 || risk_error > 1e-6 || batch_error > 1e-6)
        throw std::runtime_error("feature equivalence failed");
    std::cout << "states=" << states << " candidate_actions=" << actions << " prefix_error=" << prefix_error
              << " risk_error=" << risk_error << " batch_error=" << batch_error << '\n';
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
