#pragma once
#include "engine/context_rebuild.h"
#include "engine/scoring.h"
#include "tools/dp_risk_features_1v1.h"

namespace dp_risk {
// V1 stores every cell without clipping and all six coefficients. Recover
// the actor-canonical board exactly; none of the derived features are inverted.
inline BoardStateT<Yams1v1> board_from_v1(const float* x) {
    BoardStateT<Yams1v1> board{};
    int index = 0;
    for (int p = 0; p < 2; ++p) for (int c = 0; c < 6; ++c) for (int r = 0; r < 13; ++r) {
        const float filled = x[index++], value = x[index++];
        if ((filled != 0 && filled != 1) || !std::isfinite(value))
            throw std::runtime_error("invalid V1 cell encoding");
        const int score = std::lround(value*kMaxScorePerRow[r]);
        if ((filled == 0 && value != 0) || score < 0 || score > 100 ||
            std::abs(value-static_cast<float>(score)/kMaxScorePerRow[r]) > 1e-6)
            throw std::runtime_error("V1 cell is not losslessly reconstructible");
        board.cells[p][c][r] = filled ? score : kCellEmpty;
        board.cells_filled += filled == 1;
    }
    std::array<int, 6> coefficients;
    for (int c = 0; c < 6; ++c) {
        const float value = x[576+c];
        if (!std::isfinite(value)) throw std::runtime_error("invalid V1 coefficient");
        const int coefficient = std::lround(18*value);
        if (std::abs(value-static_cast<float>(coefficient)/18) > 1e-6)
            throw std::runtime_error("invalid V1 coefficient encoding");
        board.coefficients[c] = coefficients[c] = coefficient;
    }
    std::sort(coefficients.begin(), coefficients.end());
    if (coefficients != std::array<int, 6>{8,10,12,14,16,18} ||
        std::abs(x[582]-static_cast<float>(board.cells_filled)/156) > 1e-6)
        throw std::runtime_error("invalid V1 coefficients or progress");
    board.current_player = 0;
    return board;
}

inline std::array<float, kWidth> from_v1(const float* x, const DPTables& dp) {
    const auto board = board_from_v1(x);
    GameContextT<Yams1v1> ctx{};
    rebuild_context_from_board<Yams1v1>(board, ctx);
    return features(board, ctx, 0, dp);
}
} // namespace dp_risk
