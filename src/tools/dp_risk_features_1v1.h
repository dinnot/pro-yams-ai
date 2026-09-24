#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include "engine/game_traits.h"
#include "solver/dp_eval.h"

// Experimental dense-DP descriptors, independent of the production tensor.
// Section variances follow the DP's policy and proportional turn allocation.
// Cross-player covariance is unknown: standardized gaps are NOT probabilities.
namespace dp_risk {
constexpr int kWidth = 198; // 6 columns * 3 horizons * (2 sigmas + 9 gaps)

inline std::array<float, kWidth> features(
    const BoardStateT<Yams1v1>& board, const GameContextT<Yams1v1>& ctx,
    int actor, const DPTables& dp) {
    if (dp.distilled || dp.dp_t5.empty())
        throw std::runtime_error("risk features require dense second-moment tables");
    int remaining[2]{};
    for (int p = 0; p < 2; ++p)
        for (int c = 0; c < 6; ++c)
            for (int r = 0; r < 13; ++r) remaining[p] += board.cells[p][c][r] == kCellEmpty;
    std::array<float, kWidth> out{};
    int index = 0;
    for (int c = 0; c < 6; ++c) {
        double mu[2][3], var[2][3];
        for (int side = 0; side < 2; ++side) {
            const int p = side == 0 ? actor : 1-actor;
            int empty = 0;
            for (int r = 0; r < 13; ++r) empty += board.cells[p][c][r] == kCellEmpty;
            const int maximum = std::max(empty, remaining[p]);
            const int turns[3] = {empty, (empty+maximum)/2, maximum};
            for (int t = 0; t < 3; ++t) {
                mu[side][t] = get_E_raw<Yams1v1>(p, c, turns[t], board, ctx, dp);
                var[side][t] = get_E_raw_var<Yams1v1>(p, c, turns[t], board, ctx, dp);
                if (!std::isfinite(mu[side][t]) || !std::isfinite(var[side][t]) ||
                    mu[side][t] < 0 || var[side][t] < 0)
                    throw std::runtime_error("invalid DP moment");
            }
        }
        for (int t = 0; t < 3; ++t) {
            for (int side = 0; side < 2; ++side)
                out[index++] = std::sqrt(var[side][t]) / 1000.0;
            auto gap = [&](int side, int multiplier) {
                const double scale = std::sqrt(std::max(1.0,
                    var[side][t] + multiplier*multiplier*var[1-side][t]));
                const double z = (mu[side][t]-multiplier*mu[1-side][t])/scale;
                return static_cast<float>(std::clamp(z, -8.0, 8.0)/8.0);
            };
            out[index++] = gap(0, 1);
            for (int side = 0; side < 2; ++side)
                for (int k = 2; k <= 5; ++k) out[index++] = gap(side, k);
        }
    }
    return out;
}
} // namespace dp_risk
