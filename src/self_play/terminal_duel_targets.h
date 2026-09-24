#pragma once
#include <array>
#include <cmath>
#include <stdexcept>
#include "engine/duel.h"
#include "engine/scoring.h"

// Auxiliary supervision from the actual terminal game, not a DP estimate.
// Target scaling is fixed for the experiment. Targets never enter NN inputs.
namespace auxiliary_duel {
constexpr double kMarginScale = 15000.0;
template <typename Traits>
std::array<float, 6> targets(const BoardStateT<Traits>& board,
                             const GameContextT<Traits>& context, int actor) {
    if (!is_terminal<Traits>(board) || actor < 0 || actor >= Traits::kNumPlayers)
        throw std::invalid_argument("auxiliary targets require a terminal board and valid actor");
    const auto columns = compute_duel_columns<Traits>(board,context);
    const double sign = Traits::are_teammates(actor,0) ? 1 : -1;
    std::array<float,6> result{};
    for (int c = 0; c < 6; ++c)
        result[c] = std::tanh(sign*columns[c]/kMarginScale);
    return result;
}
} // namespace auxiliary_duel
