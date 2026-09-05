#pragma once

#include <cassert>

// Convert a zero-sum win probability between seat perspectives. Teammates own
// the same event; opposing teams own complementary events. Keeping this as an
// explicit operation avoids relying on today's clockwise seating pattern when
// an afterstate value is backed up to its parent.
template <typename Traits>
double endgame_value_for_player(double value, int value_player,
                                int target_player) {
    assert(value_player >= 0 && value_player < Traits::kNumPlayers);
    assert(target_player >= 0 && target_player < Traits::kNumPlayers);
    return Traits::are_teammates(value_player, target_player)
               ? value
               : 1.0 - value;
}
