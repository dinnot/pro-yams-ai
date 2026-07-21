#include "ai_server/request_builder.h"

#include <string>

#include "engine/constants.h"
#include "engine/context_rebuild.h"
#include "engine/game_traits.h"

namespace {

bool is_canonical_coefficient(int32_t v) {
    for (int8_t c : kCoefficients)
        if (v == c) return true;
    return false;
}

template <typename Traits>
bool validate(const proyams::ai::ActionRequest& req, std::string* error) {
    const int expected_cells = Traits::kNumPlayers * kNumColumns * kNumRows;
    if (req.cells_size() != expected_cells) {
        *error = "cells array length mismatch: expected " + std::to_string(expected_cells) +
                 ", got " + std::to_string(req.cells_size());
        return false;
    }
    for (int i = 0; i < req.cells_size(); ++i) {
        int32_t v = req.cells(i);
        if (v < kCellEmpty || v > 100) {
            *error = "cell value out of range [-1,100] at index " + std::to_string(i) +
                     ": " + std::to_string(v);
            return false;
        }
    }
    if (req.coefficients_size() != kNumColumns) {
        *error = "coefficients array length mismatch: expected " + std::to_string(kNumColumns) +
                 ", got " + std::to_string(req.coefficients_size());
        return false;
    }
    for (int c = 0; c < req.coefficients_size(); ++c) {
        if (!is_canonical_coefficient(req.coefficients(c))) {
            *error = "coefficient at index " + std::to_string(c) +
                     " is not one of {8,10,12,14,16,18}: " + std::to_string(req.coefficients(c));
            return false;
        }
    }
    if (req.dice_size() != kNumDice) {
        *error = "dice array length mismatch: expected " + std::to_string(kNumDice) +
                 ", got " + std::to_string(req.dice_size());
        return false;
    }
    for (int i = 0; i < req.dice_size(); ++i) {
        int32_t d = req.dice(i);
        if (d < 1 || d > kNumDieSides) {
            *error = "dice value out of range [1,6] at index " + std::to_string(i) +
                     ": " + std::to_string(d);
            return false;
        }
        if (i > 0 && req.dice(i) < req.dice(i - 1)) {
            *error = "dice array must be sorted ascending";
            return false;
        }
    }
    if (req.rolls_left() < 0 || req.rolls_left() > 2) {
        *error = "rolls_left out of range {0,1,2}: " + std::to_string(req.rolls_left());
        return false;
    }
    if (req.current_player() < 0 || req.current_player() >= Traits::kNumPlayers) {
        *error = "current_player out of range [0," + std::to_string(Traits::kNumPlayers) +
                 "): " + std::to_string(req.current_player());
        return false;
    }
    return true;
}

}  // namespace

template <typename Traits>
bool build_state_from_request(const proyams::ai::ActionRequest& req,
                              GameStateT<Traits>& state,
                              GameContextT<Traits>& ctx,
                              std::string* error) {
    if (!validate<Traits>(req, error)) return false;

    BoardStateT<Traits>& board = state.board;
    int idx = 0;
    for (int p = 0; p < Traits::kNumPlayers; ++p)
        for (int c = 0; c < kNumColumns; ++c)
            for (int r = 0; r < kNumRows; ++r)
                board.cells[p][c][r] = static_cast<int8_t>(req.cells(idx++));
    for (int c = 0; c < kNumColumns; ++c)
        board.coefficients[c] = static_cast<int8_t>(req.coefficients(c));
    board.current_player = static_cast<int8_t>(req.current_player());

    // Recompute authoritatively -- never trust a wire-supplied count (matches
    // ui/session_manager.h's create_session_from_board / evaluate_moves).
    uint16_t filled = 0;
    for (int p = 0; p < Traits::kNumPlayers; ++p)
        for (int c = 0; c < kNumColumns; ++c)
            for (int r = 0; r < kNumRows; ++r)
                if (board.cells[p][c][r] != kCellEmpty) ++filled;
    board.cells_filled = filled;

    rebuild_context_from_board<Traits>(board, ctx);

    for (int i = 0; i < kNumDice; ++i)
        state.dice[i] = static_cast<int8_t>(req.dice(i));
    state.rolls_left = static_cast<int8_t>(req.rolls_left());

    return true;
}

template bool build_state_from_request<Yams1v1>(const proyams::ai::ActionRequest&,
                                                 GameStateT<Yams1v1>&, GameContextT<Yams1v1>&,
                                                 std::string*);
template bool build_state_from_request<Yams2v2>(const proyams::ai::ActionRequest&,
                                                 GameStateT<Yams2v2>&, GameContextT<Yams2v2>&,
                                                 std::string*);
