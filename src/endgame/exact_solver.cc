#include "endgame/exact_solver.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <stdexcept>

#include "endgame/decided_bound.h"
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/placement.h"
#include "engine/scoring.h"

namespace {

const PrecomputedTables& default_exact_tables() {
    // Function-local initialization is thread safe. Corpus workers can avoid
    // this singleton entirely by passing their existing read-only tables.
    static const PrecomputedTables tables = [] {
        PrecomputedTables result;
        init_precomputed_tables(result);
        return result;
    }();
    return tables;
}

using Clock = std::chrono::steady_clock;

}  // namespace

template <typename Traits>
ExactAfterstateT<Traits> exact_make_canonical_afterstate(
    const BoardStateT<Traits>& live_board,
    const GameContextT<Traits>& live_ctx,
    const AfterstateRequest& request) {
    static_assert(std::is_same_v<Traits, Yams1v1> || std::is_same_v<Traits, Yams2v2>,
                  "exact endgame supports Yams1v1 and Yams2v2");

    const int player = live_board.current_player;
    assert(player >= 0 && player < Traits::kNumPlayers);
    assert(!is_terminal<Traits>(live_board));

    BoardStateT<Traits> afterstate = live_board;
    GameContextT<Traits> afterstate_ctx = live_ctx;
    apply_placement<Traits>(player,
                            request.placement.column,
                            request.placement.row,
                            request.score,
                            afterstate,
                            afterstate_ctx,
                            /*update_legal_cache=*/true);
    if (!is_terminal<Traits>(afterstate)) {
        afterstate.current_player =
            static_cast<int8_t>((player + 1) % Traits::kNumPlayers);
    }

    return {afterstate, static_cast<int8_t>(player)};
}

template <typename Traits>
ExactAfterstateT<Traits> exact_make_canonical_afterstate(
    const BoardStateT<Traits>& live_board,
    const AfterstateRequest& request) {
    GameContextT<Traits> live_ctx;
    rebuild_context_from_board<Traits>(live_board, live_ctx);
    return exact_make_canonical_afterstate<Traits>(live_board, live_ctx, request);
}

template <typename Traits>
ExactEndgameSolverT<Traits>::ExactEndgameSolverT(int max_live_depth)
    : ExactEndgameSolverT(max_live_depth, default_exact_tables()) {}

template <typename Traits>
ExactEndgameSolverT<Traits>::ExactEndgameSolverT(
    int max_live_depth, const PrecomputedTables& tables)
    : max_live_depth_(max_live_depth), tables_(&tables) {
    if (max_live_depth < 0 || max_live_depth > Traits::kTotalCells) {
        throw std::invalid_argument("max_live_depth is outside the Yams1v1 board horizon");
    }
    // A live-depth-k solve has exactly k simultaneously active recursion
    // levels. Keep one independent scratch object at every level.
    buffers_by_depth_.resize(static_cast<size_t>(std::max(1, max_live_depth)));
}

template <typename Traits>
void ExactEndgameSolverT<Traits>::reset_stats() {
    stats_ = {};
}

template <typename Traits>
void ExactEndgameSolverT<Traits>::check_live_horizon(
    const BoardStateT<Traits>& board) const {
    const int live_depth =
        Traits::kTotalCells - static_cast<int>(board.cells_filled);
    assert(live_depth >= 0);
    assert(live_depth <= max_live_depth_);
    if (live_depth < 0 || live_depth > max_live_depth_) {
        throw std::out_of_range("board live depth exceeds configured exact horizon");
    }
}

template <typename Traits>
double ExactEndgameSolverT<Traits>::terminal_value(
    const BoardStateT<Traits>& board, int perspective_player) const {
    assert(is_terminal<Traits>(board));
    assert(perspective_player >= 0 && perspective_player < Traits::kNumPlayers);

    GameContextT<Traits> ctx;
    rebuild_context_from_board<Traits>(board, ctx);
    const int duel = compute_duel<Traits>(board, ctx);
    if (duel == 0) return 0.5;
    const bool team_zero_won = duel > 0;
    // compute_duel returns Team-0-perspective points, and Team 0 is whoever is
    // a teammate of seat 0 -- {P0} in 1v1, {P0,P2} in 2v2. Seat identity would
    // be wrong for 2v2; are_teammates(p, 0) reduces to (p == 0) for 1v1, so
    // this is behaviour-preserving there.
    const bool perspective_is_team_zero = Traits::are_teammates(perspective_player, 0);
    return team_zero_won == perspective_is_team_zero ? 1.0 : 0.0;
}

template <typename Traits>
double ExactEndgameSolverT<Traits>::value_afterstate_impl(
    const BoardStateT<Traits>& board,
    int perspective_player,
    int recursion_depth) {
    assert(perspective_player >= 0 && perspective_player < Traits::kNumPlayers);
    if (abort_flag_ != nullptr && abort_flag_->load(std::memory_order_relaxed)) {
        throw ExactSolveAborted();
    }
    if (is_terminal<Traits>(board)) {
        ++stats_.terminal_nodes;
        return terminal_value(board, perspective_player);
    }

    check_live_horizon(board);

    if constexpr (Traits::kNumPlayers == 2) {
    if (decidedness_pruning_) {
        const EndgameDecision decision = endgame_decided_bound<Traits>(board);
        if (decision != EndgameDecision::kUndecided) {
            ++stats_.decided_prunes;
            const bool perspective_wins =
                (decision == EndgameDecision::kPlayer0Wins) ==
                Traits::are_teammates(perspective_player, 0);
            return perspective_wins ? 1.0 : 0.0;
        }
    }
    }

    GameContextT<Traits> ctx;
    rebuild_context_from_board<Traits>(board, ctx);
    const double next_player_value =
        evaluate_live_pre_roll_impl(board, ctx, recursion_depth, nullptr);
    // Teammates share the value; only across teams does it complement. For 1v1
    // are_teammates(p, q) is (p == q), so this is the original expression.
    return Traits::are_teammates(perspective_player, board.current_player)
               ? next_player_value
               : 1.0 - next_player_value;
}

template <typename Traits>
double ExactEndgameSolverT<Traits>::evaluate_live_pre_roll_impl(
    const BoardStateT<Traits>& board,
    const GameContextT<Traits>& ctx,
    int recursion_depth,
    std::vector<ExactRequestValueT<Traits>>* immediate_requests) {
    assert(!is_terminal<Traits>(board));
    check_live_horizon(board);
    assert(recursion_depth >= 0);
    assert(recursion_depth < static_cast<int>(buffers_by_depth_.size()));

    ++stats_.live_nodes;
    SolverBuffers& buffers = buffers_by_depth_[static_cast<size_t>(recursion_depth)];
    buffers.dp_computed = false;
    buffers.evs_blended = false;

    // Request enumeration needs turn-level Turbo legality but no concrete dice.
    // rolls_left=2 identifies the start-of-turn legal set; dice are unused.
    GameStateT<Traits> live_state{};
    live_state.board = board;
    live_state.rolls_left = 2;
    solver_get_requests<Traits>(live_state, ctx, *tables_, buffers);
    assert(buffers.request_count > 0);

    if (immediate_requests != nullptr) {
        immediate_requests->clear();
        immediate_requests->reserve(static_cast<size_t>(buffers.request_count));
    }

    for (int i = 0; i < buffers.request_count; ++i) {
        const AfterstateRequest request = buffers.requests[i];
        const ExactAfterstateT<Traits> afterstate =
            exact_make_canonical_afterstate<Traits>(board, ctx, request);
        ++stats_.request_afterstates;
        const double value = value_afterstate_impl(
            afterstate.board, afterstate.perspective_player, recursion_depth + 1);
        buffers.evs[i] = value;

        if (immediate_requests != nullptr) {
            immediate_requests->push_back({request,
                                           afterstate.board,
                                           afterstate.perspective_player,
                                           value});
        }
    }

    return solver_compute_pre_roll_ev<Traits>(board, ctx, *tables_, buffers);
}

template <typename Traits>
double ExactEndgameSolverT<Traits>::value_afterstate(
    const BoardStateT<Traits>& board, int perspective_player) {
    if (perspective_player < 0 || perspective_player >= Traits::kNumPlayers) {
        throw std::invalid_argument("perspective_player is outside the Yams1v1 seat range");
    }
    reset_stats();
    const auto started = Clock::now();
    const double value = value_afterstate_impl(board, perspective_player, 0);
    stats_.elapsed_seconds =
        std::chrono::duration<double>(Clock::now() - started).count();
    return value;
}

template <typename Traits>
ExactLiveEvaluationT<Traits>
ExactEndgameSolverT<Traits>::evaluate_live_pre_roll(
    const BoardStateT<Traits>& board) {
    if (is_terminal<Traits>(board)) {
        throw std::invalid_argument("evaluate_live_pre_roll requires a nonterminal board");
    }
    check_live_horizon(board);
    reset_stats();
    const auto started = Clock::now();

    GameContextT<Traits> ctx;
    rebuild_context_from_board<Traits>(board, ctx);
    ExactLiveEvaluationT<Traits> result;
    result.pre_roll_value =
        evaluate_live_pre_roll_impl(board, ctx, 0, &result.immediate_requests);
    stats_.elapsed_seconds =
        std::chrono::duration<double>(Clock::now() - started).count();
    return result;
}

template ExactAfterstateT<Yams1v1> exact_make_canonical_afterstate<Yams1v1>(
    const BoardStateT<Yams1v1>&, const GameContextT<Yams1v1>&,
    const AfterstateRequest&);
template ExactAfterstateT<Yams1v1> exact_make_canonical_afterstate<Yams1v1>(
    const BoardStateT<Yams1v1>&, const AfterstateRequest&);
template class ExactEndgameSolverT<Yams1v1>;

template ExactAfterstateT<Yams2v2> exact_make_canonical_afterstate<Yams2v2>(
    const BoardStateT<Yams2v2>&, const GameContextT<Yams2v2>&,
    const AfterstateRequest&);
template ExactAfterstateT<Yams2v2> exact_make_canonical_afterstate<Yams2v2>(
    const BoardStateT<Yams2v2>&, const AfterstateRequest&);
template class ExactEndgameSolverT<Yams2v2>;
