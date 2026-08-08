#pragma once

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "engine/board_state.h"
#include "engine/game_context.h"
#include "engine/game_traits.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

/// Thrown when an abort flag is raised mid-search. The partially explored root
/// is discarded; every root already finished is unaffected.
struct ExactSolveAborted : std::runtime_error {
    ExactSolveAborted() : std::runtime_error("exact solve aborted") {}
};

struct ExactSolveStats {
    uint64_t live_nodes = 0;
    uint64_t request_afterstates = 0;
    uint64_t terminal_nodes = 0;
    uint64_t decided_prunes = 0;
    double elapsed_seconds = 0.0;
};

// A canonical stored afterstate is the fully-mutated board after a request.
// Nonterminal boards identify the next player to move; perspective_player is
// always the player who made the placement and is explicit at terminality.
template <typename Traits>
struct ExactAfterstateT {
    BoardStateT<Traits> board;
    int8_t perspective_player;
};

template <typename Traits>
struct ExactRequestValueT {
    AfterstateRequest request;
    BoardStateT<Traits> board;
    int8_t perspective_player;
    double value;
};

template <typename Traits>
struct ExactLiveEvaluationT {
    double pre_roll_value = 0.0;  // current player's perspective
    std::vector<ExactRequestValueT<Traits>> immediate_requests;
};

// Apply a solver request with every engine side effect and construct the one
// canonical representation shared by exact search and future corpus writing.
// The context-taking overload clones the caller's complete live context. The
// board-only overload is for stored positions and rebuilds that context first.
template <typename Traits>
ExactAfterstateT<Traits> exact_make_canonical_afterstate(
    const BoardStateT<Traits>& live_board,
    const GameContextT<Traits>& live_ctx,
    const AfterstateRequest& request);

template <typename Traits>
ExactAfterstateT<Traits> exact_make_canonical_afterstate(
    const BoardStateT<Traits>& live_board,
    const AfterstateRequest& request);

template <typename Traits>
class ExactEndgameSolverT {
    static_assert(std::is_same_v<Traits, Yams1v1> || std::is_same_v<Traits, Yams2v2>,
                  "exact endgame supports Yams1v1 and Yams2v2");

public:
    explicit ExactEndgameSolverT(int max_live_depth);

    // Dependency-injection overload for callers that already own the shared
    // engine/solver tables (and for focused tests).
    ExactEndgameSolverT(int max_live_depth, const PrecomputedTables& tables);

    // Value from perspective_player's perspective.  A nonterminal board must
    // be a canonical afterstate whose current_player is the next player.
    double value_afterstate(const BoardStateT<Traits>& board,
                            int perspective_player);

    // Exact value before the initial roll plus only the top-level request
    // values. Recursive descendants are intentionally not emitted.
    ExactLiveEvaluationT<Traits> evaluate_live_pre_roll(
        const BoardStateT<Traits>& board);

    const ExactSolveStats& stats() const { return stats_; }
    int max_live_depth() const { return max_live_depth_; }

    /// Raise this from another thread to abandon the search in progress. A
    /// depth-8 root can run for hours when decidedness pruning finds nothing to
    /// cut, and without this the only way to stop one is to kill the process --
    /// which throws away every root already solved, since the pool is written
    /// at the end. Checked per node with a relaxed load, which on x86 is a
    /// plain move.
    void set_abort_flag(const std::atomic<bool>* flag) { abort_flag_ = flag; }

    // Skip the subtree below any afterstate whose winner is already forced.
    // Sound but conservative (see endgame/decided_bound.h); turning it off must
    // not change a single value, only the node counts and the wall time.
    void set_decidedness_pruning(bool enabled) { decidedness_pruning_ = enabled; }
    bool decidedness_pruning() const { return decidedness_pruning_; }

private:
    double value_afterstate_impl(const BoardStateT<Traits>& board,
                                 int perspective_player,
                                 int recursion_depth);
    double evaluate_live_pre_roll_impl(
        const BoardStateT<Traits>& board,
        const GameContextT<Traits>& ctx,
        int recursion_depth,
        std::vector<ExactRequestValueT<Traits>>* immediate_requests);
    double terminal_value(const BoardStateT<Traits>& board,
                          int perspective_player) const;
    void check_live_horizon(const BoardStateT<Traits>& board) const;
    void reset_stats();

    int max_live_depth_;
    const std::atomic<bool>* abort_flag_ = nullptr;
    bool decidedness_pruning_ = true;
    const PrecomputedTables* tables_;
    std::vector<SolverBuffers> buffers_by_depth_;
    ExactSolveStats stats_;
};

using ExactAfterstate = ExactAfterstateT<Yams1v1>;
using ExactRequestValue = ExactRequestValueT<Yams1v1>;
using ExactLiveEvaluation = ExactLiveEvaluationT<Yams1v1>;
using ExactEndgameSolver = ExactEndgameSolverT<Yams1v1>;
