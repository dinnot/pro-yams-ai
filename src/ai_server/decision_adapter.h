#pragma once

#include <string>
#include <vector>

#include "ai.pb.h"
#include "engine/game_context.h"
#include "engine/game_state.h"
#include "model/inference.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

// ---------------------------------------------------------------------------
// decide_action<Traits> -- the four-step decision pipeline
// (16_ai_inference_server.md §4.1: solver_get_requests -> generate_tensor_batch
// -> NN forward -> solver_resolve_greedy), run EXACTLY ONCE per call -- no
// reroll loop. GetAction is one decision per call (doc §4.2); this is
// deliberately NOT eval::nn_play_turn / this repo's versioned_nn_play_turn.h,
// both of which loop internally until a placement.
//
// tensor_buffer must be sized >= kMaxAfterstateRequests * Traits::kTensorSize.
// Handles the multi-version-model case (a checkpoint trained before a tensor
// widening) by slicing to engine.input_size() before the forward pass --
// skipping this crashes with a shape mismatch, since the tensor is always
// generated at the CURRENT (possibly wider) Traits::kTensorSize.
//
// Returns false + *error set only when solver_get_requests finds no legal
// placements at all for the current player (buffers.request_count == 0) --
// this means the board is already full for this player, a terminal state
// the caller shouldn't have called GetAction for. No action is fabricated;
// the caller (the gRPC service) maps this to an error status.
// ---------------------------------------------------------------------------
template <typename Traits>
bool decide_action(const GameStateT<Traits>& state,
                   const GameContextT<Traits>& ctx,
                   const PrecomputedTables& tables,
                   InferenceEngine& engine,
                   SolverBuffers& buffers,
                   std::vector<float>& tensor_buffer,
                   SolverResult& out_result,
                   std::string* error);

// encode_action_response -- SolverResult -> ActionResponse. should_place
// picks the oneof; no score field is sent (the proto has none -- pro-yams
// recomputes/validates the score server-side per its server-authoritative
// design, see 16_ai_inference_server.md §4.1).
void encode_action_response(const SolverResult& result,
                            proyams::ai::ActionResponse* response);

// encode_placement_values<Traits> -- appends ActionResponse.placement_values:
// the "place now" win probability of every cell the solver enumerated, read
// straight from the afterstate EVs decide_action already evaluated (no extra
// inference). Scores follow solver_resolve exactly: the current dice's raw
// score, or the scratch afterstate when that score isn't placeable there, and
// the wildcard score while Lucky Yams is active. Must be called with the
// buffers of a successful decide_action on the same state/ctx. Cell legality
// for the roll (e.g. Turbo once no reroll remains) is left to the caller.
template <typename Traits>
void encode_placement_values(const GameStateT<Traits>& state,
                             const GameContextT<Traits>& ctx,
                             const PrecomputedTables& tables,
                             const SolverBuffers& buffers,
                             proyams::ai::ActionResponse* response);
