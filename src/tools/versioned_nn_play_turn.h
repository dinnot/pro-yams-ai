#pragma once

// versioned_nn_play_turn<Traits> -- like eval::nn_play_turn, but prefix-slices
// the generated tensor to the model's own input_size before the forward pass
// (mirroring ui/session_manager.h's make_nn_input). eval::nn_play_turn always
// feeds a Traits::kTensorSize-wide input, which assumes the checkpoint was
// trained on the current (latest) tensor layout; pro-yams's shipped
// best.model checkpoints predate the Group G widening (see
// engine/game_traits.h's tensor versioning policy), so tools driving those
// checkpoints need this instead.

#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "engine/game_context.h"
#include "engine/game_flow.h"
#include "engine/game_state.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/tensor.h"
#include "model/pro_yams_net.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

// ---------------------------------------------------------------------------
// A turn is exactly one NN forward: solver_get_requests enumerates every
// afterstate, the net values them all at once, and the reroll/stop DP that
// follows reuses those values without touching the net again. That structure
// lets the turn split cleanly in two, so callers driving many games at once can
// pool their afterstates into a single forward:
//
//   versioned_turn_prepare -> fills buffers.requests + writes tensor rows
//   (caller runs ONE forward over the pooled rows, scatters into buffers.evs)
//   versioned_turn_finish  -> resolves rerolls and places
//
// versioned_nn_play_turn keeps the original one-game-at-a-time behaviour by
// calling both around its own forward.
// ---------------------------------------------------------------------------

/// Enumerate this turn's afterstates and write their tensors to `out`.
/// Returns the number of rows written (0 => no forward needed for this game;
/// call versioned_turn_finish anyway, it takes the degenerate path).
template <typename Traits>
int versioned_turn_prepare(GameStateT<Traits>& state, GameContextT<Traits>& ctx,
                           const PrecomputedTables& tables,
                           SolverBuffers& buffers, float* out) {
    buffers.dp_computed = false;
    buffers.evs_blended = false;

    solver_get_requests<Traits>(state, ctx, tables, buffers);
    if (buffers.request_count == 0) return 0;

    generate_tensor_batch<Traits>(state.board, ctx,
                                   static_cast<int>(state.board.current_player),
                                   buffers.requests, buffers.request_count,
                                   tables, out);
    return buffers.request_count;
}

/// Resolve the turn from buffers.evs (already filled by the caller's forward)
/// and advance the game by exactly one placement.
template <typename Traits>
void versioned_turn_finish(GameStateT<Traits>& state, GameContextT<Traits>& ctx,
                           const PrecomputedTables& tables,
                           SolverBuffers& buffers,
                           const SolverConfig& config, RNG& rng) {
    if (buffers.request_count == 0) {
        while (can_reroll<Traits>(state, ctx)) {
            perform_reroll<Traits>(state, 0, rng);
        }
        auto& all = ctx.legal_all[state.board.current_player];
        if (all.count > 0) {
            perform_placement<Traits>(state, ctx,
                                      all.placements[0].column,
                                      all.placements[0].row, rng);
        }
        return;
    }

    while (true) {
        SolverResult result = solver_resolve<Traits>(state, ctx, tables, buffers,
                                                    config, rng);

        if (result.should_place) {
            perform_placement<Traits>(state, ctx,
                                      result.placement.column, result.placement.row, rng);
            return;
        } else {
            if (!can_reroll<Traits>(state, ctx)) {
                int current_id = get_dice_state_id(state.dice, tables);
                int16_t req_idx = buffers.stop_request_idx[current_id];
                if (req_idx < 0) req_idx = 0;
                perform_placement<Traits>(state, ctx,
                                          buffers.requests[req_idx].placement.column,
                                          buffers.requests[req_idx].placement.row, rng);
                return;
            }
            perform_reroll<Traits>(state, result.hold_mask, rng);
        }
    }
}

template <typename Traits>
void versioned_nn_play_turn(ProYamsNet& model, torch::Device device,
                             GameStateT<Traits>& state, GameContextT<Traits>& ctx,
                             const PrecomputedTables& tables,
                             SolverBuffers& buffers,
                             std::vector<float>& tensor_buffer,
                             const SolverConfig& config, RNG& rng) {
    const int rows = versioned_turn_prepare<Traits>(state, ctx, tables, buffers,
                                                    tensor_buffer.data());
    if (rows > 0) {
        torch::NoGradGuard no_grad;
        const int in = model.config().input_size;
        if (!is_compatible_input_width<Traits>(in)) {
            throw std::runtime_error(
                "versioned_nn_play_turn: model input_size (" + std::to_string(in) +
                ") is incompatible with this build's tensor layout (kTensorSize=" +
                std::to_string(Traits::kTensorSize) + ")");
        }
        auto input = torch::from_blob(
            tensor_buffer.data(), {rows, Traits::kTensorSize}, torch::kFloat32);
        if (in < Traits::kTensorSize)
            input = input.slice(/*dim=*/1, /*start=*/0, /*end=*/in).contiguous();
        input = input.to(device);
        auto output = model.forward(input).to(torch::kCPU).contiguous();
        const float* ptr = output.template data_ptr<float>();
        for (int i = 0; i < rows; ++i) {
            buffers.evs[i] = static_cast<double>(ptr[i]);
        }
    }
    versioned_turn_finish<Traits>(state, ctx, tables, buffers, config, rng);
}
