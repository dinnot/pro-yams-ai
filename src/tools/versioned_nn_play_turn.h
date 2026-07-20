#pragma once

// versioned_nn_play_turn<Traits> -- like eval::nn_play_turn, but prefix-slices
// the generated tensor to the model's own input_size before the forward pass
// (mirroring ui/session_manager.h's make_nn_input). eval::nn_play_turn always
// feeds a Traits::kTensorSize-wide input, which assumes the checkpoint was
// trained on the current (latest) tensor layout; pro-yams's shipped
// best.model checkpoints predate the Group G widening (see
// engine/game_traits.h's tensor versioning policy), so tools driving those
// checkpoints need this instead.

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

template <typename Traits>
void versioned_nn_play_turn(ProYamsNet& model, torch::Device device,
                             GameStateT<Traits>& state, GameContextT<Traits>& ctx,
                             const PrecomputedTables& tables,
                             SolverBuffers& buffers,
                             std::vector<float>& tensor_buffer,
                             const SolverConfig& config, RNG& rng) {
    buffers.dp_computed = false;
    buffers.evs_blended = false;

    solver_get_requests<Traits>(state, ctx, tables, buffers);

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

    generate_tensor_batch<Traits>(state.board, ctx,
                                   static_cast<int>(state.board.current_player),
                                   buffers.requests, buffers.request_count,
                                   tables, tensor_buffer.data());

    {
        torch::NoGradGuard no_grad;
        const int in = model.config().input_size;
        auto input = torch::from_blob(
            tensor_buffer.data(),
            {buffers.request_count, Traits::kTensorSize},
            torch::kFloat32
        );
        if (in < Traits::kTensorSize)
            input = input.slice(/*dim=*/1, /*start=*/0, /*end=*/in).contiguous();
        input = input.to(device);
        auto output = model.forward(input).to(torch::kCPU).contiguous();
        const float* ptr = output.template data_ptr<float>();
        for (int i = 0; i < buffers.request_count; ++i) {
            buffers.evs[i] = static_cast<double>(ptr[i]);
        }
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
