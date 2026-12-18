#include "ai_server/decision_adapter.h"

#include <torch/torch.h>

#include "engine/game_flow.h"
#include "engine/scoring.h"
#include "engine/tensor.h"

template <typename Traits>
bool decide_action(const GameStateT<Traits>& state,
                   const GameContextT<Traits>& ctx,
                   const PrecomputedTables& tables,
                   InferenceEngine& engine,
                   SolverBuffers& buffers,
                   std::vector<float>& tensor_buffer,
                   SolverResult& out_result,
                   std::string* error) {
    buffers.dp_computed = false;
    buffers.evs_blended = false;

    solver_get_requests<Traits>(state, ctx, tables, buffers);

    if (buffers.request_count == 0) {
        if (error) {
            *error = "no legal placements for current_player -- board already "
                     "full (terminal state); GetAction should not be called here";
        }
        return false;
    }

    const int model_input_size = engine.input_size();
    if (model_input_size > Traits::kTensorSize ||
        !is_compatible_input_width<Traits>(model_input_size)) {
        if (error) {
            *error = "incompatible model input_size (" +
                     std::to_string(model_input_size) +
                     ") for this build's tensor layout (kTensorSize=" +
                     std::to_string(Traits::kTensorSize) + ")";
        }
        return false;
    }

    generate_tensor_batch<Traits>(state.board, ctx,
                                 static_cast<int>(state.board.current_player),
                                 buffers.requests, buffers.request_count,
                                 tables, tensor_buffer.data());

    {
        torch::NoGradGuard no_grad;
        if (model_input_size < Traits::kTensorSize) {
            // Older checkpoint predating a tensor-layout widening. The wider
            // layout is an append-only, byte-exact prefix of the narrower one
            // (engine/game_traits.h's versioning policy), so slicing is safe
            // and lossless for what the older model actually consumes.
            torch::Tensor input = torch::from_blob(
                tensor_buffer.data(),
                {buffers.request_count, Traits::kTensorSize},
                torch::kFloat32
            ).slice(/*dim=*/1, /*start=*/0, /*end=*/model_input_size).contiguous();
            engine.batch_inference(input, buffers.request_count, buffers.evs);
        } else {
            engine.batch_inference(tensor_buffer.data(), buffers.request_count, buffers.evs);
        }
    }

    out_result = solver_resolve_greedy<Traits>(state, ctx, tables, buffers);
    return true;
}

void encode_action_response(const SolverResult& result,
                            proyams::ai::ActionResponse* response) {
    if (result.should_place) {
        auto* place = response->mutable_place();
        place->set_column(result.placement.column);
        place->set_row(result.placement.row);
    } else {
        auto* reroll = response->mutable_reroll();
        reroll->set_hold_mask(result.hold_mask);
    }
}

template <typename Traits>
void encode_placement_values(const GameStateT<Traits>& state,
                             const GameContextT<Traits>& ctx,
                             const PrecomputedTables& tables,
                             const SolverBuffers& buffers,
                             proyams::ai::ActionResponse* response) {
    const int p = static_cast<int>(state.board.current_player);
    const bool lucky_yams = yams_bonus_active<Traits>(state);
    const int dice_id = get_dice_state_id(state.dice, tables);

    for (int c = 0; c < buffers.num_legal_cells; ++c) {
        const int col = buffers.cell_cols[c];
        const int row = buffers.cell_rows[c];
        const int score = lucky_yams
            ? calculate_yams_bonus_score<Traits>(row, p, col, state.board, ctx)
            : tables.score_tables.dice_score[dice_id][row];
        const int req_idx = (score > 0 && buffers.req_map[c][score] != -1)
                                ? buffers.req_map[c][score]
                                : buffers.scratch_map[c];
        if (req_idx < 0) continue;

        auto* value = response->add_placement_values();
        value->set_column(col);
        value->set_row(row);
        value->set_win_prob(buffers.evs[req_idx]);
    }
}

template bool decide_action<Yams1v1>(const GameStateT<Yams1v1>&, const GameContextT<Yams1v1>&,
                                     const PrecomputedTables&, InferenceEngine&, SolverBuffers&,
                                     std::vector<float>&, SolverResult&, std::string*);
template bool decide_action<Yams2v2>(const GameStateT<Yams2v2>&, const GameContextT<Yams2v2>&,
                                     const PrecomputedTables&, InferenceEngine&, SolverBuffers&,
                                     std::vector<float>&, SolverResult&, std::string*);

template void encode_placement_values<Yams1v1>(const GameStateT<Yams1v1>&,
                                               const GameContextT<Yams1v1>&,
                                               const PrecomputedTables&, const SolverBuffers&,
                                               proyams::ai::ActionResponse*);
template void encode_placement_values<Yams2v2>(const GameStateT<Yams2v2>&,
                                               const GameContextT<Yams2v2>&,
                                               const PrecomputedTables&, const SolverBuffers&,
                                               proyams::ai::ActionResponse*);
