#pragma once

#include <string>

#include "ai.pb.h"
#include "engine/game_context.h"
#include "engine/game_state.h"

// ---------------------------------------------------------------------------
// build_state_from_request<Traits> — decode a wire ActionRequest into this
// engine's own GameStateT<Traits>/GameContextT<Traits>.
//
// Validates the request against Traits (cells/coefficients/dice sizes, cell
// and coefficient value ranges, dice sorted+in-range, rolls_left/
// current_player ranges) and returns false with *error set on any
// violation; the caller (the gRPC service) maps that to
// grpc::Status(INVALID_ARGUMENT, *error).
//
// Does NOT check req.variant() against Traits -- the service layer does
// that once, since a single server process serves exactly one variant (see
// 16_ai_inference_server.md, "two independent pools" is a deployment
// decision, not a per-request branch).
//
// State reconstruction itself reuses rebuild_context_from_board<Traits>
// (src/engine/context_rebuild.h), which is already proven byte-for-byte
// correct against incremental play (tests/engine/context_rebuild_test.cc) --
// this function's own job is just the wire-format mapping + validation.
// ---------------------------------------------------------------------------
template <typename Traits>
bool build_state_from_request(const proyams::ai::ActionRequest& req,
                              GameStateT<Traits>& state,
                              GameContextT<Traits>& ctx,
                              std::string* error);
