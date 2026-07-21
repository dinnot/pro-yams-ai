#pragma once

#include "ai.grpc.pb.h"
#include "engine/game_traits.h"
#include "model/inference.h"
#include "solver/precomputed_tables.h"

// ---------------------------------------------------------------------------
// YamsAIServiceImpl<Traits> -- the YamsAI::GetAction gRPC service
// (16_ai_inference_server.md §3-4). One process instance serves exactly one
// variant (Traits is fixed at construction, matching "two independent
// pools, one per variant" being a deployment decision, not a per-request
// branch, §4.4) -- requests carrying the other variant are rejected.
//
// Stateless across calls (§4.4): no session/game state is cached here keyed
// by any request field -- every GetAction call is a fresh decision from the
// request's full board snapshot, matching the design's server-authoritative
// requirement.
// ---------------------------------------------------------------------------
template <typename Traits>
class YamsAIServiceImpl final : public proyams::ai::YamsAI::Service {
public:
    YamsAIServiceImpl(const PrecomputedTables& tables, InferenceEngine& engine);

    grpc::Status GetAction(grpc::ServerContext* context,
                          const proyams::ai::ActionRequest* request,
                          proyams::ai::ActionResponse* response) override;

private:
    const PrecomputedTables& tables_;
    InferenceEngine& engine_;
};

using YamsAIServiceImpl1v1 = YamsAIServiceImpl<Yams1v1>;
using YamsAIServiceImpl2v2 = YamsAIServiceImpl<Yams2v2>;
