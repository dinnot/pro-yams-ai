#include "ai_server/ai_service.h"

#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "ai_server/decision_adapter.h"
#include "ai_server/request_builder.h"

namespace {

template <typename Traits>
constexpr proyams::ai::Variant expected_variant() {
    return Traits::kNumPlayers == 4 ? proyams::ai::TWO_V_TWO : proyams::ai::ONE_V_ONE;
}

}  // namespace

template <typename Traits>
YamsAIServiceImpl<Traits>::YamsAIServiceImpl(const PrecomputedTables& tables,
                                             InferenceEngine& engine)
    : tables_(tables), engine_(engine) {}

template <typename Traits>
grpc::Status YamsAIServiceImpl<Traits>::GetAction(grpc::ServerContext* /*context*/,
                                                  const proyams::ai::ActionRequest* request,
                                                  proyams::ai::ActionResponse* response) {
    if (request->variant() != expected_variant<Traits>()) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "variant mismatch: this server instance serves a fixed variant");
    }

    GameStateT<Traits> state;
    GameContextT<Traits> ctx;
    std::string error;
    if (!build_state_from_request<Traits>(*request, state, ctx, &error)) {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, error);
    }

    // Allocated per-call (not shared members) -- gRPC's default sync server
    // dispatches concurrent calls across a thread pool, and this avoids any
    // need for locking beyond InferenceEngine's own internal mutex.
    try {
        SolverBuffers buffers{};
        std::vector<float> tensor_buffer(
            static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
        SolverResult result{};
        if (!decide_action<Traits>(state, ctx, tables_, engine_, buffers, tensor_buffer,
                                  result, &error)) {
            return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, error);
        }

        encode_action_response(result, response);
        if (request->include_placement_values()) {
            encode_placement_values<Traits>(state, ctx, tables_, buffers, response);
            response->set_action_win_prob(result.expected_value);
        }
        return grpc::Status::OK;
    } catch (const std::exception& e) {
        std::cerr << "[ai_service] GetAction exception: " << e.what() << "\n";
        return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    } catch (...) {
        std::cerr << "[ai_service] GetAction unknown exception\n";
        return grpc::Status(grpc::StatusCode::INTERNAL, "unknown internal error");
    }
}

template class YamsAIServiceImpl<Yams1v1>;
template class YamsAIServiceImpl<Yams2v2>;
