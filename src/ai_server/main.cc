// ===========================================================================
// ai_server -- the YamsAI gRPC inference server (16_ai_inference_server.md).
//
// One process instance serves exactly one game variant (--variant), matching
// "two independent pools, one per variant" being a deployment/config
// decision, not a code branch (§4.4) -- run two separate processes to serve
// both 1v1 and 2v2.
//
// Supports two DP-table backends, selected at startup (--dp-mode, decided
// 2026-07-20, §4.4): `real` loads the dense dp_v1.bin cache (fast, ~3.4 GB
// resident); `distilled` evaluates pro-yams's on-device MLP/quantized
// artifacts live (~39 MB resident, ~430-1500x slower per decision --
// measured in 16_ai_inference_server.md §2.2). Mirrors the construction
// sequence in src/tools/dp_latency_bench.cc's run_variant().
// ===========================================================================

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#include <grpcpp/grpcpp.h>
#include <torch/torch.h>

#include "ai_server/ai_service.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "solver/dp_tables_distilled.h"
#include "solver/precomputed_tables.h"

namespace {

std::atomic<bool> g_shutdown{false};

// Async-signal-safe: only touches an atomic flag. Calling grpc::Server::Shutdown()
// directly from here would race the main thread blocked inside Server::Wait()
// on the same internal mutex -- reproduced once during manual testing, aborted
// with absl's "potential Mutex deadlock" detector. The actual Shutdown() call
// happens on a normal watcher thread instead (see run_variant below).
extern "C" void signal_handler(int /*signal*/) {
    g_shutdown.store(true, std::memory_order_relaxed);
}

struct ServerArgs {
    std::string variant = "1v1";
    std::string checkpoint;
    int         port = 50051;
    std::string device = "auto";
    std::string dp_mode = "real";
    std::string dp_real_cache = "cache/dp_tables/dp_v1.bin";
    std::string dp_distilled_artifacts = "/home/sorin/pro-yams/models/dp-features";
};

ServerArgs parse_args(int argc, char** argv) {
    ServerArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if      (arg == "--variant")              args.variant = next();
        else if (arg == "--checkpoint")            args.checkpoint = next();
        else if (arg == "--port")                  args.port = std::stoi(next());
        else if (arg == "--device")                 args.device = next();
        else if (arg == "--dp-mode")                args.dp_mode = next();
        else if (arg == "--dp-real-cache")          args.dp_real_cache = next();
        else if (arg == "--dp-distilled-artifacts") args.dp_distilled_artifacts = next();
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            std::exit(1);
        }
    }
    return args;
}

torch::Device select_device(const std::string& requested) {
    if (requested == "cpu") return torch::Device(torch::kCPU);
    if (requested == "cuda") return torch::Device(torch::kCUDA);
    return torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
}

// Builds PrecomputedTables per --dp-mode. See src/tools/dp_latency_bench.cc's
// run_variant() for the same sequencing this mirrors: real mode loads the
// dense dp_v1.bin cache via DP_TABLES_CACHE; distilled mode sets
// PRO_YAMS_NO_DP=1 (skips the dense load entirely -- the real 3.4 GB table
// is never touched) then manually attaches a live DistilledDpBackend.
PrecomputedTables build_tables(const ServerArgs& args, torch::Device device) {
    PrecomputedTables tables;
    if (args.dp_mode == "distilled") {
        ::setenv("PRO_YAMS_NO_DP", "1", 1);
        init_precomputed_tables(tables);
        ::unsetenv("PRO_YAMS_NO_DP");
        tables.dp_tables.distilled =
            std::make_unique<DistilledDpBackend>(args.dp_distilled_artifacts, device);
        std::cout << "DP mode: distilled (" << args.dp_distilled_artifacts
                  << ", device=" << (device.is_cuda() ? "cuda" : "cpu") << ")\n";
    } else if (args.dp_mode == "real") {
        ::unsetenv("PRO_YAMS_NO_DP");
        ::setenv("DP_TABLES_CACHE", args.dp_real_cache.c_str(), 1);
        init_precomputed_tables(tables);
        ::unsetenv("DP_TABLES_CACHE");
        std::cout << "DP mode: real (" << args.dp_real_cache << ")\n";
    } else {
        std::cerr << "Unknown --dp-mode: " << args.dp_mode << " (expected real|distilled)\n";
        std::exit(1);
    }
    return tables;
}

template <typename Traits>
int run_variant(const ServerArgs& args) {
    torch::Device device = select_device(args.device);
    std::cout << "Device: " << (device.is_cuda() ? "cuda" : "cpu") << "\n";

    set_game_rules({/*yams_first_roll_bonus=*/true});

    std::cout << "Building solver tables...\n";
    PrecomputedTables tables = build_tables(args, device);

    if (args.checkpoint.empty()) {
        std::cerr << "Error: --checkpoint is required\n";
        return 1;
    }

    std::shared_ptr<ProYamsNet> model;
    try {
        ModelConfig model_cfg = ModelTrainer::config_from_checkpoint(args.checkpoint);
        // Fail loudly on a variant mismatch rather than trust the filename
        // (16_ai_inference_server.md §4.3).
        const int expected_game_variant =
            (Traits::kNumPlayers == 4) ? kGameVariant2v2 : kGameVariant1v1;
        if (model_cfg.game_variant != expected_game_variant) {
            std::cerr << "Error: checkpoint game_variant (" << model_cfg.game_variant
                      << ") does not match --variant " << args.variant << "\n";
            return 1;
        }
        ModelTrainer trainer(model_cfg, device);
        trainer.load_weights(args.checkpoint);
        model = trainer.clone_for_inference(device);
        model->to(device);
        model->eval();
        std::cout << "Loaded model from: " << args.checkpoint
                  << " (input_size=" << model_cfg.input_size << ")\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: failed to load checkpoint: " << e.what() << "\n";
        return 1;
    }

    InferenceEngine engine(model, device);
    YamsAIServiceImpl<Traits> service(tables, engine);

    grpc::ServerBuilder builder;
    std::string address = "0.0.0.0:" + std::to_string(args.port);
    builder.AddListeningPort(address, grpc::InsecureServerCredentials());
    builder.RegisterService(&service);
    std::unique_ptr<grpc::Server> server(builder.BuildAndStart());
    if (!server) {
        std::cerr << "Error: failed to start gRPC server on " << address << "\n";
        return 1;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    // Polls the flag from a normal thread and calls Shutdown() there --
    // never from the signal handler itself (see signal_handler's comment).
    std::thread shutdown_watcher([&server]() {
        while (!g_shutdown.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        server->Shutdown();
    });

    std::cout << "YamsAI server (" << args.variant << ") listening on " << address
              << " (dp-mode=" << args.dp_mode << ")\n";
    std::cout << "Press Ctrl+C to stop.\n";
    server->Wait();
    g_shutdown.store(true, std::memory_order_relaxed);  // in case Wait() returned another way
    shutdown_watcher.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    at::set_num_interop_threads(1);

    ServerArgs args = parse_args(argc, argv);
    if (args.checkpoint.empty()) {
        args.checkpoint = "/home/sorin/pro-yams/models/weights/" + args.variant + "/best";
    }

    if (args.variant == "2v2") return run_variant<Yams2v2>(args);
    if (args.variant == "1v1") return run_variant<Yams1v1>(args);

    std::cerr << "Unknown --variant: " << args.variant << " (expected 1v1|2v2)\n";
    return 1;
}
