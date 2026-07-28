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
#include "ai_server/heartbeat_sender.h"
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

    // T64 heartbeat (all optional -- omitting --backend-url disables the
    // heartbeat thread entirely, so existing deployments are unaffected).
    std::string backend_url;             // e.g. "http://127.0.0.1:3000"
    std::string instance_id;             // default: derived from advertise_addr below
    std::string advertise_addr;          // dialable host:port; default: "127.0.0.1:<port>"
    // The heartbeat is a registration lease, not a liveness probe -- the
    // backend detects dead instances on the gRPC path via its circuit breaker.
    // So this only has to renew before the backend's staleness window (default
    // 3x this) expires. See heartbeat_sender.h.
    int         heartbeat_interval_ms = 300000;  // 5 min
    int         heartbeat_retry_base_ms = 15000; // first retry after a failure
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
        else if (arg == "--backend-url")            args.backend_url = next();
        else if (arg == "--instance-id")            args.instance_id = next();
        else if (arg == "--advertise-addr")         args.advertise_addr = next();
        else if (arg == "--heartbeat-interval-ms")  args.heartbeat_interval_ms = std::stoi(next());
        else if (arg == "--heartbeat-retry-base-ms") args.heartbeat_retry_base_ms = std::stoi(next());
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

    // T64: optional heartbeat to the pro-yams backend's live-pool registry
    // (T63). Only starts a thread if --backend-url was given; started here
    // (after BuildAndStart succeeds) so we never advertise an instance that
    // isn't actually serving yet.
    HeartbeatConfig hb_config;
    hb_config.backend_url = args.backend_url;
    hb_config.variant = args.variant;
    hb_config.dp_mode = args.dp_mode;
    hb_config.device = device.is_cuda() ? "cuda" : "cpu";
    hb_config.interval_ms = args.heartbeat_interval_ms;
    hb_config.retry_base_ms = args.heartbeat_retry_base_ms;
    hb_config.advertise_addr =
        args.advertise_addr.empty() ? ("127.0.0.1:" + std::to_string(args.port)) : args.advertise_addr;
    hb_config.instance_id = args.instance_id.empty() ? hb_config.advertise_addr : args.instance_id;
    HeartbeatSender heartbeat(hb_config);
    heartbeat.start();
    if (!args.backend_url.empty()) {
        std::cout << "Heartbeat: registering with " << args.backend_url << "/v1/ai/heartbeat every "
                  << (args.heartbeat_interval_ms / 1000) << "s as instance \"" << hb_config.instance_id
                  << "\" (advertise " << hb_config.advertise_addr << ")\n";
    }

    std::cout << "YamsAI server (" << args.variant << ") listening on " << address
              << " (dp-mode=" << args.dp_mode << ")\n";
    std::cout << "Press Ctrl+C to stop.\n";
    server->Wait();
    g_shutdown.store(true, std::memory_order_relaxed);  // in case Wait() returned another way
    heartbeat.stop();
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
