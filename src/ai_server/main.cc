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
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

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
    // Distilled mode: exact memoisation of the upper-section MLP curves
    // (bit-identical decisions; ~84x faster per decision in 1v1). Curves per
    // table, ~1.25 KB per cached t1+t4 pair; 0 disables.
    size_t      dp_curve_cache = 4096;

    // --variant both: serve 1v1 and 2v2 from ONE process (shared libtorch
    // runtime, solver tables and DP backend), each on its own port with its
    // own checkpoint, advertise address, instance id and heartbeat -- the
    // same external contract as two single-variant processes.
    struct PerVariant { std::string checkpoint, advertise_addr, instance_id; int port = 0; };
    PerVariant v1v1, v2v2;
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
        else if (arg == "--dp-curve-cache")         args.dp_curve_cache = std::stoull(next());
        else if (arg == "--backend-url")            args.backend_url = next();
        else if (arg == "--instance-id")            args.instance_id = next();
        else if (arg == "--advertise-addr")         args.advertise_addr = next();
        else if (arg == "--heartbeat-interval-ms")  args.heartbeat_interval_ms = std::stoi(next());
        else if (arg == "--heartbeat-retry-base-ms") args.heartbeat_retry_base_ms = std::stoi(next());
        else if (arg == "--port-1v1")               args.v1v1.port = std::stoi(next());
        else if (arg == "--port-2v2")               args.v2v2.port = std::stoi(next());
        else if (arg == "--checkpoint-1v1")         args.v1v1.checkpoint = next();
        else if (arg == "--checkpoint-2v2")         args.v2v2.checkpoint = next();
        else if (arg == "--advertise-addr-1v1")     args.v1v1.advertise_addr = next();
        else if (arg == "--advertise-addr-2v2")     args.v2v2.advertise_addr = next();
        else if (arg == "--instance-id-1v1")        args.v1v1.instance_id = next();
        else if (arg == "--instance-id-2v2")        args.v2v2.instance_id = next();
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
        auto backend = std::make_unique<DistilledDpBackend>(args.dp_distilled_artifacts, device);
        backend->set_curve_cache_capacity(args.dp_curve_cache);
        tables.dp_tables.distilled = std::move(backend);
        std::cout << "DP mode: distilled (" << args.dp_distilled_artifacts
                  << ", device=" << (device.is_cuda() ? "cuda" : "cpu")
                  << ", curve cache " << args.dp_curve_cache << ")\n";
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

// One variant's live service: model, engine, gRPC server and heartbeat.
struct VariantService {
    std::string variant, address;
    std::shared_ptr<ProYamsNet> model;
    std::unique_ptr<InferenceEngine> engine;
    std::unique_ptr<grpc::Service> service;
    std::unique_ptr<grpc::Server> server;
    std::unique_ptr<HeartbeatSender> heartbeat;
};

template <typename Traits>
std::unique_ptr<VariantService> start_variant(const ServerArgs& args, const std::string& variant,
                                              const ServerArgs::PerVariant& spec,
                                              const PrecomputedTables& tables, torch::Device device) {
    auto vs = std::make_unique<VariantService>();
    vs->variant = variant;
    if (spec.checkpoint.empty()) throw std::runtime_error("no checkpoint for " + variant);
    ModelConfig model_cfg = ModelTrainer::config_from_checkpoint(spec.checkpoint);
    // Fail loudly on a variant mismatch rather than trust the filename
    // (16_ai_inference_server.md §4.3).
    const int expected_game_variant = (Traits::kNumPlayers == 4) ? kGameVariant2v2 : kGameVariant1v1;
    if (model_cfg.game_variant != expected_game_variant)
        throw std::runtime_error("checkpoint game_variant (" + std::to_string(model_cfg.game_variant) +
                                 ") does not match variant " + variant);
    if (!is_compatible_tensor_layout<Traits>(model_cfg.tensor_version, model_cfg.input_size))
        throw std::runtime_error(
            "checkpoint tensor layout (tensor_version=" + std::to_string(model_cfg.tensor_version) +
            ", input_size=" + std::to_string(model_cfg.input_size) +
            ") is incompatible with variant " + variant +
            " in this build (latest tensor_version=" +
            std::to_string(latest_tensor_version_for_game(expected_game_variant)) +
            ", kTensorSize=" + std::to_string(Traits::kTensorSize) + "): " + spec.checkpoint);
#ifdef PRO_YAMS_DP_RISK_EXPERIMENT
    if constexpr (std::is_same_v<Traits, Yams1v1>) {
        if (args.dp_mode == "distilled" &&
            model_cfg.input_size > Yams1v1::kTensorSizeV2 &&
            (!tables.dp_tables.distilled || !tables.dp_tables.distilled->supports_variance())) {
            throw std::runtime_error(
                "1v1 checkpoint requires V3+ DP variance features (input_size=" +
                std::to_string(model_cfg.input_size) +
                "), but distilled DP artifacts at '" + args.dp_distilled_artifacts +
                "' do not support variance (missing t5.dpml / t5_patches.bin / var.q8)");
        }
    }
#endif
    ModelTrainer trainer(model_cfg, device);
    trainer.load_weights(spec.checkpoint);
    vs->model = trainer.clone_for_inference(device);
    vs->model->to(device);
    vs->model->eval();
    std::cout << "[" << variant << "] loaded model from: " << spec.checkpoint
              << " (input_size=" << model_cfg.input_size << ")\n";

    vs->engine = std::make_unique<InferenceEngine>(vs->model, device);
    vs->service = std::make_unique<YamsAIServiceImpl<Traits>>(tables, *vs->engine);
    grpc::ServerBuilder builder;
    vs->address = "0.0.0.0:" + std::to_string(spec.port);
    builder.AddListeningPort(vs->address, grpc::InsecureServerCredentials());
    builder.RegisterService(vs->service.get());
    vs->server = builder.BuildAndStart();
    if (!vs->server) throw std::runtime_error("failed to start gRPC server on " + vs->address);

    // T64: optional heartbeat to the pro-yams backend's live-pool registry
    // (T63). Only starts a thread if --backend-url was given; started here
    // (after BuildAndStart succeeds) so we never advertise an instance that
    // isn't actually serving yet.
    HeartbeatConfig hb_config;
    hb_config.backend_url = args.backend_url;
    hb_config.variant = variant;
    hb_config.dp_mode = args.dp_mode;
    hb_config.device = device.is_cuda() ? "cuda" : "cpu";
    hb_config.interval_ms = args.heartbeat_interval_ms;
    hb_config.retry_base_ms = args.heartbeat_retry_base_ms;
    // Read from the environment, not a flag, so the secret never shows in `ps`.
    if (const char* secret = std::getenv("AI_HEARTBEAT_SECRET")) hb_config.auth_secret = secret;
    hb_config.advertise_addr =
        spec.advertise_addr.empty() ? ("127.0.0.1:" + std::to_string(spec.port)) : spec.advertise_addr;
    hb_config.instance_id = spec.instance_id.empty() ? hb_config.advertise_addr : spec.instance_id;
    vs->heartbeat = std::make_unique<HeartbeatSender>(hb_config);
    vs->heartbeat->start();
    if (!args.backend_url.empty()) {
        std::cout << "[" << variant << "] heartbeat: registering with " << args.backend_url
                  << "/v1/ai/heartbeat every " << (args.heartbeat_interval_ms / 1000) << "s as instance \""
                  << hb_config.instance_id << "\" (advertise " << hb_config.advertise_addr << ")"
                  << (hb_config.auth_secret.empty() ? " without a shared secret" : " with the shared secret")
                  << "\n";
    }
    std::cout << "YamsAI server (" << variant << ") listening on " << vs->address
              << " (dp-mode=" << args.dp_mode << ")\n";
    return vs;
}

// Serves the requested variants from one process: solver tables and the DP
// backend are built once and shared by every variant's service.
int run(const ServerArgs& args, bool serve_1v1, bool serve_2v2) {
    torch::Device device = select_device(args.device);
    std::cout << "Device: " << (device.is_cuda() ? "cuda" : "cpu") << "\n";
    set_game_rules({/*yams_first_roll_bonus=*/true});
    std::cout << "Building solver tables...\n";
    PrecomputedTables tables = build_tables(args, device);

    std::vector<std::unique_ptr<VariantService>> services;
    try {
        if (serve_1v1) services.push_back(start_variant<Yams1v1>(args, "1v1", args.v1v1, tables, device));
        if (serve_2v2) services.push_back(start_variant<Yams2v2>(args, "2v2", args.v2v2, tables, device));
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        for (auto& vs : services) { vs->heartbeat->stop(); vs->server->Shutdown(); }
        return 1;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    // Polls the flag from a normal thread and calls Shutdown() there --
    // never from the signal handler itself (see signal_handler's comment).
    std::thread shutdown_watcher([&services]() {
        while (!g_shutdown.load(std::memory_order_relaxed))
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        for (auto& vs : services) vs->server->Shutdown();
    });
    std::cout << "Press Ctrl+C to stop.\n";
    for (auto& vs : services) vs->server->Wait();
    g_shutdown.store(true, std::memory_order_relaxed);  // in case Wait() returned another way
    for (auto& vs : services) vs->heartbeat->stop();
    shutdown_watcher.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    at::set_num_interop_threads(1);

    ServerArgs args = parse_args(argc, argv);
    auto default_ckpt = [](const std::string& v) {
        return "/home/sorin/pro-yams/models/weights/" + v + "/best";
    };
    if (args.variant == "both") {
        if (args.v1v1.port == 0 || args.v2v2.port == 0) {
            std::cerr << "--variant both needs --port-1v1 and --port-2v2\n";
            return 1;
        }
        if (args.v1v1.checkpoint.empty()) args.v1v1.checkpoint = default_ckpt("1v1");
        if (args.v2v2.checkpoint.empty()) args.v2v2.checkpoint = default_ckpt("2v2");
        return run(args, true, true);
    }
    if (args.variant != "1v1" && args.variant != "2v2") {
        std::cerr << "Unknown --variant: " << args.variant << " (expected 1v1|2v2|both)\n";
        return 1;
    }
    // Single-variant flags map onto that variant's spec (unchanged CLI).
    ServerArgs::PerVariant& spec = args.variant == "1v1" ? args.v1v1 : args.v2v2;
    spec.port = args.port;
    spec.checkpoint = args.checkpoint.empty() ? default_ckpt(args.variant) : args.checkpoint;
    spec.advertise_addr = args.advertise_addr;
    spec.instance_id = args.instance_id;
    return run(args, args.variant == "1v1", args.variant == "2v2");
}
