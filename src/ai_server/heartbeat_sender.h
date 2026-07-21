// ===========================================================================
// HeartbeatSender -- background thread that periodically announces this
// ai_server instance to the pro-yams backend (T64, mirrors the backend-side
// registry in pro-yams T63). Optional: if backend_url is empty, the sender
// never starts a thread and heartbeats are simply not sent -- existing
// deployments without a heartbeat-receiving backend keep working unchanged.
//
// Uses cpp-httplib (already vendored for src/ui/ via CMake FetchContent) as
// an HTTP *client* here, and nlohmann/json (same vendoring) for the body --
// no new dependency introduced.
// ===========================================================================
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <httplib.h>
#include <nlohmann/json.hpp>

struct HeartbeatConfig {
    std::string backend_url;       // e.g. "http://127.0.0.1:3000"; empty disables heartbeats
    std::string instance_id;
    std::string variant;           // "1v1" | "2v2"
    std::string advertise_addr;    // dialable host:port other hosts should use for gRPC
    std::string dp_mode;           // "real" | "distilled"
    std::string device;            // "cpu" | "cuda"
    int         interval_ms = 5000;
};

class HeartbeatSender {
public:
    explicit HeartbeatSender(HeartbeatConfig config) : config_(std::move(config)) {}

    ~HeartbeatSender() { stop(); }

    // No-op if backend_url is empty.
    void start() {
        if (config_.backend_url.empty()) return;
        running_.store(true, std::memory_order_relaxed);
        thread_ = std::thread([this]() { run(); });
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_relaxed)) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            cv_.notify_all();
        }
        if (thread_.joinable()) thread_.join();
    }

private:
    void run() {
        // Send one immediately so the backend's registry picks the instance
        // up right away rather than waiting a full interval after startup.
        send_once();
        while (running_.load(std::memory_order_relaxed)) {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::milliseconds(config_.interval_ms),
                         [this]() { return !running_.load(std::memory_order_relaxed); });
            if (!running_.load(std::memory_order_relaxed)) break;
            send_once();
        }
    }

    void send_once() {
        nlohmann::json body = {
            {"instanceId", config_.instance_id},
            {"variant", config_.variant},
            {"endpoint", config_.advertise_addr},
            {"dpMode", config_.dp_mode},
            {"device", config_.device},
        };

        try {
            httplib::Client client(config_.backend_url);
            client.set_connection_timeout(2, 0);  // 2s
            client.set_read_timeout(2, 0);
            auto res = client.Post("/v1/ai/heartbeat", body.dump(), "application/json");
            if (!res || res->status >= 300) {
                std::cerr << "[heartbeat] POST to " << config_.backend_url
                          << "/v1/ai/heartbeat failed"
                          << (res ? (" (status " + std::to_string(res->status) + ")") : " (no response)")
                          << " -- will retry next interval\n";
            }
        } catch (const std::exception& e) {
            // Heartbeats are a side-channel; never let a failure here affect
            // inference serving.
            std::cerr << "[heartbeat] exception sending heartbeat: " << e.what() << "\n";
        }
    }

    HeartbeatConfig config_;
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;
};
