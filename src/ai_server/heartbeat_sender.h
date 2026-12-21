// ===========================================================================
// HeartbeatSender -- background thread that periodically announces this
// ai_server instance to the pro-yams backend (T64, mirrors the backend-side
// registry in pro-yams T63). Optional: if backend_url is empty, the sender
// never starts a thread and heartbeats are simply not sent -- existing
// deployments without a heartbeat-receiving backend keep working unchanged.
//
// The heartbeat is a *registration lease*, not a liveness probe. Liveness is
// detected on the actual data path by the backend's per-endpoint circuit
// breaker, which sees real gRPC failures immediately; a heartbeat travelling
// over a different path (HTTPS/Cloudflare vs. the gRPC tunnel) can only ever
// give a second, less reliable opinion about the same question. So the steady
// interval is deliberately slow (5 min) -- it only has to renew the lease
// before the backend's staleness window expires.
//
// Retry policy is the inverse of the usual shape: the steady interval is the
// *ceiling*, not the floor. A failed heartbeat means this instance is at risk
// of being evicted, so we retry sooner than the steady interval and back off
// toward it -- fast recovery from a short blip, no hammering during a long
// outage.
//
// Uses cpp-httplib (already vendored for src/ui/ via CMake FetchContent) as
// an HTTP *client* here, and nlohmann/json (same vendoring) for the body --
// no new dependency introduced.
// ===========================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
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
    // Shared secret the backend requires on /v1/ai/heartbeat (its
    // AI_HEARTBEAT_SECRET). Sent as "Authorization: Bearer <secret>" when set.
    std::string auth_secret;

    // Steady-state lease renewal interval. Must stay comfortably under the
    // backend's staleness window (AI_POOL_STALENESS_MS, default 3x this).
    int interval_ms = 300000;      // 5 min

    // First retry delay after a failure; doubles per consecutive failure and
    // is clamped to interval_ms. Never larger than interval_ms.
    int retry_base_ms = 15000;     // 15 s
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
        // At a 5-minute interval this is what makes startup registration
        // prompt; everything after it is just lease renewal.
        send_once();

        while (running_.load(std::memory_order_relaxed)) {
            const int delay_ms = next_delay_ms();
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait_for(lock, std::chrono::milliseconds(delay_ms),
                         [this]() { return !running_.load(std::memory_order_relaxed); });
            if (!running_.load(std::memory_order_relaxed)) break;
            lock.unlock();
            send_once();
        }
    }

    // Steady interval on success; exponential backoff from retry_base_ms up to
    // the steady interval while failing. Jittered +/-10% so that instances
    // sharing a host (and a restart) don't converge on the same send instant.
    int next_delay_ms() {
        int delay = config_.interval_ms;
        if (consecutive_failures_ > 0) {
            const int base = std::min(config_.retry_base_ms, config_.interval_ms);
            // Cap the shift so 2^n cannot overflow before the clamp applies.
            const int shift = std::min(consecutive_failures_ - 1, 20);
            const long long grown = static_cast<long long>(base) << shift;
            delay = static_cast<int>(std::min<long long>(grown, config_.interval_ms));
        }
        std::uniform_int_distribution<int> jitter(-delay / 10, delay / 10);
        return std::max(1000, delay + jitter(rng_));
    }

    void send_once() {
        nlohmann::json body = {
            {"instanceId", config_.instance_id},
            {"variant", config_.variant},
            {"endpoint", config_.advertise_addr},
            {"dpMode", config_.dp_mode},
            {"device", config_.device},
        };

        std::string failure;
        try {
            // One client for the process lifetime: at a 5-minute interval the
            // connection will usually have been closed by the peer anyway, but
            // reusing it avoids a fresh TCP+TLS handshake on every retry during
            // an outage, which is when sends are most frequent.
            if (!client_) {
                client_ = std::make_unique<httplib::Client>(config_.backend_url);
                client_->set_connection_timeout(2, 0);  // 2s
                client_->set_read_timeout(2, 0);
                client_->set_keep_alive(true);
                client_->set_default_headers({{"User-Agent", "pro-yams-ai_server/1 (heartbeat)"}});
            }
            httplib::Headers headers;
            if (!config_.auth_secret.empty()) {
                headers.emplace("Authorization", "Bearer " + config_.auth_secret);
            }
            auto res = client_->Post("/v1/ai/heartbeat", headers, body.dump(), "application/json");
            if (!res) {
                failure = "no response";
            } else if (res->status >= 300) {
                failure = "status " + std::to_string(res->status);
            }
        } catch (const std::exception& e) {
            // Heartbeats are a side-channel; never let a failure here affect
            // inference serving.
            failure = std::string("exception: ") + e.what();
        }

        if (failure.empty()) {
            if (consecutive_failures_ > 0) {
                log("[heartbeat] recovered after " + std::to_string(consecutive_failures_) +
                    " failed attempt(s)");
            }
            consecutive_failures_ = 0;
            return;
        }

        // A failed send may have left the keep-alive connection in a bad state
        // (or the backend may have moved); rebuild it on the next attempt.
        client_.reset();
        ++consecutive_failures_;

        // Don't narrate every retry of a long outage -- that is what turned a
        // backend restart into hundreds of identical log lines. First failure,
        // then every 10th, is enough to see both the onset and that it persists.
        if (consecutive_failures_ == 1 || consecutive_failures_ % 10 == 0) {
            log("[heartbeat] POST to " + config_.backend_url + "/v1/ai/heartbeat failed (" +
                failure + ") -- attempt " + std::to_string(consecutive_failures_) +
                ", retrying in ~" + std::to_string(next_delay_ms() / 1000) + "s");
        }
    }

    // Single write so concurrent instances sharing a terminal interleave whole
    // lines rather than tearing mid-message.
    static void log(const std::string& message) { std::cerr << message + "\n"; }

    HeartbeatConfig config_;
    std::atomic<bool> running_{false};
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;

    // Touched only by the sender thread.
    std::unique_ptr<httplib::Client> client_;
    int consecutive_failures_ = 0;
    std::mt19937 rng_{std::random_device{}()};
};
