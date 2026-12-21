// Tests for HeartbeatSender's send/retry timing. The sender is the only thing
// that puts an instance into the backend's registry, and its retry shape is
// load-bearing: the steady interval is minutes long, so a failed beat that
// waited a full interval before retrying would leave this instance out of the
// pool for minutes after a momentary backend blip.
#include "ai_server/heartbeat_sender.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace {

// A stub /v1/ai/heartbeat receiver on an ephemeral port.
class StubBackend {
public:
    // fail_first_n: how many initial requests answer 500 instead of 200.
    explicit StubBackend(int fail_first_n = 0) : fail_first_n_(fail_first_n) {
        server_.Post("/v1/ai/heartbeat",
                     [this](const httplib::Request& req, httplib::Response& res) {
                         {
                             std::lock_guard<std::mutex> lock(mutex_);
                             bodies_.push_back(req.body);
                             auths_.push_back(req.get_header_value("Authorization"));
                             stamps_.push_back(std::chrono::steady_clock::now());
                         }
                         if (count() <= fail_first_n_) {
                             res.status = 500;
                             res.set_content("nope", "text/plain");
                         } else {
                             res.status = 200;
                             res.set_content("{\"status\":\"ok\"}", "application/json");
                         }
                     });

        port_ = server_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this]() { server_.listen_after_bind(); });
        // bind_to_any_port has already bound, so a client can connect as soon
        // as the listen loop starts; give it a moment to get there.
        while (!server_.is_running()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    ~StubBackend() {
        server_.stop();
        if (thread_.joinable()) thread_.join();
    }

    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

    int count() {
        std::lock_guard<std::mutex> lock(mutex_);
        return static_cast<int>(bodies_.size());
    }

    std::string body(size_t i) {
        std::lock_guard<std::mutex> lock(mutex_);
        return bodies_.at(i);
    }

    std::string auth(size_t i) {
        std::lock_guard<std::mutex> lock(mutex_);
        return auths_.at(i);
    }

    // Milliseconds between request i and request i+1.
    long long gap_ms(size_t i) {
        std::lock_guard<std::mutex> lock(mutex_);
        return std::chrono::duration_cast<std::chrono::milliseconds>(stamps_.at(i + 1) -
                                                                    stamps_.at(i))
            .count();
    }

    // Waits up to timeout_ms for at least n requests. Returns whether it got there.
    bool wait_for(int n, int timeout_ms) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if (count() >= n) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return count() >= n;
    }

private:
    httplib::Server server_;
    std::thread thread_;
    int port_ = 0;
    int fail_first_n_ = 0;
    std::mutex mutex_;
    std::vector<std::string> bodies_;
    std::vector<std::string> auths_;
    std::vector<std::chrono::steady_clock::time_point> stamps_;
};

HeartbeatConfig make_config(const std::string& url) {
    HeartbeatConfig config;
    config.backend_url = url;
    config.instance_id = "gpu-1v1";
    config.variant = "1v1";
    config.advertise_addr = "127.0.0.1:60051";
    config.dp_mode = "real";
    config.device = "cuda";
    return config;
}

}  // namespace

// The registry only learns an instance exists when a beat lands, so waiting a
// full interval after startup would mean minutes of the pool not knowing about
// a server that is up and serving.
TEST(HeartbeatSenderTest, SendsImmediatelyOnStart) {
    StubBackend backend;

    HeartbeatConfig config = make_config(backend.url());
    config.interval_ms = 600000;  // long enough that only the startup beat can land

    HeartbeatSender sender(config);
    sender.start();
    EXPECT_TRUE(backend.wait_for(1, 5000));
    sender.stop();

    ASSERT_GE(backend.count(), 1);
    const auto body = nlohmann::json::parse(backend.body(0));
    EXPECT_EQ(body.at("instanceId"), "gpu-1v1");
    EXPECT_EQ(body.at("variant"), "1v1");
    EXPECT_EQ(body.at("endpoint"), "127.0.0.1:60051");
    EXPECT_EQ(body.at("dpMode"), "real");
    EXPECT_EQ(body.at("device"), "cuda");
}

// The backend rejects heartbeats without its shared secret in production, so a
// configured secret has to travel as a bearer token -- and none is sent when
// no secret is configured.
TEST(HeartbeatSenderTest, SendsTheSharedSecretAsABearerToken) {
    StubBackend with_secret;
    HeartbeatConfig config = make_config(with_secret.url());
    config.interval_ms = 600000;
    config.auth_secret = "s3cret-value";
    HeartbeatSender sender(config);
    sender.start();
    ASSERT_TRUE(with_secret.wait_for(1, 5000));
    sender.stop();
    EXPECT_EQ(with_secret.auth(0), "Bearer s3cret-value");

    StubBackend without_secret;
    HeartbeatConfig plain = make_config(without_secret.url());
    plain.interval_ms = 600000;
    HeartbeatSender plain_sender(plain);
    plain_sender.start();
    ASSERT_TRUE(without_secret.wait_for(1, 5000));
    plain_sender.stop();
    EXPECT_EQ(without_secret.auth(0), "");
}

// The steady interval is the ceiling for retries, not the floor: a failed beat
// means eviction is approaching, so the retry must come well before the next
// scheduled interval.
TEST(HeartbeatSenderTest, RetriesFailuresFasterThanTheSteadyInterval) {
    StubBackend backend(/*fail_first_n=*/1);

    HeartbeatConfig config = make_config(backend.url());
    config.interval_ms = 600000;   // 10 min -- a retry at this cadence never lands
    config.retry_base_ms = 1000;   // floored at 1s by the sender

    HeartbeatSender sender(config);
    sender.start();
    // Second request can only be a retry: the steady interval is 10 minutes.
    EXPECT_TRUE(backend.wait_for(2, 10000));
    sender.stop();

    ASSERT_GE(backend.count(), 2);
    EXPECT_LT(backend.gap_ms(0), 5000) << "retry waited near the steady interval";
}

// After recovering, the sender must fall back to the slow steady interval --
// otherwise a single failure would leave it beating every second forever, which
// is the hammering this interval exists to avoid.
TEST(HeartbeatSenderTest, ReturnsToTheSteadyIntervalAfterRecovery) {
    StubBackend backend(/*fail_first_n=*/1);

    HeartbeatConfig config = make_config(backend.url());
    config.interval_ms = 600000;
    config.retry_base_ms = 1000;

    HeartbeatSender sender(config);
    sender.start();
    ASSERT_TRUE(backend.wait_for(2, 10000));  // beat 1 failed, beat 2 succeeded

    // A third beat would have to wait out the 10-minute steady interval.
    EXPECT_FALSE(backend.wait_for(3, 4000))
        << "kept retrying at the fast cadence after a successful beat";
    sender.stop();
}

// Omitting --backend-url must not start a thread or emit anything: existing
// single-endpoint deployments have no heartbeat receiver at all.
TEST(HeartbeatSenderTest, DisabledWhenBackendUrlEmpty) {
    StubBackend backend;

    HeartbeatConfig config = make_config(backend.url());
    config.backend_url.clear();

    HeartbeatSender sender(config);
    sender.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    sender.stop();  // must not hang

    EXPECT_EQ(backend.count(), 0);
}

// stop() has to be prompt even mid-wait: it runs on the shutdown path after
// gRPC's Wait() returns, and a sender that slept out its interval would add
// minutes to every restart.
TEST(HeartbeatSenderTest, StopIsPromptDuringALongWait) {
    StubBackend backend;

    HeartbeatConfig config = make_config(backend.url());
    config.interval_ms = 600000;

    HeartbeatSender sender(config);
    sender.start();
    ASSERT_TRUE(backend.wait_for(1, 5000));

    const auto begin = std::chrono::steady_clock::now();
    sender.stop();
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    EXPECT_LT(elapsed, 2000);
}
