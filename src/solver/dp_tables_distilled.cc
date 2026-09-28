#include "solver/dp_tables_distilled.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// Mirrors pro-yams/tools/dp-distill/distill.py's table constants exactly.
constexpr int kNumTurns     = 79;
constexpr int kNumVariants  = 5;
constexpr int kUpperStates  = 6400;
constexpr int kMiddleStates = 1690;
constexpr int kLowerStates  = 17640;
constexpr int kT1Out        = 100;   // curve slots R=1..100
constexpr int kT4Out        = 106;   // curve slots S=0..105
constexpr float kT5SdMax    = 260.0f; // t5 sigma scale (distill_var.py SD_MAX)
constexpr float kT4ValMax   = 605.0f;
constexpr float kNegInf     = -1.0e30f;  // matches dp_tables_compute.cc's kNegInf
constexpr float kMidEvScale = 61.0f;
constexpr float kLowEvScale = 329.0f;
constexpr uint32_t kBaseT4 =
    static_cast<uint32_t>(kNumTurns) * kNumVariants * kUpperStates * kT1Out;
constexpr uint32_t kDpmlMagic = 0x4C4D5044;  // 'DPML'

// Feature vector v1 (49 dims) -- see 16_ai_inference_server.md / dp-distill's
// README for the layout; ported directly from distill.py's upper_features().
constexpr int kRadix[6]        = {5, 5, 4, 4, 4, 4};
constexpr float kUpperMaxV[6]  = {5.f, 10.f, 15.f, 20.f, 25.f, 30.f};
constexpr int kUpperVals0[5]   = {-1, 0, 3, 4, 5};
constexpr int kUpperVals1[5]   = {-1, 0, 6, 8, 10};
constexpr int kUpperVals2[4]   = {-1, 0, 12, 15};
constexpr int kUpperVals3[4]   = {-1, 0, 16, 20};
constexpr int kUpperVals4[4]   = {-1, 0, 20, 25};
constexpr int kUpperVals5[4]   = {-1, 0, 24, 30};
const int* const kUpperVals[6] = {kUpperVals0, kUpperVals1, kUpperVals2,
                                  kUpperVals3, kUpperVals4, kUpperVals5};
constexpr float kTCenters[6]   = {2.f, 8.f, 16.f, 28.f, 44.f, 62.f};
constexpr int kFeatDim         = 49;

void build_upper_features(int T, int v, int sc, float out[kFeatDim]) {
    int idx = 0;
    int s = sc;
    float open_cnt = 0.f, pot = 0.f, thr = 0.f;
    for (int ci = 0; ci < 6; ++ci) {
        const int r = kRadix[ci];
        const int cat = s % r;
        s /= r;
        for (int k = 0; k < r; ++k) out[idx++] = (k == cat) ? 1.0f : 0.0f;
        const bool is_open = cat != 0;
        const int val = kUpperVals[ci][cat];
        open_cnt += is_open ? 1.0f : 0.0f;
        pot += is_open ? kUpperMaxV[ci] : 0.0f;
        const float thr_i = (is_open && val > 0) ? static_cast<float>(val) : 0.0f;
        thr += thr_i;
        out[idx++] = thr_i / kUpperMaxV[ci];
    }
    for (int k = 0; k < kNumVariants; ++k) out[idx++] = (k == v) ? 1.0f : 0.0f;
    const float t = static_cast<float>(T) / 78.0f;
    out[idx++] = t;
    out[idx++] = t * t;
    out[idx++] = open_cnt / 6.0f;
    out[idx++] = pot / 105.0f;
    out[idx++] = thr / 105.0f;
    out[idx++] = std::min(static_cast<float>(T) / std::max(open_cnt, 1.0f), 12.0f) / 12.0f;
    for (int c = 0; c < 6; ++c) {
        const float d = (static_cast<float>(T) - kTCenters[c]) / 9.0f;
        out[idx++] = std::exp(-d * d);
    }
    // idx == kFeatDim here by construction.
}

struct LinearLayer {
    torch::Tensor weight;  // [out, in], float32, on target device
    torch::Tensor bias;    // [out]
    size_t bytes = 0;
};

LinearLayer read_linear_fp16(std::ifstream& f, torch::Device device) {
    uint32_t rows = 0, cols = 0;
    f.read(reinterpret_cast<char*>(&rows), 4);
    f.read(reinterpret_cast<char*>(&cols), 4);
    if (!f) throw std::runtime_error("dpml: truncated layer header");

    std::vector<uint16_t> wbuf(static_cast<size_t>(rows) * cols);
    f.read(reinterpret_cast<char*>(wbuf.data()), wbuf.size() * 2);
    std::vector<uint16_t> bbuf(rows);
    f.read(reinterpret_cast<char*>(bbuf.data()), bbuf.size() * 2);
    if (!f) throw std::runtime_error("dpml: truncated layer data");

    LinearLayer layer;
    layer.weight = torch::from_blob(wbuf.data(), {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                                    torch::kFloat16).clone().to(torch::kFloat32).to(device);
    layer.bias = torch::from_blob(bbuf.data(), {static_cast<int64_t>(rows)},
                                  torch::kFloat16).clone().to(torch::kFloat32).to(device);
    layer.bytes = wbuf.size() * 2 + bbuf.size() * 2;
    return layer;
}

std::vector<LinearLayer> read_dpml(const std::string& path, torch::Device device,
                                   uint32_t expect_kind, int expect_n_linear,
                                   size_t* bytes_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("dpml: cannot open " + path);

    uint32_t magic = 0, container_version = 0, feature_version = 0, kind = 0, n_linear = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&container_version), 4);
    f.read(reinterpret_cast<char*>(&feature_version), 4);
    f.read(reinterpret_cast<char*>(&kind), 4);
    f.read(reinterpret_cast<char*>(&n_linear), 4);
    if (!f || magic != kDpmlMagic || kind != expect_kind ||
        static_cast<int>(n_linear) != expect_n_linear) {
        throw std::runtime_error("dpml: bad header in " + path);
    }
    (void)container_version;
    (void)feature_version;

    std::vector<LinearLayer> layers;
    layers.reserve(n_linear);
    size_t total_bytes = 0;
    for (uint32_t i = 0; i < n_linear; ++i) {
        layers.push_back(read_linear_fp16(f, device));
        total_bytes += layers.back().bytes;
    }
    if (bytes_out) *bytes_out += total_bytes;
    return layers;
}

// Kept quantised in memory (1 byte per entry instead of 4); decoded on read
// with the same float arithmetic the old eager expansion used, so every
// returned value is bit-identical.
std::vector<uint8_t> read_q8_plane(std::ifstream& f, size_t n) {
    std::vector<uint8_t> raw(n);
    f.read(reinterpret_cast<char*>(raw.data()), n);
    if (!f) throw std::runtime_error("q8: truncated table");
    return raw;
}
inline float q8_prob(uint8_t raw) { return raw / 255.0f; }
inline float q8_ev(uint8_t raw, float ev_scale) { return (raw / 255.0f) * ev_scale; }

}  // namespace

struct DistilledDpBackend::Impl {
    torch::Device device;

    // t1: body[0..3] (Linear+GELU each) then head (raw logits, no activation).
    std::vector<LinearLayer> t1_layers;  // size 5: body x4 + head
    // t4: body[0..3] (Linear+GELU each), then val head, then mask head.
    std::vector<LinearLayer> t4_layers;  // size 6: body x4 + val + msk

    std::vector<uint8_t> mid_prob, mid_ev;   // raw q8 (see q8_prob / q8_ev)
    std::vector<uint8_t> low_prob, low_ev;

    std::vector<uint32_t> t1_patch_keys;
    std::vector<uint8_t>  t1_patch_vals;
    std::vector<uint32_t> t4_patch_keys;
    std::vector<uint16_t> t4_patch_vals;

    size_t bytes = 0;

    // Optional variance artifacts (t5 sigma curve, its patches, mid/low sigma q8).
    bool has_var = false;
    std::vector<LinearLayer> t5_layers;  // size 5: body x4 + head (sigmoid)
    std::vector<uint32_t> t5_patch_keys;
    std::vector<uint16_t> t5_patch_vals;
    std::vector<uint8_t> mid_sd, low_sd;
    float mid_sd_scale = 0.0f, low_sd_scale = 0.0f;
    mutable std::unordered_map<uint32_t, std::vector<float>> t5_curves;          // kT4Out

    torch::Tensor t5_forward_curve(int t, int v, int sc) const {
        float feat[kFeatDim];
        build_upper_features(t, v, sc, feat);
        torch::NoGradGuard ng;
        torch::Tensor h = torch::from_blob(feat, {1, kFeatDim}, torch::kFloat32).clone().to(device);
        for (int i = 0; i < 4; ++i)
            h = torch::gelu(torch::linear(h, t5_layers[i].weight, t5_layers[i].bias));
        return torch::sigmoid(torch::linear(h, t5_layers[4].weight, t5_layers[4].bias))
            .to(torch::kCPU).contiguous();
    }

    // t5 sigma-curve output (before the kT5SdMax scale) at s, via the cache.
    float t5_point(int t, int v, int sc, int s) const {
        if (curve_capacity == 0) return t5_forward_curve(t, v, sc)[0][s].item<float>();
        const uint32_t key = curve_key(t, v, sc);
        {
            std::lock_guard<std::mutex> lock(curve_mutex);
            auto it = t5_curves.find(key);
            if (it != t5_curves.end()) return it->second[s];
        }
        torch::Tensor curve = t5_forward_curve(t, v, sc);
        std::vector<float> values(curve.data_ptr<float>(), curve.data_ptr<float>() + kT4Out);
        const float out = values[s];
        std::lock_guard<std::mutex> lock(curve_mutex);
        if (t5_curves.size() >= curve_capacity) t5_curves.clear();
        t5_curves.emplace(key, std::move(values));
        return out;
    }

    // Curve caches (see set_curve_cache_capacity). Keyed by (t, v, sc).
    size_t curve_capacity = 0;
    mutable std::mutex curve_mutex;
    mutable std::unordered_map<uint32_t, std::vector<float>> t1_curves;          // kT1Out
    mutable std::unordered_map<uint32_t, std::vector<float>> t4_curves;          // fut | mask (2*kT4Out)

    static uint32_t curve_key(int t, int v, int sc) {
        return (static_cast<uint32_t>(t) * kNumVariants + static_cast<uint32_t>(v)) * kUpperStates +
               static_cast<uint32_t>(sc);
    }

    explicit Impl(torch::Device dev) : device(dev) {}

    // Value of the t1 curve at r (1-based), via the cache when enabled.
    float t1_point(int t, int v, int sc, int r) const {
        if (curve_capacity == 0) return t1_forward_curve(t, v, sc)[0][r - 1].item<float>();
        const uint32_t key = curve_key(t, v, sc);
        {
            std::lock_guard<std::mutex> lock(curve_mutex);
            auto it = t1_curves.find(key);
            if (it != t1_curves.end()) return it->second[r - 1];
        }
        torch::Tensor curve = t1_forward_curve(t, v, sc);
        std::vector<float> values(curve.data_ptr<float>(), curve.data_ptr<float>() + kT1Out);
        const float out = values[r - 1];
        std::lock_guard<std::mutex> lock(curve_mutex);
        if (t1_curves.size() >= curve_capacity) t1_curves.clear();
        t1_curves.emplace(key, std::move(values));
        return out;
    }

    // (fut[s], mask[s]) of the t4 curves, via the cache when enabled.
    std::pair<float, float> t4_point(int t, int v, int sc, int s) const {
        if (curve_capacity == 0) {
            torch::Tensor fut, mask;
            t4_forward_curves(t, v, sc, fut, mask);
            return {fut[0][s].item<float>(), mask[0][s].item<float>()};
        }
        const uint32_t key = curve_key(t, v, sc);
        {
            std::lock_guard<std::mutex> lock(curve_mutex);
            auto it = t4_curves.find(key);
            if (it != t4_curves.end()) return {it->second[s], it->second[kT4Out + s]};
        }
        torch::Tensor fut, mask;
        t4_forward_curves(t, v, sc, fut, mask);
        std::vector<float> values(2 * kT4Out);
        std::memcpy(values.data(), fut.data_ptr<float>(), kT4Out * sizeof(float));
        std::memcpy(values.data() + kT4Out, mask.data_ptr<float>(), kT4Out * sizeof(float));
        const std::pair<float, float> out{values[s], values[kT4Out + s]};
        std::lock_guard<std::mutex> lock(curve_mutex);
        if (t4_curves.size() >= curve_capacity) t4_curves.clear();
        t4_curves.emplace(key, std::move(values));
        return out;
    }

    torch::Tensor t1_forward_curve(int t, int v, int sc) const {
        float feat[kFeatDim];
        build_upper_features(t, v, sc, feat);
        torch::NoGradGuard ng;
        torch::Tensor h = torch::from_blob(feat, {1, kFeatDim}, torch::kFloat32).clone().to(device);
        for (int i = 0; i < 4; ++i)
            h = torch::gelu(torch::linear(h, t1_layers[i].weight, t1_layers[i].bias));
        torch::Tensor logits = torch::linear(h, t1_layers[4].weight, t1_layers[4].bias);
        torch::Tensor w = torch::softmax(logits, -1);
        torch::Tensor curve = w.flip({-1}).cumsum(-1).flip({-1}).slice(1, 0, kT1Out);
        return curve.to(torch::kCPU).contiguous();
    }

    void t4_forward_curves(int t, int v, int sc, torch::Tensor& fut, torch::Tensor& mask) const {
        float feat[kFeatDim];
        build_upper_features(t, v, sc, feat);
        torch::NoGradGuard ng;
        torch::Tensor h = torch::from_blob(feat, {1, kFeatDim}, torch::kFloat32).clone().to(device);
        for (int i = 0; i < 4; ++i)
            h = torch::gelu(torch::linear(h, t4_layers[i].weight, t4_layers[i].bias));
        torch::Tensor z_raw = torch::linear(h, t4_layers[4].weight, t4_layers[4].bias);
        torch::Tensor z = 15.0 * torch::tanh(z_raw / 15.0);
        torch::Tensor p = torch::softmax(z, -1);
        fut = p.cumsum(-1).slice(1, 0, kT4Out).to(torch::kCPU).contiguous();
        torch::Tensor msk_raw = torch::linear(h, t4_layers[5].weight, t4_layers[5].bias);
        mask = torch::sigmoid(msk_raw).to(torch::kCPU).contiguous();
    }
};

DistilledDpBackend::DistilledDpBackend(const std::string& artifacts_dir, torch::Device device)
    : impl_(std::make_unique<Impl>(device)) {
    const std::string dir = artifacts_dir.empty() ? "." : artifacts_dir;
    const std::string sep = (dir.back() == '/') ? "" : "/";

    impl_->t1_layers = read_dpml(dir + sep + "t1.dpml", device, /*kind=*/1, /*n_linear=*/5, &impl_->bytes);
    impl_->t4_layers = read_dpml(dir + sep + "t4.dpml", device, /*kind=*/2, /*n_linear=*/6, &impl_->bytes);

    auto load_q8 = [&](const std::string& name, int per_tv_states,
                       std::vector<uint8_t>& prob, std::vector<uint8_t>& ev) {
        std::ifstream f(dir + sep + name, std::ios::binary);
        if (!f) throw std::runtime_error("q8: cannot open " + name);
        uint32_t magic = 0, states = 0;
        float scale = 0.0f;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&states), 4);
        f.read(reinterpret_cast<char*>(&scale), 4);
        if (!f || magic != kDpmlMagic || static_cast<int>(states) != per_tv_states) {
            throw std::runtime_error("q8: bad header in " + name);
        }
        const size_t n_total = static_cast<size_t>(kNumTurns) * kNumVariants * per_tv_states;
        prob = read_q8_plane(f, n_total);
        ev = read_q8_plane(f, n_total);
        impl_->bytes += 2 * n_total;
    };
    load_q8("mid.q8", kMiddleStates, impl_->mid_prob, impl_->mid_ev);
    load_q8("low.q8", kLowerStates, impl_->low_prob, impl_->low_ev);

    {
        std::ifstream f(dir + sep + "patches.bin", std::ios::binary);
        if (!f) throw std::runtime_error("patches.bin: cannot open");
        uint32_t magic = 0, n8 = 0, n16 = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        f.read(reinterpret_cast<char*>(&n8), 4);
        f.read(reinterpret_cast<char*>(&n16), 4);
        if (!f || magic != kDpmlMagic) throw std::runtime_error("patches.bin: bad header");

        impl_->t1_patch_keys.resize(n8);
        f.read(reinterpret_cast<char*>(impl_->t1_patch_keys.data()), n8 * 4);
        impl_->t1_patch_vals.resize(n8);
        f.read(reinterpret_cast<char*>(impl_->t1_patch_vals.data()), n8 * 1);

        impl_->t4_patch_keys.resize(n16);
        f.read(reinterpret_cast<char*>(impl_->t4_patch_keys.data()), n16 * 4);
        impl_->t4_patch_vals.resize(n16);
        f.read(reinterpret_cast<char*>(impl_->t4_patch_vals.data()), n16 * 2);
        if (!f) throw std::runtime_error("patches.bin: truncated");

        impl_->bytes += n8 * 5 + n16 * 6;
    }

    // Optional variance artifacts: all three or none.
    const std::string t5_path = dir + sep + "t5.dpml";
    if (std::ifstream(t5_path).good()) {
        impl_->t5_layers = read_dpml(t5_path, device, /*kind=*/3, /*n_linear=*/5, &impl_->bytes);
        {
            std::ifstream f(dir + sep + "t5_patches.bin", std::ios::binary);
            if (!f) throw std::runtime_error("t5_patches.bin: cannot open (t5.dpml present)");
            uint32_t magic = 0, n = 0;
            f.read(reinterpret_cast<char*>(&magic), 4);
            f.read(reinterpret_cast<char*>(&n), 4);
            if (!f || magic != kDpmlMagic) throw std::runtime_error("t5_patches.bin: bad header");
            impl_->t5_patch_keys.resize(n);
            impl_->t5_patch_vals.resize(n);
            f.read(reinterpret_cast<char*>(impl_->t5_patch_keys.data()), static_cast<std::streamsize>(n) * 4);
            f.read(reinterpret_cast<char*>(impl_->t5_patch_vals.data()), static_cast<std::streamsize>(n) * 2);
            if (!f) throw std::runtime_error("t5_patches.bin: truncated");
            impl_->bytes += static_cast<size_t>(n) * 6;
        }
        {
            std::ifstream f(dir + sep + "var.q8", std::ios::binary);
            if (!f) throw std::runtime_error("var.q8: cannot open (t5.dpml present)");
            uint32_t magic = 0, mid_states = 0, low_states = 0;
            f.read(reinterpret_cast<char*>(&magic), 4);
            f.read(reinterpret_cast<char*>(&mid_states), 4);
            f.read(reinterpret_cast<char*>(&impl_->mid_sd_scale), 4);
            f.read(reinterpret_cast<char*>(&low_states), 4);
            f.read(reinterpret_cast<char*>(&impl_->low_sd_scale), 4);
            if (!f || magic != kDpmlMagic || static_cast<int>(mid_states) != kMiddleStates ||
                static_cast<int>(low_states) != kLowerStates)
                throw std::runtime_error("var.q8: bad header");
            const size_t n_mid = static_cast<size_t>(kNumTurns) * kNumVariants * kMiddleStates;
            const size_t n_low = static_cast<size_t>(kNumTurns) * kNumVariants * kLowerStates;
            impl_->mid_sd.resize(n_mid);
            impl_->low_sd.resize(n_low);
            f.read(reinterpret_cast<char*>(impl_->mid_sd.data()), static_cast<std::streamsize>(n_mid));
            f.read(reinterpret_cast<char*>(impl_->low_sd.data()), static_cast<std::streamsize>(n_low));
            if (!f) throw std::runtime_error("var.q8: truncated");
            impl_->bytes += n_mid + n_low;
        }
        impl_->has_var = true;
    }
}

bool DistilledDpBackend::supports_variance() const { return impl_->has_var; }

float DistilledDpBackend::upper_var(Variant v, const int8_t Sc[6], int T, int current_sum) const {
    if (!impl_->has_var) return 0.0f;
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int s = std::clamp(current_sum, 0, kT4Out - 1);
    const int sc = encode_upper(Sc);
    const int vi = static_cast<int>(v);
    float sigma = impl_->t5_point(t, vi, sc, s) * kT5SdMax;
    const uint32_t key = ((static_cast<uint32_t>(t) * kNumVariants + vi) * kUpperStates + sc) * kT4Out + s;
    auto it = std::lower_bound(impl_->t5_patch_keys.begin(), impl_->t5_patch_keys.end(), key);
    if (it != impl_->t5_patch_keys.end() && *it == key)
        sigma = impl_->t5_patch_vals[it - impl_->t5_patch_keys.begin()] / 65534.0f * kT5SdMax;
    return sigma * sigma;
}

float DistilledDpBackend::middle_var(Variant v, const int8_t Sc[3], int T) const {
    if (!impl_->has_var) return 0.0f;
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_middle(Sc[0], Sc[1], Sc[2]);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kMiddleStates + sc;
    const float sd = impl_->mid_sd[idx] / 255.0f * impl_->mid_sd_scale;
    return sd * sd;
}

float DistilledDpBackend::lower_var(Variant v, const int8_t Sc[5], int T) const {
    if (!impl_->has_var) return 0.0f;
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_lower(Sc);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kLowerStates + sc;
    const float sd = impl_->low_sd[idx] / 255.0f * impl_->low_sd_scale;
    return sd * sd;
}

DistilledDpBackend::~DistilledDpBackend() = default;

size_t DistilledDpBackend::resident_bytes() const { return impl_->bytes; }

void DistilledDpBackend::set_curve_cache_capacity(size_t capacity) {
    std::lock_guard<std::mutex> lock(impl_->curve_mutex);
    impl_->curve_capacity = capacity;
    impl_->t1_curves.clear();
    impl_->t4_curves.clear();
    impl_->t5_curves.clear();
}

float DistilledDpBackend::upper_prob(Variant v, const int8_t Sc[6], int T, int R) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int r = std::max(std::clamp(R, 0, 100), 1);
    const int sc = encode_upper(Sc);
    const int vi = static_cast<int>(v);

    float pred = impl_->t1_point(t, vi, sc, r);

    const uint32_t key = ((static_cast<uint32_t>(t) * kNumVariants + vi) * kUpperStates + sc)
                            * kT1Out + (r - 1);
    auto it = std::lower_bound(impl_->t1_patch_keys.begin(), impl_->t1_patch_keys.end(), key);
    if (it != impl_->t1_patch_keys.end() && *it == key) {
        pred = impl_->t1_patch_vals[it - impl_->t1_patch_keys.begin()] / 255.0f;
    }
    return pred;
}

float DistilledDpBackend::upper_ev(Variant v, const int8_t Sc[6], int T, int current_sum) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int s = std::clamp(current_sum, 0, 105);
    const int sc = encode_upper(Sc);
    const int vi = static_cast<int>(v);

    const auto [fut_s, mask_s] = impl_->t4_point(t, vi, sc, s);
    float pred = (mask_s > 0.5f)
        ? std::min(kT4ValMax, fut_s * kT4ValMax + static_cast<float>(s))
        : kNegInf;

    const uint32_t key = kBaseT4
        + ((static_cast<uint32_t>(t) * kNumVariants + vi) * kUpperStates + sc) * kT4Out + s;
    auto it = std::lower_bound(impl_->t4_patch_keys.begin(), impl_->t4_patch_keys.end(), key);
    if (it != impl_->t4_patch_keys.end() && *it == key) {
        const uint16_t pv = impl_->t4_patch_vals[it - impl_->t4_patch_keys.begin()];
        pred = (pv == 0xFFFF) ? kNegInf : (static_cast<float>(pv) / 65534.0f * kT4ValMax);
    }
    return pred;
}

float DistilledDpBackend::middle_prob(Variant v, const int8_t Sc[3], int T) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_middle(Sc[0], Sc[1], Sc[2]);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kMiddleStates + sc;
    return q8_prob(impl_->mid_prob[idx]);
}

float DistilledDpBackend::middle_ev(Variant v, const int8_t Sc[3], int T) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_middle(Sc[0], Sc[1], Sc[2]);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kMiddleStates + sc;
    return q8_ev(impl_->mid_ev[idx], kMidEvScale);
}

float DistilledDpBackend::lower_prob(Variant v, const int8_t Sc[5], int T) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_lower(Sc);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kLowerStates + sc;
    return q8_prob(impl_->low_prob[idx]);
}

float DistilledDpBackend::lower_ev(Variant v, const int8_t Sc[5], int T) const {
    const int t = std::clamp(T, 0, kNumTurns - 1);
    const int sc = encode_lower(Sc);
    const size_t idx = (static_cast<size_t>(t) * kNumVariants + static_cast<int>(v)) * kLowerStates + sc;
    return q8_ev(impl_->low_ev[idx], kLowEvScale);
}
