// ===========================================================================
// capacity_probe — is the value net capacity-bound or data-bound?
//
// selfplay10's training loss sat at ~0.486 from step 25k through step 500k
// while the LR backed off three times. Two very different explanations fit
// that curve equally well:
//
//   (a) the 3x256 MLP (~384k params) saturated early and the remaining 95%
//       of the run was spent against its own capacity ceiling, or
//   (b) self-play is non-stationary — the net improved exactly as fast as
//       the opponent did, which is what a HEALTHY ladder also looks like.
//
// Self-play loss cannot separate these, because the target distribution moves
// underneath it. This tool removes that confound: it freezes a replay-buffer
// snapshot into a STATIONARY supervised dataset, holds out a split, and trains
// several widths on byte-identical data with an identical batch sequence. If
// wider nets reach a materially lower held-out loss, capacity binds and buying
// a bigger net is justified. If every width bottoms out together, it does not,
// and a wider ladder would burn its compute for nothing.
//
// Deliberately a separate binary: it shares no state with the training loop and
// writes no checkpoints, so it cannot perturb a run in progress.
//
// Usage:
//   capacity_probe --buffer checkpoints/mlp-256/selfplay10/checkpoint_step_500000.buffer \
//                  --widths 128,256,512,1024 --steps 20000
//
// NOTE ON TENSOR WIDTH: a .buffer holds TrainingSampleT<Traits> records whose
// width is whatever kTensorSize was when it was WRITTEN. selfplay10's buffers
// are 986-wide (V1, pre-Group-G) while this build's kTensorSize is 1010 (V2),
// so ReplayBufferT::load() would misparse them — its record stride comes from
// sizeof(Sample) in the CURRENT build. We therefore parse the file directly and
// recover the stored width from the record stride.
// ===========================================================================

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"

namespace {

// ReplayBufferT's on-disk header: magic, version, capacity, size, write_pos,
// padding — six 4-byte fields (see training/replay_buffer.h).
constexpr int64_t  kHeaderBytes = 24;
constexpr uint32_t kMagic       = 0x52504C42u;  // "RPLB"

int64_t align_up(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Byte stride of `struct { float state[width]; double target; }`.
int64_t record_stride(int64_t width) {
    return align_up(align_up(width * 4, 8) + 8, 8);
}

struct Dataset {
    int                 width = 0;
    int64_t             n     = 0;
    std::vector<float>  states;   // n * width, row-major
    std::vector<double> targets;  // n
};

// -------------------------------------------------------------------------
// Recover the stored tensor width from the record stride.
//
// The stride alone is ambiguous — trailing alignment padding means 985 and 986
// floats both yield a 3952-byte record. We therefore test the tensor widths
// this codebase actually emits and take the one that round-trips, which is
// exact for every buffer the trainer has ever written.
// -------------------------------------------------------------------------
int infer_width(int64_t stride) {
    const int known[] = {
        Yams1v1::kTensorSizeV1, Yams1v1::kTensorSize,
        Yams2v2::kTensorSizeV1, Yams2v2::kTensorSize,
    };
    for (int w : known) {
        if (record_stride(w) == stride) return w;
    }
    return -1;
}

Dataset load_buffer(const std::string& path, int64_t max_samples, int width_override) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("capacity_probe: cannot open " + path);

    f.seekg(0, std::ios::end);
    const int64_t file_bytes = static_cast<int64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    uint32_t magic = 0, version = 0;
    int32_t  capacity = 0, stored = 0, write_pos = 0, pad = 0;
    f.read(reinterpret_cast<char*>(&magic),     4);
    f.read(reinterpret_cast<char*>(&version),   4);
    f.read(reinterpret_cast<char*>(&capacity),  4);
    f.read(reinterpret_cast<char*>(&stored),    4);
    f.read(reinterpret_cast<char*>(&write_pos), 4);
    f.read(reinterpret_cast<char*>(&pad),       4);
    if (!f)             throw std::runtime_error("capacity_probe: short read on header");
    if (magic != kMagic) throw std::runtime_error("capacity_probe: bad magic — not a .buffer file");
    if (stored <= 0)     throw std::runtime_error("capacity_probe: buffer reports zero samples");

    const int64_t stride = (file_bytes - kHeaderBytes) / stored;
    if (stride <= 8) throw std::runtime_error("capacity_probe: implausible record stride");

    int width = width_override > 0 ? width_override : infer_width(stride);
    if (width <= 0) {
        throw std::runtime_error(
            "capacity_probe: cannot infer tensor width from a " +
            std::to_string(stride) + "-byte record; pass --width explicitly");
    }
    if (record_stride(width) != stride) {
        throw std::runtime_error(
            "capacity_probe: width " + std::to_string(width) + " implies a " +
            std::to_string(record_stride(width)) + "-byte record but the file has " +
            std::to_string(stride));
    }

    int64_t n = stored;
    if (max_samples > 0 && max_samples < n) n = max_samples;

    Dataset ds;
    ds.width = width;
    ds.n     = n;
    ds.states.resize(static_cast<size_t>(n) * static_cast<size_t>(width));
    ds.targets.resize(static_cast<size_t>(n));

    // Samples are stored oldest-first in logical order. Read in chunks so a
    // multi-GB buffer doesn't turn into millions of tiny reads.
    const int64_t kChunk = 4096;
    const int64_t target_off = align_up(static_cast<int64_t>(width) * 4, 8);
    std::vector<char> staging(static_cast<size_t>(kChunk * stride));

    for (int64_t base = 0; base < n; base += kChunk) {
        const int64_t count = std::min(kChunk, n - base);
        f.read(staging.data(), count * stride);
        if (!f) throw std::runtime_error("capacity_probe: truncated sample data");
        for (int64_t i = 0; i < count; ++i) {
            const char* rec = staging.data() + i * stride;
            std::memcpy(ds.states.data() + (base + i) * width, rec,
                        static_cast<size_t>(width) * sizeof(float));
            double t = 0.0;
            std::memcpy(&t, rec + target_off, sizeof(double));
            ds.targets[static_cast<size_t>(base + i)] = t;
        }
    }
    return ds;
}

// -------------------------------------------------------------------------
// Held-out loss, computed with the same loss function the trainer uses.
// -------------------------------------------------------------------------
double evaluate(ProYamsNet& model, const Dataset& ds,
                const std::vector<int64_t>& idx, bool use_bce,
                torch::Device device, int chunk) {
    torch::NoGradGuard no_grad;
    const bool was_training = model.is_training();
    model.eval();

    const int width = ds.width;
    std::vector<float>  xs(static_cast<size_t>(chunk) * width);
    std::vector<double> ys(static_cast<size_t>(chunk));

    double total = 0.0;
    int64_t seen = 0;
    for (size_t base = 0; base < idx.size(); base += static_cast<size_t>(chunk)) {
        const int64_t count =
            std::min<int64_t>(chunk, static_cast<int64_t>(idx.size() - base));
        for (int64_t i = 0; i < count; ++i) {
            const int64_t s = idx[base + static_cast<size_t>(i)];
            std::memcpy(xs.data() + i * width, ds.states.data() + s * width,
                        static_cast<size_t>(width) * sizeof(float));
            ys[static_cast<size_t>(i)] = ds.targets[static_cast<size_t>(s)];
        }
        auto x = torch::from_blob(xs.data(), {count, width}, torch::kFloat32)
                     .to(device);
        auto y = torch::from_blob(ys.data(), {count, 1}, torch::kFloat64)
                     .to(torch::kFloat32).to(device);

        torch::Tensor loss;
        if (use_bce) {
            loss = torch::binary_cross_entropy_with_logits(model.forward_logits(x), y);
        } else {
            loss = torch::mse_loss(model.forward(x), y);
        }
        total += loss.item<double>() * static_cast<double>(count);
        seen  += count;
    }

    if (was_training) model.train();
    return seen > 0 ? total / static_cast<double>(seen) : std::nan("");
}

int64_t count_params(const ProYamsNet& model) {
    int64_t total = 0;
    for (const auto& p : model.parameters()) total += p.numel();
    return total;
}

struct Result {
    int     width       = 0;
    int64_t params      = 0;
    double  best_holdout = std::numeric_limits<double>::infinity();
    int     best_step   = 0;
    double  final_train = 0.0;
    double  seconds     = 0.0;
};

struct Options {
    std::string buffer;
    std::string csv;
    std::vector<int> widths{128, 256, 512, 1024};
    int    layers      = 3;
    int    steps       = 20000;
    int    batch       = 8192;
    double lr          = 0.00045;
    double holdout     = 0.10;
    int    eval_every  = 500;
    int    eval_chunk  = 16384;
    int64_t max_samples = 0;      // 0 = all
    int64_t train_cap   = 0;      // 0 = all; caps TRAIN only, holdout unchanged
    int    width_override = 0;
    int    input_width  = 0;      // 0 = full stored width; else use first N cols
    int    focus_lo     = -1;     // --focus-cols A:B — restrict HOLDOUT to rows
    int    focus_hi     = -1;     //   with a nonzero column in [A,B)
    unsigned seed      = 1234;
    bool   random_split = false;  // default: contiguous tail (less outcome leakage)
    std::string arch       = "mlp";
    std::string activation = "sigmoid";
    std::string loss       = "bce";
};

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

void usage() {
    std::cout <<
        "capacity_probe — measure whether the value net is capacity-bound.\n\n"
        "Trains several hidden widths on ONE frozen replay-buffer snapshot with an\n"
        "identical batch sequence, and reports held-out loss per width.\n\n"
        "Required:\n"
        "  --buffer PATH        a .buffer written by the training loop\n\n"
        "Options:\n"
        "  --widths L           comma-separated hidden widths (default 128,256,512,1024)\n"
        "  --layers N           hidden layers (default 3)\n"
        "  --steps N            train steps per width (default 20000)\n"
        "  --batch N            batch size (default 8192)\n"
        "  --lr F               Adam learning rate (default 0.00045)\n"
        "  --holdout F          held-out fraction (default 0.10)\n"
        "  --eval-every N       steps between held-out evals (default 500)\n"
        "  --max-samples N      cap samples loaded, 0 = all (default 0)\n"
        "  --train-cap N        cap TRAIN samples, holdout unchanged (0 = all).\n"
        "                       Sweep this at fixed width to tell 'data-limited'\n"
        "                       apart from 'at the irreducible noise floor'.\n"
        "  --width N            override stored tensor width (default: inferred)\n"
        "  --input-width N      train on only the first N tensor columns. Because\n"
        "                       the layout is append-only, N = an older version's\n"
        "                       size hides every group added after it — run twice\n"
        "                       on one buffer to price a new feature group exactly.\n"
        "  --seed N             RNG seed (default 1234)\n"
        "  --random-split       split at sample level instead of a contiguous tail\n"
        "  --arch S             mlp | resnet (default mlp)\n"
        "  --activation S       sigmoid | tanh (default sigmoid)\n"
        "  --loss S             bce | mse (default bce)\n"
        "  --csv PATH           also write results as CSV\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
            return argv[++i];
        };
        try {
            if      (a == "--buffer")       opt.buffer = next("--buffer");
            else if (a == "--widths")       opt.widths = parse_int_list(next("--widths"));
            else if (a == "--layers")       opt.layers = std::stoi(next("--layers"));
            else if (a == "--steps")        opt.steps = std::stoi(next("--steps"));
            else if (a == "--batch")        opt.batch = std::stoi(next("--batch"));
            else if (a == "--lr")           opt.lr = std::stod(next("--lr"));
            else if (a == "--holdout")      opt.holdout = std::stod(next("--holdout"));
            else if (a == "--eval-every")   opt.eval_every = std::stoi(next("--eval-every"));
            else if (a == "--max-samples")  opt.max_samples = std::stoll(next("--max-samples"));
            else if (a == "--train-cap")    opt.train_cap = std::stoll(next("--train-cap"));
            else if (a == "--width")        opt.width_override = std::stoi(next("--width"));
            else if (a == "--input-width")  opt.input_width = std::stoi(next("--input-width"));
            else if (a == "--focus-cols") {
                const std::string v = next("--focus-cols");
                const size_t c = v.find(':');
                if (c == std::string::npos) throw std::runtime_error("--focus-cols wants A:B");
                opt.focus_lo = std::stoi(v.substr(0, c));
                opt.focus_hi = std::stoi(v.substr(c + 1));
            }
            else if (a == "--seed")         opt.seed = static_cast<unsigned>(std::stoul(next("--seed")));
            else if (a == "--random-split") opt.random_split = true;
            else if (a == "--arch")         opt.arch = next("--arch");
            else if (a == "--activation")   opt.activation = next("--activation");
            else if (a == "--loss")         opt.loss = next("--loss");
            else if (a == "--csv")          opt.csv = next("--csv");
            else if (a == "-h" || a == "--help") { usage(); return 0; }
            else { std::cerr << "unknown argument: " << a << "\n\n"; usage(); return 2; }
        } catch (const std::exception& e) {
            std::cerr << "capacity_probe: " << e.what() << "\n";
            return 2;
        }
    }

    if (opt.buffer.empty()) { usage(); return 2; }
    if (opt.widths.empty()) { std::cerr << "capacity_probe: --widths is empty\n"; return 2; }
    if (opt.holdout <= 0.0 || opt.holdout >= 1.0) {
        std::cerr << "capacity_probe: --holdout must be in (0,1)\n";
        return 2;
    }

    Dataset ds;
    try {
        std::cout << "Loading " << opt.buffer << " ...\n" << std::flush;
        const auto t0 = std::chrono::steady_clock::now();
        ds = load_buffer(opt.buffer, opt.max_samples, opt.width_override);
        const double secs = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "  " << ds.n << " samples x " << ds.width << " floats"
                  << "  (" << std::fixed << std::setprecision(1) << secs << "s, "
                  << std::setprecision(2)
                  << (static_cast<double>(ds.states.size()) * 4.0 / 1e9) << " GB)\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }

    // --focus-cols: mark rows where the named column range carries any signal.
    // Computed BEFORE --input-width truncation, since the whole point is to
    // find rows the new group fires on and then evaluate an arm that cannot
    // see that group. A sparse feature can be genuinely informative where it
    // applies and still vanish into a global average; this separates the two.
    std::vector<char> focus;
    if (opt.focus_lo >= 0) {
        if (opt.focus_hi > ds.width || opt.focus_lo >= opt.focus_hi) {
            std::cerr << "capacity_probe: --focus-cols out of range for width "
                      << ds.width << "\n";
            return 1;
        }
        focus.assign(static_cast<size_t>(ds.n), 0);
        int64_t hits = 0;
        for (int64_t i = 0; i < ds.n; ++i) {
            const float* row = ds.states.data() + i * ds.width;
            for (int j = opt.focus_lo; j < opt.focus_hi; ++j) {
                if (row[j] != 0.0f) { focus[static_cast<size_t>(i)] = 1; ++hits; break; }
            }
        }
        std::cout << "  focus cols [" << opt.focus_lo << "," << opt.focus_hi
                  << ") active on " << hits << " / " << ds.n << " rows ("
                  << std::fixed << std::setprecision(2)
                  << (100.0 * static_cast<double>(hits) / static_cast<double>(ds.n))
                  << "%)\n";
        if (hits == 0) {
            std::cerr << "capacity_probe: focus range is all zeros — nothing to measure\n";
            return 1;
        }
    }

    // --input-width: compact to the first N columns in place. The tensor layout
    // is append-only, so the first tensor_size_for_version(v) columns ARE the
    // V_v tensor, byte for byte. Truncating here therefore reproduces exactly
    // what a model trained at that older version would have seen — on these
    // same states, with these same targets.
    if (opt.input_width > 0 && opt.input_width < ds.width) {
        const int nw = opt.input_width;
        for (int64_t i = 0; i < ds.n; ++i) {
            std::memmove(ds.states.data() + i * nw,
                         ds.states.data() + i * ds.width,
                         static_cast<size_t>(nw) * sizeof(float));
        }
        ds.states.resize(static_cast<size_t>(ds.n) * static_cast<size_t>(nw));
        ds.states.shrink_to_fit();
        std::cout << "  input width restricted to first " << nw
                  << " of " << ds.width << " columns\n";
        ds.width = nw;
    } else if (opt.input_width > ds.width) {
        std::cerr << "capacity_probe: --input-width " << opt.input_width
                  << " exceeds stored width " << ds.width << "\n";
        return 1;
    }

    // Target sanity — BCE needs targets in [0,1]; a tanh/margin buffer would
    // silently produce garbage losses otherwise.
    {
        double lo = ds.targets.empty() ? 0.0 : ds.targets[0];
        double hi = lo, sum = 0.0;
        for (double t : ds.targets) { lo = std::min(lo, t); hi = std::max(hi, t); sum += t; }
        std::cout << "  target range [" << std::setprecision(4) << lo << ", " << hi
                  << "]  mean " << (sum / static_cast<double>(ds.n)) << "\n";
        if (opt.loss == "bce" && (lo < 0.0 || hi > 1.0)) {
            std::cerr << "capacity_probe: targets outside [0,1] but --loss bce; "
                         "this buffer looks like a margin run — use --loss mse "
                         "--activation tanh\n";
            return 1;
        }
    }

    // ---- split -----------------------------------------------------------
    // Default is a contiguous tail rather than a random split. Every sample
    // from one game carries that game's SAME outcome as its target, so a
    // sample-level shuffle puts a held-out position's own game-mates in train
    // and leaks the label. A contiguous tail keeps whole games together and is
    // the more honest generalisation estimate; --random-split is offered for
    // comparison (it will read optimistically).
    std::vector<int64_t> train_idx, hold_idx;
    {
        const int64_t n_hold = std::max<int64_t>(
            1, static_cast<int64_t>(static_cast<double>(ds.n) * opt.holdout));
        std::vector<int64_t> all(static_cast<size_t>(ds.n));
        std::iota(all.begin(), all.end(), 0);
        if (opt.random_split) {
            std::mt19937_64 rng(opt.seed);
            std::shuffle(all.begin(), all.end(), rng);
        }
        hold_idx.assign(all.end() - n_hold, all.end());
        train_idx.assign(all.begin(), all.end() - n_hold);

        // --train-cap shrinks the TRAIN set while leaving the holdout identical,
        // so held-out loss stays comparable across dataset sizes. Sweeping it at
        // fixed width separates "not enough data to exploit capacity" from "at
        // the irreducible noise floor" — with a frozen buffer every width can
        // overfit early and bottom out together for reasons that have nothing to
        // do with capacity. Subsample uniformly rather than truncating so the
        // smaller set still spans the whole buffer.
        if (opt.train_cap > 0 && opt.train_cap < static_cast<int64_t>(train_idx.size())) {
            std::mt19937_64 rng(opt.seed ^ 0x5eedu);
            std::shuffle(train_idx.begin(), train_idx.end(), rng);
            train_idx.resize(static_cast<size_t>(opt.train_cap));
        }
    }
    // Training still uses every row — only the measurement narrows, so both
    // arms see identical data and differ solely in what the tensor exposes.
    if (!focus.empty()) {
        std::vector<int64_t> kept;
        kept.reserve(hold_idx.size());
        for (int64_t i : hold_idx) if (focus[static_cast<size_t>(i)]) kept.push_back(i);
        if (kept.empty()) {
            std::cerr << "capacity_probe: no held-out row is focus-active\n";
            return 1;
        }
        std::cout << "  holdout narrowed to " << kept.size() << " focus-active rows\n";
        hold_idx.swap(kept);
    }

    std::cout << "  train " << train_idx.size()
              << "  holdout " << hold_idx.size()
              << (opt.random_split ? "  (random split)" : "  (contiguous tail)")
              << "\n\n";

    const bool use_bce = (opt.loss != "mse");
    const torch::Device device = get_device();
    std::cout.unsetf(std::ios::floatfield);   // undo the fixed/precision above
    std::cout << std::setprecision(6);
    std::cout << "Device: " << (device.is_cuda() ? "CUDA" : "CPU")
              << " | arch " << opt.arch << " | " << opt.layers << " layers"
              << " | batch " << opt.batch << " | lr " << opt.lr
              << " | " << opt.steps << " steps/width\n\n";

    std::vector<Result> results;
    std::vector<float>  xs(static_cast<size_t>(opt.batch) * ds.width);
    std::vector<double> ys(static_cast<size_t>(opt.batch));

    for (int width : opt.widths) {
        ModelConfig mc;
        mc.game_variant     = (ds.width == Yams2v2::kTensorSizeV1 ||
                               ds.width == Yams2v2::kTensorSize)
                              ? kGameVariant2v2 : kGameVariant1v1;
        mc.tensor_version   = (ds.width == Yams1v1::kTensorSizeV1 ||
                               ds.width == Yams2v2::kTensorSizeV1) ? 1 : 2;
        mc.input_size       = ds.width;
        mc.hidden_layers    = opt.layers;
        mc.hidden_width     = width;
        mc.learning_rate    = opt.lr;
        mc.output_activation = opt.activation;
        mc.loss_function    = opt.loss;
        mc.architecture     = opt.arch;

        ModelTrainer trainer(mc, device);
        Result r;
        r.width  = width;
        r.params = count_params(trainer.model());

        std::cout << "width " << std::setw(5) << width
                  << "  (" << r.params << " params)\n";

        // Reseeded per width so every model sees a byte-identical batch
        // sequence — the comparison is capacity, not luck of the draw.
        std::mt19937_64 rng(opt.seed);
        std::uniform_int_distribution<int64_t> pick(
            0, static_cast<int64_t>(train_idx.size()) - 1);

        const auto t0 = std::chrono::steady_clock::now();
        double last_train = std::nan("");
        for (int step = 1; step <= opt.steps; ++step) {
            for (int i = 0; i < opt.batch; ++i) {
                const int64_t s = train_idx[static_cast<size_t>(pick(rng))];
                std::memcpy(xs.data() + static_cast<size_t>(i) * ds.width,
                            ds.states.data() + s * ds.width,
                            static_cast<size_t>(ds.width) * sizeof(float));
                ys[static_cast<size_t>(i)] = ds.targets[static_cast<size_t>(s)];
            }
            const double l = trainer.train_step(xs.data(), ys.data(), opt.batch);
            if (!std::isnan(l)) last_train = l;

            if (step % opt.eval_every == 0 || step == opt.steps) {
                trainer.wait_until_step_complete();
                const double h = evaluate(trainer.model_mut(), ds, hold_idx,
                                          use_bce, device, opt.eval_chunk);
                const bool improved = (h < r.best_holdout);
                if (improved) { r.best_holdout = h; r.best_step = step; }
                std::cout << "    step " << std::setw(7) << step
                          << "   train " << std::fixed << std::setprecision(6) << last_train
                          << "   holdout " << std::setprecision(6) << h
                          << (improved ? "  *" : "")
                          << "\n" << std::flush;
            }
        }
        r.final_train = last_train;
        r.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        results.push_back(r);
        std::cout << "\n";
    }

    // ---- summary ---------------------------------------------------------
    std::cout << "=== capacity probe: held-out " << (use_bce ? "BCE" : "MSE") << " ===\n";
    std::cout << std::left << std::setw(8) << "width"
              << std::setw(14) << "params"
              << std::setw(14) << "best"
              << std::setw(10) << "@step"
              << std::setw(12) << "vs prev"
              << "time\n";
    double prev = std::numeric_limits<double>::quiet_NaN();
    for (const auto& r : results) {
        std::ostringstream best;
        best << std::fixed << std::setprecision(6) << r.best_holdout;

        std::ostringstream delta;
        if (std::isnan(prev)) delta << "-";
        else delta << std::showpos << std::fixed << std::setprecision(5)
                   << (r.best_holdout - prev);

        std::ostringstream secs;
        secs << std::fixed << std::setprecision(0) << r.seconds << "s";

        std::cout << std::left << std::setw(8) << r.width
                  << std::setw(14) << r.params
                  << std::setw(14) << best.str()
                  << std::setw(10) << r.best_step
                  << std::setw(12) << delta.str()
                  << secs.str() << "\n";
        prev = r.best_holdout;
    }
    std::cout << "\nIf held-out loss keeps dropping as width grows, capacity binds and a\n"
                 "wider net is worth buying. If the widths bottom out together, it does\n"
                 "not — and a wider self-play ladder would spend its compute for nothing.\n";

    if (!opt.csv.empty()) {
        std::ofstream out(opt.csv);
        if (!out) {
            std::cerr << "capacity_probe: cannot write " << opt.csv << "\n";
            return 1;
        }
        out << "width,params,best_holdout,best_step,final_train,seconds\n";
        for (const auto& r : results) {
            out << r.width << "," << r.params << ","
                << std::fixed << std::setprecision(6) << r.best_holdout << ","
                << r.best_step << "," << r.final_train << ","
                << std::setprecision(1) << r.seconds << "\n";
        }
        std::cout << "\nWrote " << opt.csv << "\n";
    }
    return 0;
}
