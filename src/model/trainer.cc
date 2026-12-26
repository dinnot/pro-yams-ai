#include "model/trainer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <vector>
#include <iostream>
#include <fstream>

#ifdef PRO_YAMS_CUDA_STREAMS
#include <c10/cuda/CUDAGuard.h>
#endif

#include "engine/tensor.h"  // kTensorSize

// ---------------------------------------------------------------------------
// ModelTrainer
// ---------------------------------------------------------------------------

ModelTrainer::ModelTrainer(const ModelConfig& config, torch::Device device)
    : device_(device), config_(config) {
    if ((config.loss_function == "margin_ce") != (config.architecture == "margin_distribution"))
        throw std::invalid_argument("margin_ce and margin_distribution must be used together");
    if (config.unclipped_regression_targets &&
        ((config.loss_function != "mse" && config.loss_function != "bce") ||
         config.output_activation != "sigmoid"))
        throw std::invalid_argument("unclipped returns require a sigmoid model with MSE or BCE");
    if (!std::isfinite(config.auxiliary_duel_weight) || config.auxiliary_duel_weight < 0 ||
        (config.auxiliary_duel_weight > 0 && (config.game_variant != kGameVariant1v1 ||
          config.output_activation != "sigmoid" || config.loss_function != "bce")))
        throw std::invalid_argument("auxiliary duel loss requires finite nonnegative weight and 1v1 sigmoid/BCE");
    model_ = std::make_shared<ProYamsNet>(config);
    initialize_weights(*model_);
    model_->to(device_);
    model_->train();

    auto parameters = model_->parameters();
    if (config.auxiliary_duel_weight > 0) {
        auxiliary_duel_head_ = torch::nn::Linear(config.hidden_width, 6);
        torch::nn::init::zeros_(auxiliary_duel_head_->weight);
        torch::nn::init::zeros_(auxiliary_duel_head_->bias);
        auxiliary_duel_head_->to(device_);
        for (const auto& parameter : auxiliary_duel_head_->parameters()) parameters.push_back(parameter);
    }
    optimizer_ = std::make_unique<torch::optim::Adam>(
        parameters,
        torch::optim::AdamOptions(config.learning_rate)
    );
    learning_rate_ = config.learning_rate;

#ifdef PRO_YAMS_CUDA_STREAMS
    if (device_.is_cuda()) {
        train_stream_ = c10::cuda::getStreamFromPool(
            /*isHighPriority=*/true, device_.index());
    }
#endif
}

double ModelTrainer::train_step(const float* states, const double* targets,
                                  int batch_size, const float* auxiliary_duel_targets) {
    assert(batch_size > 0);
    if (config_.auxiliary_duel_weight > 0 && !auxiliary_duel_targets)
        throw std::invalid_argument("missing terminal column targets for auxiliary training");
    if (config_.auxiliary_duel_weight > 0)
        for (int i = 0; i < batch_size*6; ++i)
            if (!std::isfinite(auxiliary_duel_targets[i]) || auxiliary_duel_targets[i] < -1 || auxiliary_duel_targets[i] > 1)
                throw std::invalid_argument("auxiliary column target must be finite and in [-1,1]");
    model_->train();

#ifdef PRO_YAMS_CUDA_STREAMS
    std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
    if (train_stream_.has_value()) {
        stream_guard.emplace(*train_stream_);
    }
#endif

    // ---- Step 1: materialise the PREVIOUS step's loss. -------------------
    // .item() issues a D2H copy on train_stream_ and then synchronises the
    // stream — by the time it returns, every op submitted by the previous
    // train_step (H2D, forward, backward, optimizer.step) is complete. So
    // the pinned buffer below is safe to overwrite, and any model state we
    // touched has been committed.
    if (has_pending_loss_) {
        last_finalized_loss_ = pending_loss_tensor_.item<double>();
        pending_loss_tensor_ = torch::Tensor();
        has_pending_loss_    = false;
    }

    // Stage input + target tensors in PINNED CPU memory so the subsequent
    // .to(device, non_blocking=true) transfers can overlap with the next
    // train step's CPU work (and with the queued GPU compute that depends
    // on them). Buffers are allocated lazily and grown if a larger batch
    // arrives. Without pinning, .to(device) is implicitly synchronous and
    // every train step blocks ~5-10ms on the CPU→GPU transfer for big
    // batches (16K × 2126 floats ≈ 139 MB).
    if (batch_size > pinned_capacity_) {
        pinned_state_buffer_ = torch::empty(
            {batch_size, config_.input_size},
            torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(device_.is_cuda()));
        pinned_target_buffer_ = torch::empty(
            {batch_size, 1},
            torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(device_.is_cuda()));
        if (config_.auxiliary_duel_weight > 0)
            pinned_auxiliary_buffer_ = torch::empty({batch_size, 6},
                torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(device_.is_cuda()));
        pinned_capacity_ = batch_size;
    }
    auto state_view  = pinned_state_buffer_.narrow(0, 0, batch_size);
    auto target_view = pinned_target_buffer_.narrow(0, 0, batch_size);

    std::memcpy(state_view.data_ptr<float>(), states,
                static_cast<size_t>(batch_size) * config_.input_size * sizeof(float));

    const bool use_tanh = (config_.output_activation != "sigmoid");
    {
        float* tptr = target_view.data_ptr<float>();
        for (int i = 0; i < batch_size; ++i) {
            float val = static_cast<float>(targets[i]);
            if (config_.unclipped_regression_targets || config_.loss_function == "margin_ce") {
                if (!std::isfinite(val))
                    throw std::invalid_argument("nonfinite corrected regression target");
                tptr[i] = val;
                continue;
            }
            if (std::isnan(val)) val = use_tanh ? 0.0f : 0.5f;
            tptr[i] = use_tanh ? std::max(-1.0f, std::min(1.0f, val))
                               : std::max( 0.0f, std::min(1.0f, val));
        }
    }

    auto state_tensor  = state_view.to(device_,  /*non_blocking=*/true);
    auto target_tensor = target_view.to(device_, /*non_blocking=*/true);

    // Forward pass + loss.
    // For BCE we route through forward_logits so the loss can use the
    // numerically-stable binary_cross_entropy_with_logits, which folds the
    // sigmoid into a log-sum-exp and stops gradient blow-up when the
    // sigmoid saturates near 0 or 1. The debug block below still wants
    // post-sigmoid probabilities, so we recompute them on the fly when
    // we took the logits path.
    const bool use_bce = (config_.loss_function != "mse");
    torch::Tensor prediction;
    torch::Tensor loss;
    if (config_.loss_function == "margin_ce") {
        loss = model_->margin_distribution_loss(model_->forward_margin_logits(state_tensor),target_tensor);
        if (config_.debug_mode && training_step_ % 1000 == 0)
            prediction = model_->forward(state_tensor);
    } else if (config_.auxiliary_duel_weight > 0) {
        auto auxiliary_view = pinned_auxiliary_buffer_.narrow(0, 0, batch_size);
        std::memcpy(auxiliary_view.data_ptr<float>(), auxiliary_duel_targets,
                    static_cast<size_t>(batch_size)*6*sizeof(float));
        auto auxiliary_tensor = auxiliary_view.to(device_, /*non_blocking=*/true);
        auto features = model_->forward_features(state_tensor);
        auto logits = model_->logits_from_features(features);
        prediction = torch::sigmoid(logits);
        const auto auxiliary_prediction = torch::tanh(auxiliary_duel_head_->forward(features));
        loss = torch::binary_cross_entropy_with_logits(logits, target_tensor)
            + config_.auxiliary_duel_weight*torch::mse_loss(auxiliary_prediction, auxiliary_tensor);
    } else if (use_bce) {
        auto logits = model_->forward_logits(state_tensor);
        loss = torch::binary_cross_entropy_with_logits(logits, target_tensor);
        if (config_.debug_mode && training_step_ % 1000 == 0) {
            prediction = torch::sigmoid(logits);
        }
    } else {
        prediction = model_->forward(state_tensor);
        loss = torch::mse_loss(prediction, target_tensor);
    }

    if (config_.debug_mode && training_step_ % 1000 == 0) {
        auto pred_cpu = prediction.to(torch::kCPU);
        auto targ_cpu = target_tensor.to(torch::kCPU);
        
        double sum_win = 0.0, sum_loss = 0.0;
        int count_win = 0, count_loss = 0;
        
        const float* p_ptr = pred_cpu.data_ptr<float>();
        const float* t_ptr = targ_cpu.data_ptr<float>();
        
        const float win_threshold = use_tanh ? 0.0f : 0.5f;
        for (int i = 0; i < batch_size; ++i) {
            if (p_ptr[i] > win_threshold) { sum_win += p_ptr[i]; count_win++; }
            else                          { sum_loss += p_ptr[i]; count_loss++; }
        }

        double avg_win = count_win > 0 ? sum_win / count_win : 0.0;
        double avg_loss = count_loss > 0 ? sum_loss / count_loss : 0.0;

        std::stringstream ss;
        ss << "\n--- Debug Batch @ Step " << training_step_ << " ---\n"
           << config_.loss_function << " Loss: " << loss.item<double>() << "\n"
           << "Avg Pred (Win):  " << avg_win << " (" << count_win << " samples)\n"
           << "Avg Pred (Loss): " << avg_loss << " (" << count_loss << " samples)\n";

        if (!config_.debug_log_path.empty()) {
            std::ofstream f(config_.debug_log_path, std::ios::app);
            if (f.is_open()) f << ss.str();
        } else {
            std::cout << ss.str();
        }
    }

    // Backward + update
    optimizer_->zero_grad();
    loss.backward();
    optimizer_->step();

    ++training_step_;

    // Defer the .item() — store the loss tensor and let the next train_step
    // (or wait_until_step_complete) materialise it. Detach so we don't hold
    // the autograd graph alive across calls.
    pending_loss_tensor_ = loss.detach();
    has_pending_loss_    = true;

    return last_finalized_loss_;
}

void ModelTrainer::set_learning_rate(double lr) {
    for (auto& group : optimizer_->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(group.options()).lr(lr);
    }
    learning_rate_ = lr;
}

double ModelTrainer::wait_until_step_complete() {
    if (has_pending_loss_) {
#ifdef PRO_YAMS_CUDA_STREAMS
        std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
        if (train_stream_.has_value()) {
            stream_guard.emplace(*train_stream_);
        }
#endif
        last_finalized_loss_ = pending_loss_tensor_.item<double>();
        pending_loss_tensor_ = torch::Tensor();
        has_pending_loss_    = false;
    }
    return last_finalized_loss_;
}

std::shared_ptr<ProYamsNet> ModelTrainer::clone_for_inference(
    torch::Device device) {
    // The clone reads model parameters, which the deferred optimizer.step()
    // from the most recent train_step may still be writing to. Sync first.
    wait_until_step_complete();
    return clone_model(*model_, device);
}

void ModelTrainer::update_ema(double decay) {
#ifdef PRO_YAMS_CUDA_STREAMS
    std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
    if (train_stream_.has_value()) stream_guard.emplace(*train_stream_);
#endif
    torch::NoGradGuard no_grad;
    auto params = model_->parameters();
    if (ema_params_.empty()) {
        for (const auto& p : params) ema_params_.push_back(p.detach().clone());
        return;
    }
    for (size_t i = 0; i < params.size(); ++i)
        ema_params_[i].mul_(decay).add_(params[i].detach(), 1.0 - decay);
}

// EMA reads/writes happen outside the training stream; a full device sync on
// both sides keeps them ordered with queued train steps. Called rarely.
static void sync_device(const torch::Device& device) {
    if (device.is_cuda()) torch::cuda::synchronize();
}

std::shared_ptr<ProYamsNet> ModelTrainer::clone_ema_for_inference(torch::Device device) {
    wait_until_step_complete();
    sync_device(device_);
    auto clone = clone_model(*model_, device);
    torch::NoGradGuard no_grad;
    auto dst = clone->parameters();
    for (size_t i = 0; i < dst.size(); ++i) dst[i].copy_(ema_params_[i].to(device));
    sync_device(device);
    return clone;
}

void ModelTrainer::save_ema_checkpoint(const std::string& path, int training_step,
                                       double temperature, double epsilon) {
    wait_until_step_complete();
    sync_device(device_);
    std::vector<torch::Tensor> live;
    {
        torch::NoGradGuard no_grad;
        auto params = model_->parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            live.push_back(params[i].detach().clone());
            params[i].copy_(ema_params_[i]);
        }
    }
    save_checkpoint(path, training_step, temperature, epsilon);
    {
        torch::NoGradGuard no_grad;
        auto params = model_->parameters();
        for (size_t i = 0; i < params.size(); ++i) params[i].copy_(live[i]);
    }
    sync_device(device_);
}

void ModelTrainer::save_checkpoint(const std::string& path,
                                    int training_step,
                                    double temperature,
                                    double epsilon) {
    // Drain any in-flight train step so the serialised parameters + optimizer
    // state reflect the most recent update (and not a half-applied step).
    wait_until_step_complete();

    // --- Save model weights + metadata ---
    torch::serialize::OutputArchive model_archive;
    model_->save(model_archive);

    // Metadata tensors
    model_archive.write("training_step",
                         torch::tensor(static_cast<int64_t>(training_step)));
    model_archive.write("temperature",
                         torch::tensor(temperature));
    model_archive.write("epsilon",
                         torch::tensor(epsilon));
    model_archive.write("hidden_layers",
                         torch::tensor(static_cast<int64_t>(config_.hidden_layers)));
    model_archive.write("hidden_width",
                         torch::tensor(static_cast<int64_t>(config_.hidden_width)));
    model_archive.write("input_size",
                         torch::tensor(static_cast<int64_t>(config_.input_size)));
    // game_variant: 1 = Yams1v1, 2 = Yams2v2. Pinned so 1v1 weights cannot be
    // silently loaded into a 2v2 process.
    model_archive.write("game_variant",
                         torch::tensor(static_cast<int64_t>(config_.game_variant)));
    // tensor_version: which append-only tensor layout this model consumes.
    // Absent in pre-Group-G checkpoints → readers default to 1.
    model_archive.write("tensor_version",
                         torch::tensor(static_cast<int64_t>(config_.tensor_version)));
    model_archive.write("unclipped_regression_targets",
                         torch::tensor(static_cast<int64_t>(config_.unclipped_regression_targets)));
    model_archive.write("auxiliary_duel_weight", torch::tensor(config_.auxiliary_duel_weight, torch::kFloat64));
    model_archive.write("margin_distribution_targets", torch::tensor(static_cast<int64_t>(config_.loss_function == "margin_ce")));
    {
        const auto& arch = config_.architecture;
        auto t = torch::from_blob(const_cast<char*>(arch.data()),
                                   {static_cast<long>(arch.size())},
                                   torch::kUInt8).clone();
        model_archive.write("architecture", t);
    }
    {
        const auto& act = config_.output_activation;
        auto t = torch::from_blob(const_cast<char*>(act.data()),
                                   {static_cast<long>(act.size())},
                                   torch::kUInt8).clone();
        model_archive.write("output_activation", t);
    }

    model_archive.save_to(path + ".model");

    // --- Save optimizer state separately ---
    torch::save(*optimizer_, path + ".optimizer");
    if (config_.auxiliary_duel_weight > 0) {
        torch::serialize::OutputArchive auxiliary_archive;
        auxiliary_duel_head_->save(auxiliary_archive);
        auxiliary_archive.save_to(path + ".auxiliary");
    }

    training_step_ = training_step;
}

// ---------------------------------------------------------------------------
// load_model_weights_from_archive — shared helper used by load_checkpoint and
// load_weights.  Tries current-format first, falls back to legacy MLP format
// (pre-hidden_blocks refactor: hidden_0, hidden_1, … → hidden_blocks.0, …).
// ---------------------------------------------------------------------------
static void check_experimental_architecture(torch::serialize::InputArchive& archive,
                                               const std::string& runtime) {
    std::string stored="mlp";
    try {
        torch::Tensor t; archive.read("architecture",t);
        stored=std::string(reinterpret_cast<const char*>(t.data_ptr()),t.numel());
    } catch (const c10::Error&) { /* Legacy MLP checkpoints have no tag. */ }
    if (stored != runtime && (stored == "column_residual" || runtime == "column_residual" ||
                             stored == "margin_distribution" || runtime == "margin_distribution"))
        throw std::runtime_error("experimental architecture mismatch; explicit checkpoint migration is required");
}

static void load_model_weights_from_archive(torch::serialize::InputArchive& archive,
                                             ProYamsNet& model,
                                             const std::string& path,
                                             int ckpt_hidden_layers) {
    bool loaded = false;
    try {
        model.load(archive);
        loaded = true;
    } catch (const c10::Error& first_err) {
        // Reload a fresh archive — the original may be partially consumed.
        // CPU on read for the same device-portability reason as load_weights.
        torch::serialize::InputArchive legacy;
        legacy.load_from(path + ".model", torch::kCPU);
        try {
            torch::NoGradGuard no_grad;
            auto params = model.named_parameters();

            torch::serialize::InputArchive out_a;
            legacy.read("output", out_a);
            torch::Tensor w, b;
            out_a.read("weight", w); out_a.read("bias", b);
            params["output.weight"].data().copy_(w);
            params["output.bias"].data().copy_(b);

            for (int i = 0; i < ckpt_hidden_layers; ++i) {
                torch::serialize::InputArchive ha;
                legacy.read("hidden_" + std::to_string(i), ha);
                torch::Tensor hw, hb;
                ha.read("weight", hw); ha.read("bias", hb);
                std::string key = "hidden_blocks." + std::to_string(i * 2);
                params[key + ".weight"].data().copy_(hw);
                params[key + ".bias"].data().copy_(hb);
            }
            loaded = true;
            std::cerr << "Note: loaded checkpoint using legacy MLP format migration.\n";
        } catch (const std::exception& leg_err) {
            std::cerr << "Legacy load also failed: " << leg_err.what() << "\n";
            throw first_err;
        }
    }
    (void)loaded;
}

void ModelTrainer::load_checkpoint(const std::string& path,
                                    int& training_step,
                                    double& temperature,
                                    double& epsilon,
                                    bool strict_optimizer) {
    // Discard any pending step (its loss is meaningless once we overwrite
    // the weights anyway, and we don't want a future train_step to try to
    // .item() on a tensor whose stream has been blown away).
    wait_until_step_complete();

    // --- Load model weights + metadata ---
    torch::serialize::InputArchive model_archive;
    model_archive.load_from(path + ".model");
    check_experimental_architecture(model_archive,config_.architecture);

    // Read metadata with fallback defaults (old checkpoints may lack some keys).
    auto read_int64 = [&](const std::string& key, int64_t def) -> int64_t {
        try { torch::Tensor t; model_archive.read(key, t); return t.item<int64_t>(); }
        catch (...) { return def; }
    };
    auto read_dbl = [&](const std::string& key, double def) -> double {
        try { torch::Tensor t; model_archive.read(key, t); return t.item<double>(); }
        catch (...) { return def; }
    };

    training_step = static_cast<int>(read_int64("training_step", 0));
    temperature   = read_dbl("temperature", 1.0);
    epsilon       = read_dbl("epsilon", 0.0);
    int ckpt_hidden_layers = static_cast<int>(read_int64("hidden_layers", config_.hidden_layers));
    int ckpt_hidden_width  = static_cast<int>(read_int64("hidden_width",  config_.hidden_width));
    int ckpt_game_variant  = static_cast<int>(read_int64("game_variant",  kGameVariant1v1));
    int ckpt_tensor_version = static_cast<int>(read_int64("tensor_version", 1));
    const bool ckpt_unclipped = read_int64("unclipped_regression_targets", 0) != 0;
    if ((read_int64("margin_distribution_targets",0) != 0) != (config_.loss_function == "margin_ce"))
        throw std::runtime_error("checkpoint distributional target scheme differs from runtime");
    if (read_dbl("auxiliary_duel_weight", 0.0) != config_.auxiliary_duel_weight)
        throw std::runtime_error("checkpoint auxiliary training scheme differs; use weights-only initialization");
    if (ckpt_unclipped != config_.unclipped_regression_targets)
        throw std::runtime_error("checkpoint target scheme differs from runtime; use weights-only initialization for a new recipe");

    // Fail fast on game-variant mismatch — a 1v1 checkpoint silently loaded
    // into a 2v2 process (or vice versa) would crash on the first forward pass
    // with a cryptic shape error. Refuse the load instead.
    if (ckpt_game_variant != config_.game_variant) {
        throw std::runtime_error(
            "Checkpoint game_variant (" + std::to_string(ckpt_game_variant) +
            ") does not match runtime game_variant (" +
            std::to_string(config_.game_variant) +
            "). 1=Yams1v1, 2=Yams2v2.");
    }
    // Same for the tensor layout version: resuming training requires the model
    // to consume the same features it was trained on. (Append-only versions also
    // differ in input_size, so the weight load would fail anyway — this just
    // produces a clearer error.)
    if (ckpt_tensor_version != config_.tensor_version) {
        throw std::runtime_error(
            "Checkpoint tensor_version (" + std::to_string(ckpt_tensor_version) +
            ") does not match runtime tensor_version (" +
            std::to_string(config_.tensor_version) + ").");
    }

    if (ckpt_hidden_layers != config_.hidden_layers || ckpt_hidden_width != config_.hidden_width) {
        std::cerr << "Warning: checkpoint architecture (" << ckpt_hidden_layers
                  << "x" << ckpt_hidden_width << ") differs from model config ("
                  << config_.hidden_layers << "x" << config_.hidden_width
                  << ") — load may fail.\n";
    }

    load_model_weights_from_archive(model_archive, *model_, path, ckpt_hidden_layers);
    model_->to(device_);
    if (config_.auxiliary_duel_weight > 0) {
        torch::serialize::InputArchive auxiliary_archive;
        auxiliary_archive.load_from(path + ".auxiliary", device_);
        auxiliary_duel_head_->load(auxiliary_archive);
    }

    // --- Load optimizer state (best-effort; skip if incompatible) ---
    try {
        torch::load(*optimizer_, path + ".optimizer");
        // The serialised optimizer may carry a learning rate that drifted from
        // config.learning_rate (e.g. after LR back-off). Resync the tracked
        // value so learning_rate() / set_learning_rate() stay consistent.
        if (!optimizer_->param_groups().empty()) {
            learning_rate_ = static_cast<torch::optim::AdamOptions&>(
                optimizer_->param_groups().front().options()).lr();
        }
    } catch (const std::exception& e) {
        if (strict_optimizer) {
            throw std::runtime_error(
                "could not restore required optimizer state from '" + path +
                ".optimizer': " + e.what());
        }
        std::cerr << "Warning: could not load optimizer state (" << e.what()
                  << ") — optimizer will start fresh.\n";
    }

    training_step_ = training_step;
}

// ---------------------------------------------------------------------------
// widen_input_layer — copy `src` into `dst` when dst's input layer is WIDER.
//
// The tensor layout is append-only: a newer version keeps every older feature
// at its original offset and appends new groups at the end. So the checkpoint's
// features occupy dst's leading input columns, and zeroing the remainder makes
// the widened network compute EXACTLY the old one — the new inputs contribute
// w·x = 0. That makes this a lossless warm start rather than an approximation:
// a run resumed this way begins at precisely the old checkpoint's strength and
// can only move as the new features earn their weights.
//
// Zero-init is safe here (it does not trap the new columns at zero the way a
// zero-initialised full layer would): the gradient w.r.t. those weights is
// dL/dy · x, which is non-zero as soon as the new features are, and everything
// downstream is already trained and asymmetric.
//
// Every other parameter must match exactly — anything else is a genuine
// mismatch, not a version bump, and throws.
// ---------------------------------------------------------------------------
static void widen_input_layer(ProYamsNet& src, ProYamsNet& dst) {
    torch::NoGradGuard no_grad;
    auto dst_params = dst.named_parameters();
    for (const auto& item : src.named_parameters()) {
        const std::string& name = item.key();
        torch::Tensor s = item.value();
        torch::Tensor* d = dst_params.find(name);
        if (d == nullptr) {
            throw std::runtime_error("widen_input_layer: checkpoint parameter '" +
                                     name + "' has no counterpart in the model");
        }
        if (s.sizes() == d->sizes()) {
            d->data().copy_(s.data());
            continue;
        }
        const bool is_projection_weight = (name == "hidden_blocks.0.weight");
        if (is_projection_weight && s.dim() == 2 && d->dim() == 2 &&
            s.size(0) == d->size(0) && s.size(1) < d->size(1)) {
            d->data().zero_();
            d->data().narrow(1, 0, s.size(1)).copy_(s.data());
            continue;
        }
        throw std::runtime_error(
            "widen_input_layer: parameter '" + name + "' shape " +
            c10::str(s.sizes()) + " cannot be widened to " + c10::str(d->sizes()) +
            " — only the input width of hidden_blocks.0 may grow");
    }
    auto dst_buffers = dst.named_buffers();
    for (const auto& item : src.named_buffers()) {
        torch::Tensor* d = dst_buffers.find(item.key());
        if (d != nullptr && d->sizes() == item.value().sizes()) {
            d->data().copy_(item.value().data());
        }
    }
}

void ModelTrainer::load_weights(const std::string& path) {
    wait_until_step_complete();
    torch::serialize::InputArchive archive;
    // Map onto CPU on read: checkpoints saved on CUDA tag their tensors CUDA,
    // which a CPU-only libtorch (the deploy build) can't materialize. Loading
    // to CPU here and relying on model_->to(device_) below keeps checkpoints
    // device-portable; on the CUDA build the result is identical (one extra
    // host->device copy at load time).
    archive.load_from(path + ".model", torch::kCPU);
    check_experimental_architecture(archive,config_.architecture);

    auto read_int64 = [&](const std::string& key, int64_t def) -> int64_t {
        try { torch::Tensor t; archive.read(key, t); return t.item<int64_t>(); }
        catch (...) { return def; }
    };
    int ckpt_hidden_layers = static_cast<int>(
        read_int64("hidden_layers", config_.hidden_layers));

    // Append-only tensor widening: a checkpoint from an older tensor version
    // has a narrower input layer. Load it into a model shaped like the
    // checkpoint, then copy across with the new columns zeroed (see
    // widen_input_layer). Weights-only by design — the full resume path keeps
    // optimizer state whose moment tensors are tied to the old shapes, so a
    // width change there must fail loudly rather than be silently patched.
    const int ckpt_input = static_cast<int>(read_int64("input_size", -1));
    if (ckpt_input > 0 && ckpt_input < config_.input_size) {
        std::cerr << "Note: widening checkpoint input " << ckpt_input << " -> "
                  << config_.input_size
                  << " (appended features zero-initialised; the loaded network"
                     " is function-identical to the checkpoint).\n";
        ModelConfig src_cfg = config_;
        src_cfg.input_size = ckpt_input;
        ProYamsNet src(src_cfg);
        load_model_weights_from_archive(archive, src, path, ckpt_hidden_layers);
        widen_input_layer(src, *model_);
        model_->to(device_);
        return;
    }
    if (ckpt_input > 0 && ckpt_input > config_.input_size) {
        throw std::runtime_error(
            "ModelTrainer::load_weights: checkpoint input_size " +
            std::to_string(ckpt_input) + " exceeds model input_size " +
            std::to_string(config_.input_size) +
            " — narrowing is not defined by the append-only layout");
    }

    load_model_weights_from_archive(archive, *model_, path, ckpt_hidden_layers);
    model_->to(device_);
}

ModelConfig ModelTrainer::config_from_checkpoint(const std::string& path) {
    ModelConfig cfg;  // sensible defaults

    torch::serialize::InputArchive archive;
    // CPU on read so a CUDA-saved checkpoint's metadata tensors are readable
    // under a CPU-only libtorch (see load_weights for the full rationale).
    archive.load_from(path + ".model", torch::kCPU);

    auto read_int64 = [&](const std::string& key, int64_t def) -> int64_t {
        try { torch::Tensor t; archive.read(key, t); return t.item<int64_t>(); }
        catch (...) { return def; }
    };

    cfg.hidden_layers = static_cast<int>(read_int64("hidden_layers", 3));
    cfg.hidden_width  = static_cast<int>(read_int64("hidden_width",  256));
    cfg.input_size    = static_cast<int>(read_int64("input_size",    cfg.input_size));
    // game_variant: older checkpoints predate the tag — default to 1v1.
    cfg.game_variant  = static_cast<int>(read_int64("game_variant",  kGameVariant1v1));
    // tensor_version: older checkpoints predate Group G — default to version 1.
    cfg.tensor_version = static_cast<int>(read_int64("tensor_version", 1));

    // Old checkpoints pre-date the resnet refactor — assume mlp.
    // New checkpoints save "architecture" explicitly.
    try {
        torch::Tensor t;
        archive.read("architecture", t);
        cfg.architecture = std::string(reinterpret_cast<const char*>(t.data_ptr()),
                                       t.numel());
    } catch (...) {
        cfg.architecture = "mlp";
    }

    // Old checkpoints pre-date saving output_activation and include both tanh
    // and sigmoid runs. Preserve the repository's legacy sigmoid fallback for
    // existing consumers. Provenance-sensitive tools should first call
    // checkpoint_has_output_activation() and resolve a missing tag from the
    // checkpoint's source config instead of relying on this compatibility
    // default.
    try {
        torch::Tensor t;
        archive.read("output_activation", t);
        cfg.output_activation = std::string(reinterpret_cast<const char*>(t.data_ptr()),
                                             t.numel());
    } catch (...) {
        cfg.output_activation = "sigmoid";
    }

    if (cfg.architecture == "margin_distribution") cfg.loss_function = "margin_ce";
    // Auxiliary heads belong to training, not this inferred playing graph.
    // Full training resume uses the explicit recipe and checks saved metadata.
    return cfg;
}

bool ModelTrainer::checkpoint_has_output_activation(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path + ".model", torch::kCPU);
    try {
        torch::Tensor value;
        archive.read("output_activation", value);
        return true;
    } catch (...) {
        return false;
    }
}

// ---------------------------------------------------------------------------
// save_managed_checkpoint
// ---------------------------------------------------------------------------

void save_managed_checkpoint(ModelTrainer& trainer, const std::string& dir,
                               int step, double temperature, double epsilon,
                               int max_checkpoints) {
    namespace fs = std::filesystem;

    std::string stem = dir + "/checkpoint_step_" + std::to_string(step);
    trainer.save_checkpoint(stem, step, temperature, epsilon);

    // Collect existing checkpoints (by .model file)
    std::vector<int> steps;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        const std::string prefix = "checkpoint_step_";
        const std::string suffix = ".model";
        if (name.rfind(prefix, 0) == 0 &&
            name.size() > prefix.size() + suffix.size() &&
            name.substr(name.size() - suffix.size()) == suffix) {
            try {
                int s = std::stoi(name.substr(prefix.size(),
                                              name.size() - prefix.size() - suffix.size()));
                steps.push_back(s);
            } catch (...) {}
        }
    }

    // Sort ascending and, for steps beyond the limit, prune the heavyweight
    // optimizer/buffer files while keeping the .model itself permanently.
    std::sort(steps.begin(), steps.end());
    while (static_cast<int>(steps.size()) > max_checkpoints) {
        int old_step = steps.front();
        steps.erase(steps.begin());
        std::string old_stem = dir + "/checkpoint_step_" + std::to_string(old_step);
        fs::remove(old_stem + ".optimizer");
        fs::remove(old_stem + ".auxiliary");
        fs::remove(old_stem + ".buffer");
    }
}
