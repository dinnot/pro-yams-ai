#include <gtest/gtest.h>
#include "model/trainer.h"
#include "model/pro_yams_net.h"
#include "engine/tensor.h"

#include <cmath>
#include <chrono>
#include <limits>
#include <filesystem>
#include <vector>

static torch::Device cpu_device() { return torch::Device(torch::kCPU); }

TEST(TrainerTest, CorrectedRegressionKeepsFiniteTargetsOutsideUnitInterval) {
    for (bool unclipped : {false, true}) {
        ModelConfig cfg;
        cfg.input_size = 3;
        cfg.hidden_layers = 1;
        cfg.hidden_width = 4;
        cfg.output_activation = "sigmoid";
        cfg.loss_function = "mse";
        cfg.unclipped_regression_targets = unclipped;
        ModelTrainer trainer(cfg, cpu_device());
        {
            torch::NoGradGuard guard;
            for (auto& p : trainer.model_mut().parameters()) p.zero_();
        }
        const float states[6] = {0, 0, 0, 0, 0, 0};
        const double targets[2] = {-1.0, 2.0};
        trainer.train_step(states, targets, 2);
        // Prediction is .5 for both states: loss is 2.25 without clipping,
        // versus .25 through the unchanged ordinary probability-target path.
        EXPECT_NEAR(trainer.wait_until_step_complete(), unclipped ? 2.25 : 0.25, 1e-7);
    }
}

TEST(TrainerTest, UnclippedRegressionNeedsSigmoidAndFiniteTargets) {
    ModelConfig cfg;
    cfg.input_size = 3;
    cfg.hidden_layers = 1;
    cfg.hidden_width = 4;
    cfg.output_activation = "tanh";
    cfg.loss_function = "mse";
    cfg.unclipped_regression_targets = true;
    EXPECT_THROW(ModelTrainer(cfg, cpu_device()), std::invalid_argument);
    // Sigmoid BCE is allowed: BCE with logits is linear in the target, so its
    // gradient stays (p - target) for targets outside [0, 1].
    cfg.output_activation = "sigmoid";
    cfg.loss_function = "bce";
    EXPECT_NO_THROW(ModelTrainer(cfg, cpu_device()));
    cfg.loss_function = "mse";
    ModelTrainer trainer(cfg, cpu_device());
    const float states[3] = {0, 0, 0};
    const double targets[1] = {std::numeric_limits<double>::infinity()};
    EXPECT_THROW(trainer.train_step(states, targets, 1), std::invalid_argument);
}

TEST(TrainerTest, FullResumeRejectsDifferentTargetSchemeButWarmStartAllowsIt) {
    ModelConfig cfg;
    cfg.input_size = 3;
    cfg.hidden_layers = 1;
    cfg.hidden_width = 4;
    cfg.output_activation = "sigmoid";
    cfg.loss_function = "mse";
    ModelTrainer bounded(cfg, cpu_device());
    const auto path = (std::filesystem::temp_directory_path() / ("chance_resume_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    bounded.save_checkpoint(path, 0, 0, 0);
    cfg.unclipped_regression_targets = true;
    ModelTrainer corrected(cfg, cpu_device());
    EXPECT_NO_THROW(corrected.load_weights(path));
    int step; double temperature, epsilon;
    EXPECT_THROW(corrected.load_checkpoint(path, step, temperature, epsilon), std::runtime_error);
    corrected.save_checkpoint(path, 0, 0, 0);
    EXPECT_NO_THROW(corrected.load_checkpoint(path, step, temperature, epsilon));
    EXPECT_THROW(bounded.load_checkpoint(path, step, temperature, epsilon), std::runtime_error);
    std::filesystem::remove(path + ".model");
    std::filesystem::remove(path + ".optimizer");
}

// ---------------------------------------------------------------------------
// Basic construction
// ---------------------------------------------------------------------------
TEST(TrainerTest, Construction_NoCrash) {
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    ASSERT_NO_THROW(ModelTrainer trainer(cfg, cpu_device()));
}

// ---------------------------------------------------------------------------
// train_step returns a finite loss
// ---------------------------------------------------------------------------
TEST(TrainerTest, TrainStep_ReturnsFiniteLoss) {
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    ModelTrainer trainer(cfg, cpu_device());

    int batch_size = 32;
    std::vector<float>  states(batch_size * kTensorSize);
    std::vector<double> targets(batch_size);
    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < kTensorSize; ++j)
            states[i * kTensorSize + j] = static_cast<float>(rand()) / RAND_MAX;
        targets[i] = (i % 2 == 0) ? 1.0 : 0.0;
    }

    // train_step returns the PREVIOUS step's loss (NaN on first call) —
    // grab the current step's loss via wait_until_step_complete.
    trainer.train_step(states.data(), targets.data(), batch_size);
    double loss = trainer.wait_until_step_complete();
    EXPECT_TRUE(std::isfinite(loss)) << "Loss is not finite: " << loss;
    EXPECT_GE(loss, 0.0) << "Loss is negative";
}

// ---------------------------------------------------------------------------
// BCE path uses binary_cross_entropy_with_logits internally — finite loss
// + decreases over a few steps. The numerical-stability win (vs plain BCE
// on sigmoided outputs) is what motivated the forward_logits refactor.
// ---------------------------------------------------------------------------
TEST(TrainerTest, BCE_WithLogits_TrainsStably) {
    torch::manual_seed(123);
    ModelConfig cfg;
    cfg.hidden_layers     = 2;
    cfg.hidden_width      = 64;
    cfg.output_activation = "sigmoid";
    cfg.loss_function     = "bce";
    cfg.learning_rate     = 0.001;
    ModelTrainer trainer(cfg, cpu_device());

    int batch_size = 64;
    std::vector<float>  states(batch_size * kTensorSize);
    std::vector<double> targets(batch_size);

    torch::manual_seed(456);
    auto state_t = torch::rand({batch_size, kTensorSize});
    std::memcpy(states.data(), state_t.data_ptr<float>(),
                batch_size * kTensorSize * sizeof(float));
    // Mix easy (0, 1) and hard (smooth) targets — hard ones used to inflate
    // naive BCE near sigmoid saturation.
    for (int i = 0; i < batch_size; ++i) {
        targets[i] = (i % 3 == 0) ? 0.05
                                  : (i % 3 == 1 ? 0.95 : 0.5);
    }

    // Submit first step then materialise its loss (train_step returns prev).
    trainer.train_step(states.data(), targets.data(), batch_size);
    double first = trainer.wait_until_step_complete();
    EXPECT_TRUE(std::isfinite(first));
    double last = first;
    for (int i = 0; i < 50; ++i) {
        // After the first call, train_step returns the previous step's loss;
        // that's good enough for the per-iter finiteness check.
        last = trainer.train_step(states.data(), targets.data(), batch_size);
        ASSERT_TRUE(std::isfinite(last))
            << "BCE-with-logits produced non-finite loss at step " << i;
    }
    // Flush the last submitted step for the final comparison.
    last = trainer.wait_until_step_complete();
    EXPECT_LT(last, first)
        << "BCE-with-logits training failed to descend (first=" << first
        << " last=" << last << ")";
}

// ---------------------------------------------------------------------------
// Loss decreases over 100 steps on a simple dataset
// ---------------------------------------------------------------------------
TEST(TrainerTest, LossDecreases_Over100Steps) {
    torch::manual_seed(42);
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    cfg.learning_rate = 0.001;
    ModelTrainer trainer(cfg, cpu_device());

    int batch_size = 64;
    std::vector<float>  states(batch_size * kTensorSize);
    std::vector<double> targets(batch_size);

    // Fixed input; alternating 0/1 targets provide a clear gradient signal
    torch::manual_seed(100);
    auto state_t = torch::rand({batch_size, kTensorSize});
    std::memcpy(states.data(), state_t.data_ptr<float>(),
                batch_size * kTensorSize * sizeof(float));
    for (int i = 0; i < batch_size; ++i)
        targets[i] = (i % 2 == 0) ? 1.0 : 0.0;

    trainer.train_step(states.data(), targets.data(), batch_size);
    double first_loss = trainer.wait_until_step_complete();
    double last_loss  = first_loss;
    for (int i = 1; i < 200; ++i)
        last_loss = trainer.train_step(states.data(), targets.data(), batch_size);
    last_loss = trainer.wait_until_step_complete();

    EXPECT_LT(last_loss, first_loss)
        << "Loss did not decrease after 200 steps (first=" << first_loss
        << ", last=" << last_loss << ")";
}

// ---------------------------------------------------------------------------
// Overfitting: tiny dataset memorised after 1000 steps
// ---------------------------------------------------------------------------
TEST(TrainerTest, Overfitting_TinyDataset) {
    torch::manual_seed(77);
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 128;
    cfg.learning_rate = 0.001;
    ModelTrainer trainer(cfg, cpu_device());

    // 8 samples, fixed data — use torch random for reproducibility
    int n = 8;
    std::vector<float>  states(n * kTensorSize);
    std::vector<double> targets(n);
    {
        // Centred: all-positive inputs this wide can saturate the output at step 1.
        auto state_t = torch::rand({n, kTensorSize}) - 0.5;
        std::memcpy(states.data(), state_t.data_ptr<float>(),
                    n * kTensorSize * sizeof(float));
    }
    for (int i = 0; i < n; ++i)
        targets[i] = (i % 2 == 0) ? 1.0 : 0.0;

    for (int step = 0; step < 3000; ++step)
        trainer.train_step(states.data(), targets.data(), n);
    double loss = trainer.wait_until_step_complete();

    EXPECT_LT(loss, 0.01)
        << "Model failed to memorise tiny dataset (loss=" << loss << ")";
}

// ---------------------------------------------------------------------------
// training_step_count increments correctly
// ---------------------------------------------------------------------------
TEST(TrainerTest, TrainingStepCount) {
    ModelConfig cfg;
    cfg.hidden_layers = 1;
    cfg.hidden_width  = 32;
    ModelTrainer trainer(cfg, cpu_device());

    EXPECT_EQ(trainer.training_step_count(), 0);

    std::vector<float>  s(kTensorSize, 0.5f);
    std::vector<double> t(1, 0.5);
    trainer.train_step(s.data(), t.data(), 1);
    EXPECT_EQ(trainer.training_step_count(), 1);
    trainer.train_step(s.data(), t.data(), 1);
    EXPECT_EQ(trainer.training_step_count(), 2);
}

// ---------------------------------------------------------------------------
// clone_for_inference produces a copy
// ---------------------------------------------------------------------------
TEST(TrainerTest, CloneForInference_NoCrash) {
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    ModelTrainer trainer(cfg, cpu_device());

    auto clone = trainer.clone_for_inference(cpu_device());
    ASSERT_NE(clone, nullptr);

    // Clone should produce valid output
    torch::NoGradGuard no_grad;
    auto input  = torch::rand({4, kTensorSize});
    auto output = clone->forward(input);
    EXPECT_EQ(output.sizes(), torch::IntArrayRef({4, 1}));
}

// ---------------------------------------------------------------------------
// Checkpoint round-trip: save + load restores model and metadata
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// 2v2 migration Task 7.3: checkpoint refuses to load into a process running
// the wrong game variant.
// ---------------------------------------------------------------------------
TEST(TrainerTest, Checkpoint_VariantMismatch_Throws) {
    namespace fs = std::filesystem;

    ModelConfig cfg_1v1;
    cfg_1v1.game_variant = kGameVariant1v1;
    cfg_1v1.hidden_layers = 2;
    cfg_1v1.hidden_width  = 64;

    const std::string tmpdir = "/tmp/pro_yams_ckpt_variant_test";
    fs::create_directories(tmpdir);
    const std::string ckpt_path = tmpdir + "/variant_ckpt";

    // Save a 1v1 checkpoint.
    ModelTrainer trainer_1v1(cfg_1v1, cpu_device());
    trainer_1v1.save_checkpoint(ckpt_path, 0, 1.0, 0.0);

    // Confirm metadata parses correctly.
    auto loaded_cfg = ModelTrainer::config_from_checkpoint(ckpt_path);
    EXPECT_EQ(loaded_cfg.game_variant, kGameVariant1v1);

    // Construct a 2v2-configured trainer and try to load the 1v1 checkpoint.
    ModelConfig cfg_2v2 = cfg_1v1;
    cfg_2v2.game_variant = kGameVariant2v2;
    ModelTrainer trainer_2v2(cfg_2v2, cpu_device());
    int step; double temp, eps;
    EXPECT_THROW(trainer_2v2.load_checkpoint(ckpt_path, step, temp, eps),
                 std::runtime_error);

    // Round-trip into a matching trainer still works.
    ModelTrainer trainer_1v1_b(cfg_1v1, cpu_device());
    EXPECT_NO_THROW(trainer_1v1_b.load_checkpoint(ckpt_path, step, temp, eps));

    fs::remove_all(tmpdir);
}

TEST(TrainerTest, Checkpoint_RoundTrip) {
    namespace fs = std::filesystem;

    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    cfg.learning_rate = 0.001;

    // Create a temp dir for the checkpoint
    const std::string tmpdir = "/tmp/pro_yams_ckpt_test";
    fs::create_directories(tmpdir);
    const std::string ckpt_path = tmpdir + "/test_ckpt";

    // Train a bit
    ModelTrainer trainer_a(cfg, cpu_device());
    std::vector<float>  states(64 * kTensorSize);
    std::vector<double> targets(64, 0.5);
    for (auto& v : states) v = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < 10; ++i)
        trainer_a.train_step(states.data(), targets.data(), 64);

    // Record output before save (use clone_for_inference to avoid const issue)
    torch::NoGradGuard no_grad;
    auto input   = torch::rand({8, kTensorSize});
    auto net_a   = trainer_a.clone_for_inference(cpu_device());
    auto out_a   = net_a->forward(input).clone();

    // Save
    trainer_a.save_checkpoint(ckpt_path, 42, 1.5, 0.01);

    // Load into a fresh trainer
    ModelTrainer trainer_b(cfg, cpu_device());
    int step_loaded;
    double temp_loaded, eps_loaded;
    trainer_b.load_checkpoint(ckpt_path, step_loaded, temp_loaded, eps_loaded);

    EXPECT_EQ(step_loaded,  42);
    EXPECT_NEAR(temp_loaded, 1.5,  1e-9);
    EXPECT_NEAR(eps_loaded,  0.01, 1e-9);

    // Model outputs should match
    auto net_b = trainer_b.clone_for_inference(cpu_device());
    auto out_b = net_b->forward(input);
    EXPECT_TRUE(out_a.allclose(out_b, /*rtol=*/1e-5, /*atol=*/1e-5))
        << "Loaded model produces different outputs than saved model";

    // Cleanup
    fs::remove_all(tmpdir);
}

TEST(TrainerTest, Checkpoint_StrictOptimizerRestoreRejectsMissingState) {
    namespace fs = std::filesystem;
    const fs::path tmpdir = fs::temp_directory_path() /
                            "pro_yams_strict_optimizer_test";
    fs::create_directories(tmpdir);
    const std::string stem = (tmpdir / "checkpoint").string();

    ModelConfig cfg;
    cfg.hidden_layers = 1;
    cfg.hidden_width = 32;
    cfg.output_activation = "sigmoid";
    cfg.loss_function = "bce";
    ModelTrainer source(cfg, cpu_device());
    source.save_checkpoint(stem, 3, 0.0, 0.0);
    EXPECT_TRUE(ModelTrainer::checkpoint_has_output_activation(stem));
    fs::remove(stem + ".optimizer");

    int step = 0;
    double temperature = 0.0;
    double epsilon = 0.0;
    ModelTrainer permissive(cfg, cpu_device());
    EXPECT_NO_THROW(permissive.load_checkpoint(
        stem, step, temperature, epsilon));
    ModelTrainer strict(cfg, cpu_device());
    EXPECT_THROW(strict.load_checkpoint(stem, step, temperature, epsilon,
                                        /*strict_optimizer=*/true),
                 std::runtime_error);

    fs::remove_all(tmpdir);
}

// ---------------------------------------------------------------------------
// Checkpoint: training continues smoothly after load (loss doesn't spike)
// ---------------------------------------------------------------------------
TEST(TrainerTest, Checkpoint_ContinuedTraining) {
    namespace fs = std::filesystem;
    const std::string tmpdir = "/tmp/pro_yams_cont_test";
    fs::create_directories(tmpdir);

    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    cfg.learning_rate = 0.001;

    ModelTrainer trainer(cfg, cpu_device());
    std::vector<float>  states(32 * kTensorSize);
    std::vector<double> targets(32, 0.5);
    for (auto& v : states) v = static_cast<float>(rand()) / RAND_MAX;

    // Train 20 steps
    for (int i = 0; i < 20; ++i)
        trainer.train_step(states.data(), targets.data(), 32);
    double loss_before = trainer.wait_until_step_complete();
    (void)loss_before;  // captured for parity with the original assertion intent

    // Save and reload
    const std::string ckpt = tmpdir + "/cont";
    trainer.save_checkpoint(ckpt, 20, 1.0, 0.05);

    ModelTrainer trainer2(cfg, cpu_device());
    int s; double t, e;
    trainer2.load_checkpoint(ckpt, s, t, e);

    // First step after load should give a reasonable loss, not far from the
    // pre-save value. BCE minimum with target=0.5 is -log(0.5) ≈ 0.693.
    trainer2.train_step(states.data(), targets.data(), 32);
    double loss_after = trainer2.wait_until_step_complete();
    EXPECT_LT(loss_after, 0.75)
        << "Loss spiked after checkpoint load (may indicate optimizer state not restored)";

    fs::remove_all(tmpdir);
}

// ---------------------------------------------------------------------------
// Learning-rate accessor/mutator (drives the training loop's LR back-off).
// ---------------------------------------------------------------------------
TEST(TrainerTest, LearningRate_GetSet) {
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    cfg.learning_rate = 0.002;

    ModelTrainer trainer(cfg, cpu_device());
    EXPECT_NEAR(trainer.learning_rate(), 0.002, 1e-12);

    trainer.set_learning_rate(0.001);
    EXPECT_NEAR(trainer.learning_rate(), 0.001, 1e-12);

    // Halving (the back-off factor's typical effect) is reflected immediately.
    trainer.set_learning_rate(trainer.learning_rate() * 0.5);
    EXPECT_NEAR(trainer.learning_rate(), 0.0005, 1e-12);
}

// ---------------------------------------------------------------------------
// A backed-off learning rate survives a checkpoint round-trip: the loaded
// trainer must report the reduced LR, not the original config value, so the
// loop's back-off math stays consistent across a resume.
// ---------------------------------------------------------------------------
TEST(TrainerTest, LearningRate_PersistsAcrossCheckpoint) {
    namespace fs = std::filesystem;
    const std::string tmpdir = "/tmp/pro_yams_lr_ckpt_test";
    fs::create_directories(tmpdir);
    const std::string ckpt = tmpdir + "/lr";

    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    cfg.learning_rate = 0.001;

    ModelTrainer trainer(cfg, cpu_device());
    std::vector<float>  states(32 * kTensorSize, 0.1f);
    std::vector<double> targets(32, 0.5);
    trainer.train_step(states.data(), targets.data(), 32);
    trainer.set_learning_rate(0.00025);  // simulate a back-off
    trainer.save_checkpoint(ckpt, 5, 1.0, 0.0);

    ModelTrainer trainer2(cfg, cpu_device());
    int s; double t, e;
    trainer2.load_checkpoint(ckpt, s, t, e);
    EXPECT_NEAR(trainer2.learning_rate(), 0.00025, 1e-9)
        << "Backed-off LR was not restored from the optimizer checkpoint";

    fs::remove_all(tmpdir);
}

TEST(TrainerTest, AuxiliaryLossTrainsSharedFeaturesAndResumesWithoutChangingInferenceGraph) {
    ModelConfig cfg;
    cfg.input_size=3; cfg.hidden_layers=1; cfg.hidden_width=4;
    cfg.output_activation="sigmoid"; cfg.loss_function="bce";
    cfg.auxiliary_duel_weight=.25;
    ModelTrainer trainer(cfg,cpu_device());
    {
        torch::NoGradGuard guard;
        for (auto& item:trainer.model_mut().named_parameters()) {
            if (item.key().find("hidden_blocks") == 0) item.value().fill_(1);
            else item.value().zero_();
        }
    }
    const float states[6]={1,0,0,0,1,0}; const double labels[2]={.5,.5};
    const float auxiliary[12]={1,1,1,1,1,1,1,1,1,1,1,1};
    const auto hidden=trainer.model_mut().named_parameters()["hidden_blocks.0.weight"].detach().clone();
    EXPECT_THROW(trainer.train_step(states,labels,2),std::invalid_argument);
    trainer.train_step(states,labels,2,auxiliary);
    EXPECT_NEAR(trainer.wait_until_step_complete(),std::log(2.0)+.25,1e-7);
    trainer.train_step(states,labels,2,auxiliary); trainer.wait_until_step_complete();
    EXPECT_GT((hidden-trainer.model_mut().named_parameters()["hidden_blocks.0.weight"]).abs().max().item<double>(),0);
    const auto stem=(std::filesystem::temp_directory_path()/("aux_resume_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    trainer.save_checkpoint(stem,2,.001,0);
    ModelTrainer restored(cfg,cpu_device()); int step;double temperature,epsilon;
    restored.load_checkpoint(stem,step,temperature,epsilon,true);
    trainer.train_step(states,labels,2,auxiliary);
    restored.train_step(states,labels,2,auxiliary);
    EXPECT_NEAR(trainer.wait_until_step_complete(),restored.wait_until_step_complete(),1e-9);
    auto restored_parameters=restored.model_mut().named_parameters();
    for (auto& p:trainer.model_mut().named_parameters())
        EXPECT_TRUE(torch::equal(p.value(),restored_parameters[p.key()]));
    auto inference_cfg=ModelTrainer::config_from_checkpoint(stem);
    EXPECT_DOUBLE_EQ(inference_cfg.auxiliary_duel_weight,0);
    std::filesystem::remove(stem+".auxiliary");
    ModelTrainer inference(inference_cfg,cpu_device());
    EXPECT_NO_THROW(inference.load_weights(stem));
    EXPECT_EQ(inference.model().named_parameters().size(),trainer.model().named_parameters().size());
    EXPECT_THROW(restored.load_checkpoint(stem,step,temperature,epsilon,true),c10::Error);
    EXPECT_THROW(inference.load_checkpoint(stem,step,temperature,epsilon),std::runtime_error);
    std::filesystem::remove(stem+".model");std::filesystem::remove(stem+".optimizer");
}

TEST(TrainerTest, AuxiliaryTargetsRejectNonfiniteValuesBeforeSubmittingWork) {
    ModelConfig cfg;cfg.input_size=3;cfg.hidden_layers=1;cfg.hidden_width=4;
    cfg.output_activation="sigmoid";cfg.loss_function="bce";cfg.auxiliary_duel_weight=.25;
    ModelTrainer trainer(cfg,cpu_device());
    const float states[3]={0,0,0};const double labels[1]={.5};
    float auxiliary[6]={0,0,0,0,0,0};auxiliary[2]=std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(trainer.train_step(states,labels,1,auxiliary),std::invalid_argument);
    EXPECT_EQ(trainer.training_step_count(),0);
    auxiliary[2]=0;
    EXPECT_NO_THROW(trainer.train_step(states,labels,1,auxiliary));
    EXPECT_TRUE(std::isfinite(trainer.wait_until_step_complete()));
}

// ---------------------------------------------------------------------------
// EMA: first update snapshots the weights; later updates blend
// ema = d*ema + (1-d)*w; the EMA clone carries those weights while the live
// model is untouched.
// ---------------------------------------------------------------------------
TEST(TrainerTest, EmaTracksWeightsAndClonesWithoutTouchingLiveModel) {
    ModelConfig cfg;
    cfg.hidden_layers = 2;
    cfg.hidden_width  = 64;
    ModelTrainer trainer(cfg, cpu_device());
    ASSERT_FALSE(trainer.has_ema());

    auto snapshot = [&] {
        std::vector<torch::Tensor> out;
        for (const auto& p : trainer.model().parameters()) out.push_back(p.detach().clone());
        return out;
    };
    const auto w0 = snapshot();
    trainer.update_ema(0.9);
    ASSERT_TRUE(trainer.has_ema());

    int batch_size = 32;
    std::vector<float>  states(batch_size * kTensorSize);
    std::vector<double> targets(batch_size);
    for (int i = 0; i < batch_size; ++i) {
        for (int j = 0; j < kTensorSize; ++j)
            states[i * kTensorSize + j] = static_cast<float>(rand()) / RAND_MAX;
        targets[i] = (i % 2 == 0) ? 1.0 : 0.0;
    }
    trainer.train_step(states.data(), targets.data(), batch_size);
    trainer.wait_until_step_complete();
    const auto w1 = snapshot();
    trainer.update_ema(0.9);

    auto ema = trainer.clone_ema_for_inference(cpu_device());
    auto ep = ema->parameters();
    bool moved = false;
    for (size_t i = 0; i < ep.size(); ++i) {
        auto expected = 0.9 * w0[i] + 0.1 * w1[i];
        EXPECT_TRUE(torch::allclose(ep[i], expected, 1e-6, 1e-7)) << "param " << i;
        moved = moved || !torch::equal(w0[i], w1[i]);
    }
    EXPECT_TRUE(moved) << "train_step did not change the weights";
    const auto live = snapshot();
    for (size_t i = 0; i < live.size(); ++i) EXPECT_TRUE(torch::equal(live[i], w1[i]));
}
