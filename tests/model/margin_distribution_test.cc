#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <limits>
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "model/inference.h"

TEST(MarginDistributionTest, PreservesParentAndMatchesPositiveBinMass) {
    torch::manual_seed(3340000002ULL);
    ModelConfig plain;plain.input_size=1340;plain.tensor_version=4;plain.hidden_width=32;
    plain.output_activation="sigmoid";plain.loss_function="bce";
    ModelTrainer parent(plain,torch::kCPU);
    auto cfg=plain;cfg.architecture="margin_distribution";cfg.loss_function="margin_ce";
    ModelTrainer candidate(cfg,torch::kCPU);
    {
        torch::NoGradGuard guard;auto dest=candidate.model_mut().named_parameters();
        for (const auto& p:parent.model().named_parameters()) dest[p.key()].copy_(p.value());
    }
    auto x=torch::rand({64,1340});
    EXPECT_TRUE(torch::equal(parent.model_mut().forward_logits(x),candidate.model_mut().forward_logits(x)));
    auto mass=candidate.model_mut().forward_margin_logits(x).softmax(1).narrow(1,8,8).sum(1,true);
    EXPECT_LT((mass-candidate.model_mut().forward(x)).abs().max().item<float>(),2e-6);
    {
        torch::NoGradGuard guard;
        candidate.model_mut().named_parameters()["margin_distribution.correction.weight"].normal_(0,.01);
    }
    mass=candidate.model_mut().forward_margin_logits(x).softmax(1).narrow(1,8,8).sum(1,true);
    EXPECT_LT((mass-candidate.model_mut().forward(x)).abs().max().item<float>(),2e-6);
}

TEST(MarginDistributionTest, MarginMagnitudeBoundariesAndDrawHaveCorrectTargets) {
    MarginDistribution head(4);
    auto logits=torch::zeros({6,16},torch::TensorOptions().requires_grad(true));
    auto target=torch::tensor({-100.f,-500.f,0.f,500.f,10000.f,100000.f});
    head->loss(logits,target).backward();
    auto gradient=logits.grad()*6;
    // Loss gradient = predicted mass - target mass. Boundary magnitudes are
    // reflected exactly; ties place half mass on each side of zero.
    auto expected=torch::zeros({6,16});
    expected[0][7]=1;expected[1][6]=1;expected[2][7]=.5;expected[2][8]=.5;
    expected[3][9]=1;expected[4][12]=1;expected[5][15]=1;
    EXPECT_LT((gradient-(torch::full({6,16},1.f/16)-expected)).abs().max().item<float>(),1e-6);
}

TEST(MarginDistributionTest, StandardTrainerLearnsAndResumesAllPlayingParameters) {
    torch::manual_seed(3340000003ULL);
    ModelConfig cfg;cfg.input_size=1340;cfg.tensor_version=4;cfg.hidden_width=32;
    cfg.output_activation="sigmoid";cfg.loss_function="margin_ce";cfg.architecture="margin_distribution";
    ModelTrainer trainer(cfg,torch::kCPU);
    auto x=torch::rand({8,1340});const double targets[8]={-100000,-24000,-1000,0,500,6000,48000,100000};
    auto before=trainer.model().named_parameters()["margin_distribution.correction.weight"].detach().clone();
    for (int i=0;i<3;++i) {trainer.train_step(x.data_ptr<float>(),targets,8);trainer.wait_until_step_complete();}
    EXPECT_GT((trainer.model().named_parameters()["margin_distribution.correction.weight"]-before).abs().max().item<float>(),0);
    auto clone=clone_model(trainer.model(),torch::kCPU);
    EXPECT_TRUE(torch::equal(clone->forward(x),trainer.model_mut().forward(x)));
    const auto stem=(std::filesystem::temp_directory_path()/("margin_distribution_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    trainer.save_checkpoint(stem,3,.001,0);
    auto restored_cfg=ModelTrainer::config_from_checkpoint(stem);
    EXPECT_EQ(restored_cfg.architecture,"margin_distribution");EXPECT_EQ(restored_cfg.loss_function,"margin_ce");
    ModelTrainer restored(restored_cfg,torch::kCPU);
    int step;double temperature,epsilon;restored.load_checkpoint(stem,step,temperature,epsilon,true);
    trainer.train_step(x.data_ptr<float>(),targets,8);restored.train_step(x.data_ptr<float>(),targets,8);
    EXPECT_DOUBLE_EQ(trainer.wait_until_step_complete(),restored.wait_until_step_complete());
    EXPECT_TRUE(torch::equal(trainer.model_mut().forward(x),restored.model_mut().forward(x)));
    auto plain=cfg;plain.architecture="mlp";plain.loss_function="bce";ModelTrainer incompatible(plain,torch::kCPU);
    EXPECT_THROW(incompatible.load_weights(stem),std::runtime_error);
    for (const auto& suffix:{".model",".optimizer"})std::filesystem::remove(stem+suffix);
}

TEST(MarginDistributionTest, RejectsUnsupportedLayoutsAndLosses) {
    ModelConfig cfg;cfg.architecture="margin_distribution";cfg.output_activation="sigmoid";
    cfg.input_size=986;cfg.tensor_version=1;cfg.loss_function="margin_ce";
    EXPECT_THROW(ProYamsNet model(cfg),std::invalid_argument);
    cfg.input_size=1340;cfg.tensor_version=4;cfg.loss_function="bce";
    EXPECT_THROW(ModelTrainer trainer(cfg,torch::kCPU),std::invalid_argument);
}

TEST(MarginDistributionTest, RejectsNonfiniteRawMarginTargets) {
    ModelConfig cfg;cfg.input_size=1340;cfg.tensor_version=4;cfg.hidden_width=8;
    cfg.output_activation="sigmoid";cfg.loss_function="margin_ce";cfg.architecture="margin_distribution";
    ModelTrainer trainer(cfg,torch::kCPU);auto x=torch::zeros({1,1340});
    double target=std::numeric_limits<double>::infinity();
    EXPECT_THROW(trainer.train_step(x.data_ptr<float>(),&target,1),std::invalid_argument);
}
