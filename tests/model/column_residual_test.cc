#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "model/inference.h"

TEST(ColumnResidualTest, PacksEveryPlayerColumnAndDuelWithoutCrossWiring) {
    ColumnResidual branch;
    auto x=torch::arange(2*1340,torch::kFloat32).reshape({2,1340});
    auto pc=branch->pack_player_columns(x);
    ASSERT_EQ(pc.sizes(),torch::IntArrayRef({2,12,83}));
    const int offsets[]={0,312,420,590,806,986};
    const int widths[]={26,2,13,18,15,2};
    for (int n=0;n<2;++n) for(int p=0;p<2;++p) for(int c=0;c<6;++c) {
        int slot=0;
        for(int group=0;group<6;++group) for(int k=0;k<widths[group];++k)
            EXPECT_EQ(pc[n][p*6+c][slot++].item<float>(),n*1340+offsets[group]+(p*6+c)*widths[group]+k);
        EXPECT_EQ(pc[n][p*6+c][slot++].item<float>(),n*1340+576+c);
        for(int j=0;j<6;++j) EXPECT_EQ(pc[n][p*6+c][slot++].item<float>(),j==c?1:0);
    }
    auto tokens=torch::arange(2*12*32,torch::kFloat32).reshape({2,12,32});
    auto d=branch->pack_duels(x,tokens);
    ASSERT_EQ(d.sizes(),torch::IntArrayRef({2,6,139}));
    for(int n=0;n<2;++n) for(int c=0;c<6;++c) {
        for(int p=0;p<2;++p) for(int k=0;k<32;++k)
            EXPECT_EQ(d[n][c][p*32+k].item<float>(),tokens[n][p*6+c][k].item<float>());
        const int starts[]={336,1010,1208};const int sizes[]={14,33,21};int slot=64;
        for(int group=0;group<3;++group) for(int k=0;k<sizes[group];++k)
            EXPECT_EQ(d[n][c][slot++].item<float>(),n*1340+starts[group]+c*sizes[group]+k);
    }
}

TEST(ColumnResidualTest, PreservesParentThenLearnsAndSurvivesCloneAndCheckpoint) {
    torch::manual_seed(3170000000ULL);
    ModelConfig plain;plain.game_variant=1;plain.tensor_version=4;plain.input_size=1340;
    plain.hidden_layers=3;plain.hidden_width=32;plain.output_activation="sigmoid";plain.loss_function="bce";
    ModelTrainer parent(plain,torch::kCPU);
    auto cfg=plain;cfg.architecture="column_residual";
    ModelTrainer trained(cfg,torch::kCPU);
    {
        torch::NoGradGuard guard;auto dest=trained.model_mut().named_parameters();
        for(auto& item:parent.model().named_parameters())dest[item.key()].copy_(item.value());
    }
    auto x=torch::rand({8,1340});
    EXPECT_TRUE(torch::equal(parent.model_mut().forward(x),trained.model_mut().forward(x)));
    auto before=trained.model().named_parameters()["column_residual.player_column.0.weight"].detach().clone();
    const double targets[8]={1,1,1,1,1,1,1,1};
    for(int i=0;i<3;++i) {trained.train_step(x.data_ptr<float>(),targets,8);trained.wait_until_step_complete();}
    EXPECT_GT((before-trained.model().named_parameters()["column_residual.player_column.0.weight"]).abs().max().item<float>(),0);
    auto clone=clone_model(trained.model(),torch::kCPU);
    EXPECT_TRUE(torch::equal(clone->forward(x),trained.model_mut().forward(x)));
    auto stem=(std::filesystem::temp_directory_path()/("column_residual_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    trained.save_checkpoint(stem,3,.001,0);
    EXPECT_THROW(parent.load_weights(stem),std::runtime_error);
    {
        int step; double temperature,epsilon;
        EXPECT_THROW(parent.load_checkpoint(stem,step,temperature,epsilon),std::runtime_error);
    }
    auto loaded_cfg=ModelTrainer::config_from_checkpoint(stem);
    EXPECT_EQ(loaded_cfg.architecture,"column_residual");
    loaded_cfg.loss_function=cfg.loss_function; // Training recipe is explicit on resume.
    ModelTrainer loaded(loaded_cfg,torch::kCPU);loaded.load_weights(stem);
    EXPECT_TRUE(torch::equal(loaded.model_mut().forward(x),trained.model_mut().forward(x)));
    int step;double temperature,epsilon;loaded.load_checkpoint(stem,step,temperature,epsilon,true);
    trained.train_step(x.data_ptr<float>(),targets,8);loaded.train_step(x.data_ptr<float>(),targets,8);
    EXPECT_DOUBLE_EQ(trained.wait_until_step_complete(),loaded.wait_until_step_complete());
    EXPECT_TRUE(torch::equal(loaded.model_mut().forward(x),trained.model_mut().forward(x)));
    for(const auto& suffix:{".model",".optimizer"})std::filesystem::remove(stem+suffix);
}

TEST(ColumnResidualTest, RejectsWrongLayoutAndUnsupportedAuxiliaryCombination) {
    ModelConfig cfg;cfg.architecture="column_residual";cfg.tensor_version=1;cfg.input_size=986;
    EXPECT_THROW(ProYamsNet model(cfg),std::invalid_argument);
    cfg.tensor_version=4;cfg.input_size=1340;cfg.auxiliary_duel_weight=.25;
    EXPECT_THROW(ProYamsNet model(cfg),std::invalid_argument);
}
