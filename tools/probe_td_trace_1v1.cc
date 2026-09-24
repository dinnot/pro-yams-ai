// Diagnostic only: collect frozen-policy games through the existing GPU workers.
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>
#include <nlohmann/json.hpp>
#include "model/trainer.h"
#include "self_play/orchestrator.h"
#include "self_play/training_data.h"
#include "engine/game_rules.h"

struct TraceRow {double target=0, uncut=0, terminal_weight=0, horizon=0;int span=0;};
static std::vector<TraceRow> trace(const std::vector<double>& team0_values,
                                  const std::vector<bool>& explored,double terminal) {
    const int n=team0_values.size();std::vector<TraceRow> rows(n);
    if(!n)return rows;
    rows.back()={terminal,terminal,1,0,0};
    for(int i=n-2;i>=0;--i) {
        const auto& next=rows[i+1];auto& row=rows[i];
        row.uncut=.05*team0_values[i+1]+.95*next.uncut;
        row.target=explored[i+1]?team0_values[i+1]:.05*team0_values[i+1]+.95*next.target;
        row.terminal_weight=explored[i+1]?0:.95*next.terminal_weight;
        row.horizon=explored[i+1]?1:1+.95*next.horizon;
        row.span=explored[i+1]?1:1+next.span;
    }
    return rows;
}
static void self_test() {
    auto rows=trace({.2,.4,.4},{false,true,false},1);
    if(std::abs(rows[0].target-.4)>1e-12||std::abs(rows[0].uncut-.9415)>1e-12||
       rows[0].terminal_weight!=0||rows[0].span!=1||rows[0].horizon!=1||
       std::abs(rows[1].terminal_weight-.95)>1e-12)throw std::runtime_error("trace fixture failed");
    rows=trace({.2,.4,.4},{false,false,false},1);
    if(std::abs(rows[0].terminal_weight-.9025)>1e-12||rows[0].span!=2||
       std::abs(rows[0].horizon-1.95)>1e-12)throw std::runtime_error("uncut fixture failed");
}
struct Aggregate {
    int count=0,cuts=0,terminal_zero=0;double mass=0,horizon=0,span=0,delta2=0;
    void add(const TraceRow& r,bool explored) {
        ++count;cuts+=explored;terminal_zero+=r.terminal_weight==0;mass+=r.terminal_weight;
        horizon+=r.horizon;span+=r.span;delta2+=(r.target-r.uncut)*(r.target-r.uncut);
    }
    nlohmann::json json() const {
        return {{"turns",count},{"exploratory_turn_fraction",double(cuts)/count},
            {"zero_direct_terminal_weight_fraction",double(terminal_zero)/count},
            {"mean_direct_terminal_weight",mass/count},{"mean_weighted_backup_horizon",horizon/count},
            {"mean_trace_span",span/count},{"actual_vs_uncut_target_rms",std::sqrt(delta2/count)}};
    }
};
int main(int argc,char** argv) try {
    self_test();
    if(argc==2&&std::string(argv[1])=="--self-test") {std::cout<<"Trace recursion fixtures passed.\n";return 0;}
    if(argc!=6)throw std::runtime_error("usage: CHECKPOINT TEMPERATURE GAMES SEED OUT_JSON");
    const std::string checkpoint=argv[1],out=argv[5];
    const double temperature=std::stod(argv[2]);const int games=std::stoi(argv[3]);const uint64_t seed=std::stoull(argv[4]);
    if(!std::isfinite(temperature)||temperature<0||games<1||games>8192)throw std::runtime_error("invalid args");
    if(std::filesystem::exists(out)||std::filesystem::exists(out+".turns.csv"))throw std::runtime_error("refusing overwrite");
    torch::set_num_threads(1);torch::set_num_interop_threads(1);
    if(!torch::cuda::is_available())throw std::runtime_error("GPU is required for gameplay inference");
    auto cfg=ModelTrainer::config_from_checkpoint(checkpoint);
    if(cfg.game_variant!=1||cfg.input_size!=Yams1v1::kTensorSize||cfg.output_activation!="sigmoid")
        throw std::runtime_error("need full-width 1v1 sigmoid checkpoint");
    ModelTrainer model(cfg,torch::kCUDA);model.load_weights(checkpoint);
    auto clone=model.clone_for_inference(torch::kCUDA);InferenceEngine inference(clone,torch::kCUDA);
    PrecomputedTables tables;init_precomputed_tables(tables);set_game_rules({true});
    SolverConfig solver;solver.exploration_enabled=temperature>0;
    solver.placement_temperature=solver.hold_temperature=temperature;
    SelfPlayConfig sp;sp.num_workers=12;sp.num_coordinators=1;sp.num_games=std::min(128,games);sp.max_inference_batch=4096;
    SelfPlayOrchestrator orchestrator(sp,tables,inference,solver);
    std::vector<int> assigned(sp.num_games,-1);int next=0,done=0,warmup=0;
    std::array<Aggregate,4> aggregate;std::vector<bool> seen(games,false);
    std::ofstream csv(out+".turns.csv");csv<<std::setprecision(17)<<"game,seed,turn,actor,exploratory,td_target,uncut_target,terminal_weight,weighted_horizon,trace_span\n";
    const auto start=std::chrono::steady_clock::now();orchestrator.start();
    while(done<games) {
        if(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>180)
            throw std::runtime_error("probe time limit exceeded");
        GameInstance* completed[128];int count=orchestrator.collect_completed(completed,128);
        if(!count) {std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
        for(int j=0;j<count;++j) {
            auto* g=completed[j];int id=assigned[g->game_id];
            if(id>=0) {
                if(seen[id]||g->trajectory_length!=156)throw std::runtime_error("invalid game collection");
                seen[id]=true;std::vector<double> values;std::vector<bool> exploratory;
                for(int t=0;t<156;++t) {
                    const auto& s=g->trajectory[t];
                    if(!std::isfinite(s.value)||s.value< -1e-10||s.value>1+1e-10)throw std::runtime_error("invalid pre-roll value");
                    values.push_back(s.player==0?s.value:1-s.value);exploratory.push_back(s.is_exploratory);
                }
                auto rows=trace(values,exploratory,g->result);
                std::vector<TrainingSample> samples(156);
                int n=extract_training_samples<Yams1v1>(*g,TDMode::kTDLambda,.95,false,2000,false,samples.data(),156);
                if(n!=156)throw std::runtime_error("missing targets");
                for(int t=0;t<156;++t) {
                    const auto& r=rows[t];int actor=g->trajectory[t].player;
                    double target=actor==0?r.target:1-r.target,uncut=actor==0?r.uncut:1-r.uncut;
                    if(std::abs(target-samples[t].target)>1e-12)throw std::runtime_error("trace differs from standard extractor");
                    aggregate[0].add(r,exploratory[t]);aggregate[1+std::min(t/52,2)].add(r,exploratory[t]);
                    csv<<id<<','<<seed+id<<','<<t+1<<','<<actor<<','<<exploratory[t]<<','<<target<<','<<uncut<<','<<r.terminal_weight<<','<<r.horizon<<','<<r.span<<'\n';
                }
                ++done;
            } else ++warmup;
            if(next<games) {assigned[g->game_id]=next;orchestrator.recycle_game(g,seed+next);++next;}
        }
    }
    orchestrator.stop();csv.close();if(!csv)throw std::runtime_error("CSV write failed");
    nlohmann::json report={{"checkpoint",checkpoint},{"temperature",temperature},{"games",games},{"seed_start",seed},
        {"seed_end_exclusive",seed+games},{"discarded_initial_games",warmup},{"device","cuda"},{"lambda",.95},
        {"historical_opponents",false},{"standard_target_checks",games*156},{"all",aggregate[0].json()},
        {"turns_1_52",aggregate[1].json()},{"turns_53_104",aggregate[2].json()},{"turns_105_156",aggregate[3].json()},
        {"elapsed_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()},
        {"scope","Frozen expanded Sweep-v1 self-play using standard GPU workers, no training or historical opponents. Explicitly recycled independent seeds after discarded fixed-seed startup games. Uncut returns are a counterfactual label diagnostic, not an endorsement of an off-policy target or a strength test."}};
    std::ofstream(out)<<report.dump(2)<<"\n";std::cout<<report.dump(2)<<"\n";return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
