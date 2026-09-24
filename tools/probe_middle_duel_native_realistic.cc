// Restricted exact evaluation of the actual native Sweep solver policy.
// Reuses the corrected native board/transition/payoff construction, unchanged.
#define main corrected_middle_probe_main
#include "probe_middle_duel_race_v2.cc"
#undef main
#include <torch/torch.h>
#include <fstream>
#include "engine/game_rules.h"
#include "model/trainer.h"
#include "tools/versioned_nn_play_turn.h"

using G=Yams1v1;
BoardState1v1 fixture_board{};
struct Node {
    State state;
    int actor;
    std::vector<AfterstateRequest> requests;
    std::vector<State> children;
    std::vector<double> predictions;
    // >=0: native request index; <0: -(1+hold mask).
    std::array<std::array<int,252>,3> actions{};
};

struct NativeProbe {
    Probe base;
    std::map<unsigned,Node> nodes;
    std::unordered_map<unsigned,double> values[2][4];
    size_t native_decisions=0, inference_rows=0;

    BoardState1v1 board(State s,int p,GameContextT<G>& ctx) const {
        auto b=fixture_board;b.current_player=p;b.cells_filled=156;
        for(int q=0;q<2;++q) {
            if(!base.clean_bonus)b.cells[q][base.col][kRowY]=0;
            for(int r=0;r<2;++r) {b.cells[q][base.col][kRowSS+r]=s[2*q+r];b.cells_filled-=s[2*q+r]<0;}
        }
        rebuild_context_from_board<G>(b,ctx);return b;
    }
    void gather(State s,int p) {
        bool done=true;for(int x:s)done &= x>=0;if(done)return;
        unsigned k=key(s,p);if(nodes.count(k))return;
        GameContextT<G> ctx{};GameStateT<G> gs{};
        gs.board=board(s,p,ctx);gs.rolls_left=2;
        for(int i=0;i<5;++i)gs.dice[i]=i+1;
        auto buffers=std::make_unique<SolverBuffers>();solver_get_requests<G>(gs,ctx,base.t,*buffers);
        Node node{};node.state=s;node.actor=p;
        for(int i=0;i<buffers->request_count;++i) {
            auto r=buffers->requests[i];node.requests.push_back(r);
            node.children.push_back(base.afterstate(s,p,r.placement.row-kRowSS,r.score));
        }
        if(node.children.empty())throw std::runtime_error("missing native requests");
        nodes.emplace(k,std::move(node));
        for(State child:nodes.at(k).children)gather(child,1-p);
    }
    void prepare(ProYamsNet& model,torch::Device device) {
        std::vector<float> batch;std::vector<Node*> pending;
        const int width=model.config().input_size;
        auto flush=[&]() {
            if(pending.empty())return;
            auto input=torch::from_blob(batch.data(),{int64_t(batch.size()/G::kTensorSize),G::kTensorSize},torch::kFloat32);
            auto output=model.forward(input.slice(1,0,width).contiguous().to(device)).to(torch::kCPU).contiguous();
            const float* data=output.data_ptr<float>();size_t offset=0;
            for(Node* n:pending) {
                n->predictions.resize(n->requests.size());
                for(size_t i=0;i<n->requests.size();++i) {
                    double v=data[offset++];if(!std::isfinite(v) || v<0 || v>1)throw std::runtime_error("invalid NN value");
                    n->predictions[i]=v;
                }
            }
            inference_rows+=offset;pending.clear();batch.clear();
        };
        for(auto& [k,n]:nodes) {
            GameContextT<G> ctx{};auto b=board(n.state,n.actor,ctx);
            size_t old=batch.size();batch.resize(old+n.requests.size()*G::kTensorSize);
            generate_tensor_batch<G>(b,ctx,n.actor,n.requests.data(),n.requests.size(),base.t,batch.data()+old);
            pending.push_back(&n);
            if(batch.size()/G::kTensorSize>=2048)flush();
        }
        flush();
        double lo=1,hi=0;size_t zero=0,one=0,total=0;
        for(const auto& [k,n]:nodes)for(double v:n.predictions) {
            lo=std::min(lo,v);hi=std::max(hi,v);zero+=v==0;one+=v==1;++total;
        }
        std::cerr<<std::setprecision(14)<<"predictions col="<<base.col<<" bonus="<<base.clean_bonus
            <<" min="<<lo<<" max="<<hi<<" exact_zero="<<zero<<" exact_one="<<one<<" total="<<total<<'\n';
        for(const auto& [k,n]:nodes)if(n.state==State{-1,-1,-1,-1} && n.actor==0) {
            for(size_t i=0;i<n.requests.size();++i)std::cerr<<"root_prediction col="<<base.col<<" bonus="<<base.clean_bonus
                <<" row="<<int(n.requests[i].placement.row)<<" score="<<int(n.requests[i].score)<<" value="<<n.predictions[i]<<'\n';
        }
        for(auto& [k,n]:nodes) {
            GameContextT<G> ctx{};GameStateT<G> gs{};gs.board=board(n.state,n.actor,ctx);gs.rolls_left=2;
            auto buffers=std::make_unique<SolverBuffers>();solver_get_requests<G>(gs,ctx,base.t,*buffers);
            if(size_t(buffers->request_count)!=n.requests.size())throw std::runtime_error("request count changed");
            for(int i=0;i<buffers->request_count;++i) {
                auto a=buffers->requests[i],b=n.requests[i];
                if(a.score!=b.score || a.placement.row!=b.placement.row || a.placement.column!=b.placement.column)
                    throw std::runtime_error("request order changed");
                buffers->evs[i]=n.predictions[i];
            }
            for(int left=(base.col==kColTurbo?1:0);left<=2;++left)for(int d=0;d<252;++d) {
                gs.rolls_left=left;for(int j=0;j<5;++j)gs.dice[j]=base.t.id_to_state[d][j];
                auto action=solver_resolve_greedy<G>(gs,ctx,base.t,*buffers);
                if(action.should_place) {
                    int index=action.chosen_request_idx;
                    if(index<0 || index>=buffers->request_count)throw std::runtime_error("bad native request");
                    auto r=n.requests[index];
                    int score=yams_bonus_active<G>(gs)?calculate_yams_bonus_score<G>(r.placement.row,n.actor,base.col,gs.board,ctx):
                        calculate_score<G>(r.placement.row,gs.dice,n.actor,base.col,gs.board,ctx);
                    if(score!=r.score)throw std::runtime_error("native placement score mismatch");
                    n.actions[left][d]=index;
                } else {
                    if(!can_reroll<G>(gs,ctx))throw std::runtime_error("native illegal reroll");
                    n.actions[left][d]=-1-int(action.hold_mask);
                }
                ++native_decisions;
            }
        }
    }
    double evaluate(State s,int p,int mask,int objective) {
        bool done=true;for(int x:s)done &= x>=0;
        if(done) {double m=base.leaf(s);GameContextT<G> ctx{};auto b=board(s,p,ctx);
            if(compute_duel<G>(b,ctx)!=m*b.coefficients[base.col])throw std::runtime_error("realistic native payoff mismatch");
            return objective?(m>0?1:m<0?0:.5):m;}
        unsigned k=key(s,p);auto& cache=values[objective][mask];
        if(auto it=cache.find(k);it!=cache.end())return it->second;
        double result=0;
        if(mask&(1<<p)) {
            result=base.turn(s,p,[&](State child) {double v=evaluate(child,1-p,mask,objective);return Value{p?-v:v,v};});
        } else {
            const auto& n=nodes.at(k);std::vector<double> children;
            for(State child:n.children)children.push_back(evaluate(child,1-p,mask,objective));
            std::array<double,252> previous{},current{};
            for(int left=(base.col==kColTurbo?1:0);left<=2;++left) {
                for(int d=0;d<252;++d) {
                    int a=n.actions[left][d];
                    if(a>=0)current[d]=children[a];
                    else {
                        int h=base.t.moves[d][-1-a];auto tr=&base.t.all_transitions[base.t.transition_offset[h]];
                        current[d]=0;for(int j=0;j<base.t.transition_count[h];++j)
                            current[d]+=tr[j].probability*previous[tr[j].target_state_id];
                    }
                }
                previous=current;
            }
            int h=base.t.moves[0][0];auto tr=&base.t.all_transitions[base.t.transition_offset[h]];
            for(int j=0;j<base.t.transition_count[h];++j)result+=tr[j].probability*current[tr[j].target_state_id];
        }
        return cache[k]=result;
    }
};

int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("need checkpoint, output CSV and fixture");
    std::ifstream fixture(argv[3]);
    for(int c=0;c<6;++c)for(int r=0;r<13;++r) {
        int value;if(!(fixture>>value) || value<0 || value>kMaxScorePerRow[r])throw std::runtime_error("bad fixture cell");
        fixture_board.cells[0][c][r]=fixture_board.cells[1][c][r]=value;
    }
    for(int c=0;c<6;++c) {int value;if(!(fixture>>value))throw std::runtime_error("missing coefficient");fixture_board.coefficients[c]=value;}
    for(int c:{kColFree,kColTurbo}) {
        int upper=0;for(int r=0;r<6;++r)upper+=fixture_board.cells[0][c][r];
        if(upper<60)throw std::runtime_error("fixture upper not clean eligible");
        for(int r=8;r<13;++r)if(fixture_board.cells[0][c][r]<=0)throw std::runtime_error("fixture lower scratch");
    }
    torch::set_num_threads(1);torch::set_num_interop_threads(1);torch::NoGradGuard guard;
    torch::Device device(torch::kCUDA);auto cfg=ModelTrainer::config_from_checkpoint(argv[1]);
    if(cfg.input_size!=986 || cfg.output_activation!="sigmoid")throw std::runtime_error("expected original Sweep V1");
    ModelTrainer trainer(cfg,device);trainer.load_weights(argv[1]);auto model=trainer.clone_for_inference(device);model->eval();
    set_game_rules(GameRules{true});auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    std::ofstream out(argv[2]);out<<std::setprecision(14)
        <<"column,clean_bonus,objective,sweep_margin_or_score,br0,br1,minimax,br0_gain,br1_gain,nodes,inference_rows,native_decisions,symmetry_error\n";
    for(int col:{kColFree,kColTurbo})for(int bonus:{0,200}) {
        NativeProbe probe{Probe{*tables,col,bonus,col==kColTurbo?2:3,true,true,{},{},{}}};
        State root{-1,-1,-1,-1};probe.gather(root,0);probe.gather(root,1);probe.prepare(*model,device);
        for(int objective=0;objective<2;++objective) {
            double v[4],error=0;for(int m=0;m<4;++m)v[m]=probe.evaluate(root,0,m,objective);
            for(int m=0;m<4;++m) {
                int swapped=((m&1)<<1)|((m&2)>>1);
                error=std::max(error,std::abs(v[m]+probe.evaluate(root,1,swapped,objective)-(objective?1:0)));
            }
            if(error>1e-8 || v[1]<v[0]-1e-9 || v[2]>v[0]+1e-9 || v[3]>v[1]+1e-9 || v[3]<v[2]-1e-9)
                throw std::runtime_error("symmetry or best response bound failed");
            out<<col<<','<<bonus<<','<<(objective?"win_score":"column_margin");
            for(double a:v)out<<','<<a;
            out<<','<<v[1]-v[0]<<','<<v[0]-v[2]<<','<<probe.nodes.size()<<','<<probe.inference_rows<<','<<probe.native_decisions<<','<<error<<std::endl;
            std::cerr<<"completed col="<<col<<" bonus="<<bonus<<" objective="<<objective<<'\n';
        }
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
