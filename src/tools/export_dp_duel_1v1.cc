// Reconstruct saved boards, verify V4 against direct DP queries, and export
// complete tensors for offline checkpoint initialization (not training).
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include "engine/dp_duel_moments.h"
#include "engine/placement.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"

using G = Yams1v1;
int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: export_dp_duel_1v1 INPUT_F32 INPUT_WIDTH OUTPUT_PREFIX");
    static_assert(G::kTensorSize == 1340);
    const int width = std::stoi(argv[2]);
    if (width != 986 && width != 1010 && width != 1208)
        throw std::runtime_error("input must be V1, V2 or V3");
    const std::string stem = argv[3];
    if (std::filesystem::exists(stem+".f32") || std::filesystem::exists(stem+".json"))
        throw std::runtime_error("refusing to overwrite output");
    auto tables = std::make_unique<PrecomputedTables>(); init_precomputed_tables(*tables);
    std::ifstream input(argv[1], std::ios::binary);
    std::ofstream output(stem+".f32", std::ios::binary);
    if (!input || !output) throw std::runtime_error("failed opening files");
    std::vector<float> old(width), batch(5*G::kTensorSize);
    std::array<float, G::kTensorSize> single, expected, other;
    size_t states = 0, actions = 0;
    double prefix_error = 0, moment_error = 0, batch_error = 0, swap_error = 0;
    const auto start = std::chrono::steady_clock::now();
    while (input.read(reinterpret_cast<char*>(old.data()), width*sizeof(float))) {
        const auto board = dp_risk::board_from_v1(old.data());
        GameContextT<G> ctx{}; rebuild_context_from_board<G>(board, ctx);
        generate_tensor<G>(board, ctx, 0, *tables, single.data());
        for (float x : single) if (!std::isfinite(x)) throw std::runtime_error("nonfinite V4 tensor");
        for (int i = 0; i < width; ++i)
            prefix_error = std::max(prefix_error, std::abs(double(old[i])-single[i]));
        int remaining[2]{};
        for (int p = 0; p < 2; ++p) for (int c = 0; c < 6; ++c) for (int r = 0; r < 13; ++r)
            remaining[p] += board.cells[p][c][r] == kCellEmpty;
        int index = 1208;
        double total_mean[3]{}, total_variance[3]{};
        auto check = [&](double v) {
            moment_error = std::max(moment_error, std::abs(v-single[index++]));
        };
        for (int c = 0; c < 6; ++c) {
            dp_duel_moments::Score score[2][3]; double clean[2][3];
            for (int p = 0; p < 2; ++p) {
                int empty = 0;
                for (int r = 0; r < 13; ++r) empty += board.cells[p][c][r] == kCellEmpty;
                const int turns[3] = {empty, (empty+remaining[p])/2, remaining[p]};
                for (int t = 0; t < 3; ++t) {
                    score[p][t] = {get_E_raw<G>(p,c,turns[t],board,ctx,tables->dp_tables),
                        get_E_raw_var<G>(p,c,turns[t],board,ctx,tables->dp_tables)};
                    clean[p][t] = get_P_clean<G>(p,c,turns[t],board,ctx,tables->dp_tables);
                }
            }
            for (int t = 0; t < 3; ++t) {
                // Exact erfc path checks the optimized lookup approximation.
                auto m = dp_duel_moments::estimate<false>(score[0][t],score[1][t],clean[0][t],clean[1][t]);
                const double mean = board.coefficients[c]*m.mean;
                const double variance = board.coefficients[c]*board.coefficients[c]*m.variance;
                check(score[0][t].mean/1000); check(score[1][t].mean/1000);
                check(std::tanh(mean/15000)); check(std::tanh(std::sqrt(variance)/15000));
                check(m.crush_probability[0]); check(m.crush_probability[1]); check(m.directional_crush/4);
                total_mean[t] += mean; total_variance[t] += variance;
            }
        }
        for (int t = 0; t < 3; ++t) {
            check(std::tanh(total_mean[t]/60000));
            check(std::tanh(std::sqrt(total_variance[t])/60000));
        }
        generate_tensor<G>(board, ctx, 1, *tables, other.data());
        for (int c = 0; c < 6; ++c) for (int t = 0; t < 3; ++t) {
            const int offset = 1208+c*21+t*7;
            const int permutation[7] = {1,0,2,3,5,4,6};
            for (int j = 0; j < 7; ++j) {
                const double sign = (j == 2 || j == 6) ? -1 : 1;
                swap_error = std::max(swap_error, std::abs(single[offset+j]-sign*other[offset+permutation[j]]));
            }
        }
        for (int t = 0; t < 3; ++t) {
            swap_error = std::max(swap_error, std::abs(double(single[1334+2*t])+other[1334+2*t]));
            swap_error = std::max(swap_error, std::abs(double(single[1335+2*t])-other[1335+2*t]));
        }
        if (states < 256) {
            const int count = std::min<int>(5, ctx.legal_no_turbo[0].count);
            AfterstateRequest requests[5]; const int8_t dice[5] = {1,2,3,4,5};
            for (int i = 0; i < count; ++i) {
                const auto p = ctx.legal_no_turbo[0].placements[i];
                requests[i] = {p, static_cast<int8_t>(calculate_score<G>(p.row,dice,0,p.column,board,ctx))};
            }
            generate_tensor_batch<G>(board,ctx,0,requests,count,*tables,batch.data());
            for (int i = 0; i < count; ++i) {
                auto after = board; auto after_ctx = ctx; const auto r = requests[i];
                apply_placement<G>(0,r.placement.column,r.placement.row,r.score,after,after_ctx,false);
                generate_tensor<G>(after,after_ctx,0,*tables,expected.data());
                for (int j = 0; j < G::kTensorSize; ++j)
                    batch_error = std::max(batch_error,std::abs(double(expected[j])-batch[i*G::kTensorSize+j]));
                ++actions;
            }
        }
        if (prefix_error > 1e-6 || moment_error > 2e-5 || batch_error > 1e-6 || swap_error > 1e-6)
            throw std::runtime_error("feature verification failed: prefix="+std::to_string(prefix_error)+
                " moment="+std::to_string(moment_error)+" batch="+std::to_string(batch_error)+" swap="+std::to_string(swap_error));
        output.write(reinterpret_cast<char*>(single.data()), sizeof(single));
        ++states;
    }
    if (!input.eof() || input.gcount() || !states) throw std::runtime_error("invalid input file");
    output.close(); if (!output) throw std::runtime_error("output write failed");
    const nlohmann::json report{{"source",argv[1]}, {"source_width",width}, {"width",1340},
        {"states",states}, {"candidate_actions",actions}, {"prefix_error",prefix_error},
        {"moment_error",moment_error}, {"batch_error",batch_error}, {"swap_error",swap_error},
        {"seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}};
    std::ofstream meta(stem+".json"); meta << report.dump(2) << '\n';
    if (!meta) throw std::runtime_error("metadata write failed");
    std::cout << report.dump(2) << '\n';
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
