#pragma once
// Included by the match tool after its shared Models/forward definitions.
// Search only real final-roll decisions in the middle 20--80% of the game.
// The opponent's next roll is integrated out, never peeked at from the RNG.
struct PlacementSearchConfig {
    int top_k = 0;
    double mix = .5;
    int capture_games = 64;
    int verify_chance = 0;
    bool proposal_only = false;
};

struct PlacementSearchStats {
    std::atomic<int64_t> decisions{0}, changed{0}, candidates{0}, chance_checks{0};
};

struct PlacementSearchScratch {
    SolverBuffers buffers{};
    std::vector<float> rows = std::vector<float>(static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize);
    std::vector<double> values;
};

inline double placement_reply_value(const GameStateT<G>& state, const GameContextT<G>& ctx,
                                    const AfterstateRequest& request, RNG rng,
                                    const PrecomputedTables& tables, const Models& models,
                                    torch::Device device, int max_batch,
                                    PlacementSearchScratch& scratch) {
    auto child = state;
    auto child_ctx = ctx;
    const int actor = state.board.current_player;
    perform_placement<G>(child, child_ctx, request.placement.column, request.placement.row, rng);
    if (is_terminal<G>(child.board)) {
        const int margin = compute_duel<G>(child.board, child_ctx) * (actor == 0 ? 1 : -1);
        return margin > 0 ? 1 : margin < 0 ? 0 : .5;
    }
    if (child.board.current_player == actor)
        throw std::runtime_error("search placement did not pass turn to opponent");
    const int count = versioned_turn_prepare<G>(child, child_ctx, tables, scratch.buffers,
                                                scratch.rows.data());
    if (count <= 0) throw std::runtime_error("search child has no legal requests");
    forward(models, device, scratch.rows, count, max_batch, scratch.values);
    for (int i = 0; i < count; ++i) scratch.buffers.evs[i] = scratch.values[i];
    // This averages ALL first rolls, including Lucky Yams, and optimizes the
    // opponent's complete turn against NN leaves. It does not condition on the
    // incidental dice generated while making the copied child state.
    double result = 1 - solver_compute_pre_roll_ev<G>(child.board, child_ctx, tables,
                                                      scratch.buffers);
    if (!std::isfinite(result) || result < -1e-9 || result > 1+1e-9)
        throw std::runtime_error("invalid lookahead probability");
    return std::clamp(result, 0., 1.);
}

inline void placement_search_finish(GameStateT<G>& state, GameContextT<G>& ctx,
                                    const PrecomputedTables& tables, SolverBuffers& buffers,
                                    const SolverConfig& greedy, RNG& rng, const Models& models,
                                    torch::Device device, int max_batch,
                                    const PlacementSearchConfig& config,
                                    PlacementSearchScratch& scratch, PlacementSearchStats& stats,
                                    Json* audit) {
    if (config.top_k == 0 || config.mix == 0 || buffers.request_count == 0) {
        versioned_turn_finish<G>(state, ctx, tables, buffers, greedy, rng);
        return;
    }
    while (true) {
        auto result = solver_resolve<G>(state, ctx, tables, buffers, greedy, rng);
        if (!result.should_place) {
            if (!can_reroll<G>(state, ctx)) throw std::runtime_error("search path illegal reroll");
            perform_reroll<G>(state, result.hold_mask, rng);
            continue;
        }
        int chosen = result.chosen_request_idx;
        const int remaining = G::kTotalCells - state.board.cells_filled;
        if (state.rolls_left == 0 && remaining >= 32 && remaining <= 124) {
            const int sid = get_dice_state_id(state.dice, tables);
            std::vector<int> candidates;
            // Put the native choice first so ties retain its original policy.
            if (chosen >= 0) candidates.push_back(chosen);
            for (int c = 0; c < buffers.num_legal_cells; ++c) {
                if (buffers.cell_cols[c] == kColTurbo) continue; // illegal on roll 3
                const int raw = tables.score_tables.dice_score[sid][buffers.cell_rows[c]];
                const int req = raw > 0 && buffers.req_map[c][raw] != -1
                                    ? buffers.req_map[c][raw] : buffers.scratch_map[c];
                if (req >= 0 && req != chosen) candidates.push_back(req);
            }
            std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
                return buffers.evs[a] > buffers.evs[b];
            });
            if (candidates.empty() || candidates.front() != chosen)
                throw std::runtime_error("search candidate set disagrees with native final-roll choice");
            const int legal_count = candidates.size();
            const int keep = std::min(config.top_k, legal_count);
            // Add a lower-ranked challenger from a different row when possible.
            // top_k=1 deliberately has no extra challenger: an identity control.
            int extra = -1;
            if (config.top_k > 1 && keep < legal_count) {
                extra = candidates[keep];
                for (int j = keep; j < legal_count; ++j) {
                    bool new_row = true;
                    for (int k = 0; k < keep; ++k)
                        if (buffers.requests[candidates[k]].placement.row ==
                            buffers.requests[candidates[j]].placement.row) new_row = false;
                    if (new_row) { extra = candidates[j]; break; }
                }
            }
            candidates.resize(keep);
            if (extra >= 0) candidates.push_back(extra);
            Json alternatives = Json::array();
            double best = -1;
            ++stats.decisions;
            for (const int req : candidates) {
                const auto& request = buffers.requests[req];
                const double backed = placement_reply_value(state, ctx, request, rng, tables,
                                                             models, device, max_batch, scratch);
                ++stats.candidates;
                if (stats.chance_checks.load() < config.verify_chance) {
                    // An independently seeded incidental first roll must not
                    // alter a pre-roll backup. The live RNG remains untouched.
                    const double other = placement_reply_value(state, ctx, request,
                        RNG(2120000000ULL + state.board.cells_filled), tables,
                        models, device, max_batch, scratch);
                    if (std::abs(backed - other) > 1e-7)
                        throw std::runtime_error("search leaked incidental future dice");
                    ++stats.chance_checks;
                }
                const double combined = (1-config.mix)*buffers.evs[req] + config.mix*backed;
                if (combined > best) { best = combined; chosen = req; }
                if (audit) alternatives.push_back({{"column", request.placement.column},
                    {"row", request.placement.row}, {"score", request.score},
                    {"request_index", req}, {"nn_value", buffers.evs[req]},
                    {"reply_backup", backed}, {"combined", combined}});
            }
            if (chosen != result.chosen_request_idx) ++stats.changed;
            if (audit) {
                Json cells = Json::array();
                for (int p = 0; p < G::kNumPlayers; ++p) {
                    Json columns = Json::array();
                    for (int c = 0; c < kNumColumns; ++c) {
                        Json rows = Json::array();
                        for (int r = 0; r < kNumRows; ++r) rows.push_back(state.board.cells[p][c][r]);
                        columns.push_back(rows);
                    }
                    cells.push_back(columns);
                }
                Json dice = Json::array(), coefficients = Json::array();
                for (int d : state.dice) dice.push_back(d);
                for (int c : state.board.coefficients) coefficients.push_back(c);
                *audit = {{"cells", cells}, {"coefficients", coefficients}, {"dice", dice},
                    {"current_player", state.board.current_player}, {"cells_filled", state.board.cells_filled},
                    {"rolls_left", state.rolls_left}, {"legal_count", legal_count},
                    {"native_request", result.chosen_request_idx}, {"search_request", chosen},
                    {"changed", chosen != result.chosen_request_idx}, {"alternatives", alternatives}};
            }
        }
        if (config.proposal_only) chosen = result.chosen_request_idx;
        if (chosen < 0 || chosen >= buffers.request_count)
            throw std::runtime_error("invalid final placement index");
        const auto& request = buffers.requests[chosen];
        perform_placement<G>(state, ctx, request.placement.column, request.placement.row, rng);
        return;
    }
}
