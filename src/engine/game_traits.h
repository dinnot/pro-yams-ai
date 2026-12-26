#pragma once

// ---------------------------------------------------------------------------
// Game variant traits — compile-time configuration of player count and team
// structure. Use as template parameters to make engine code variant-agnostic.
//
// Contract: are_teammates(p, p) must return true for all valid p. TD-bootstrap
// correctness in the multi-agent setting depends on this — when a player's
// future trajectory step is themselves, the value is taken with no sign flip.
// ---------------------------------------------------------------------------

struct Yams1v1 {
    static constexpr int kNumPlayers      = 2;
    static constexpr int kNumTeams        = 2;
    static constexpr int kPlayersPerTeam  = 1;
    static constexpr int kCellsPerSheet   = 78;                            // 6 cols * 13 rows
    static constexpr int kTotalCells      = kNumPlayers * kCellsPerSheet;  // 156

    // Team rosters. Duels run as the cross product kTeam0 × kTeam1.
    static constexpr int kTeam0[kPlayersPerTeam] = {0};
    static constexpr int kTeam1[kPlayersPerTeam] = {1};

    static constexpr bool are_teammates(int p1, int p2) {
        // Every player is on their own (singleton) team.
        return p1 == p2;
    }

    // Tensor (NN observation) shape.
    //   Group A: kNumPlayers * 6 * 13 * 2     = 312
    //   Group B.1 (per-player × col):  N*6*2  =  24
    //   Group B.2 (per-pairing × col): P*6*14 =  84
    //   Group C: kNumPlayers * 6 * 13         = 156
    //   Group D (global aggregates):          =  14
    //   Group E: kNumPlayers * 6 * 18         = 216
    //   Group F: kNumPlayers * 6 * 15         = 180
    //
    // Tensor versioning is append-only: a newer version keeps every V_{n-1}
    // feature at its original offset and appends new groups at the end, so the
    // older tensor is a byte-exact prefix of the newer one. kTensorSizeV1 is the
    // frozen original layout; kTensorSize is always the LATEST layout (what
    // self-play, the model, and the sample buffers use). A teacher trained on an
    // older version reads the first tensor_size_for_version(version) columns.
    static constexpr int kTensorSizeV1 = 986;
    // Group G (V2): SS/LS interlock / poison-risk features, per-player × col × 2,
    // appended after Group F.
    static constexpr int kGroupGSize   = 2 * kNumPlayers * 6;          // 24
    static constexpr int kTensorSizeV2 = kTensorSizeV1 + kGroupGSize;  // 1010
    static constexpr int kTensorSizeV3 = kTensorSizeV2 + 198;
    static constexpr int kTensorSizeV4 = kTensorSizeV3 + 132;
    static constexpr int kTensorSizeV5 = kTensorSizeV4 + 16;
#if defined(PRO_YAMS_POISON_1V1_EXPERIMENT) && defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
#error "1v1 V6 (Group P) extends V4; it cannot be combined with V5 turn flexibility"
#endif
#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
    // 1v1 V6 = V4 + Group P (SS/LS poison risk, per-player × col × 7).
    static constexpr int kGroupPSize   = 7 * kNumPlayers * 6;          // 84
#else
    static constexpr int kGroupPSize   = 0;
#endif
    static constexpr int kTensorSizeV6 = kTensorSizeV4 + 7 * kNumPlayers * 6;  // 1424
    // Group R (race / fine thresholds, engine/race_features.h):
    // N*6*38 + pairings*6*15 + N*6*6 + 6.
    static constexpr int kGroupRSize   = 2 * 6 * 38 + 6 * 15 + 2 * 6 * 6 + 6;  // 624
    static constexpr int kTensorSizeV7 = kTensorSizeV6 + kGroupRSize;          // 2048
#ifdef PRO_YAMS_RACE_EXPERIMENT
    static constexpr int kTensorSize   = kTensorSizeV7;
#elif defined(PRO_YAMS_POISON_1V1_EXPERIMENT)
    static constexpr int kTensorSize   = kTensorSizeV6;
#elif defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
    static constexpr int kTensorSize = kTensorSizeV5;
#elif defined(PRO_YAMS_DP_DUEL_EXPERIMENT)
    static constexpr int kTensorSize   = kTensorSizeV4;
#elif defined(PRO_YAMS_DP_RISK_EXPERIMENT)
    static constexpr int kTensorSize   = kTensorSizeV3;
#else
    static constexpr int kTensorSize   = kTensorSizeV2;
#endif
    static constexpr int kNumPairings = 1;

    // Canonical pairings — index into canonical[ci] = (active + ci) % kNumPlayers.
    // For 1v1: a single pairing (Active vs Opp).
    static constexpr int kCanonicalPairingT0[kNumPairings] = {0};
    static constexpr int kCanonicalPairingT1[kNumPairings] = {1};
};

struct Yams2v2 {
    static constexpr int kNumPlayers      = 4;
    static constexpr int kNumTeams        = 2;
    static constexpr int kPlayersPerTeam  = 2;
    static constexpr int kCellsPerSheet   = 78;
    static constexpr int kTotalCells      = kNumPlayers * kCellsPerSheet;  // 312

    // Seating clockwise: A=P0, B=P1, C=P2, D=P3. Teams: {P0, P2} and {P1, P3}.
    // The four cross-team pairings (0,1), (0,3), (2,1), (2,3) cover exactly
    // each player's two neighbor duels — see pro_yams_2v2.md §5.
    static constexpr int kTeam0[kPlayersPerTeam] = {0, 2};
    static constexpr int kTeam1[kPlayersPerTeam] = {1, 3};

    static constexpr bool are_teammates(int p1, int p2) {
        // Players with the same parity are teammates.
        return (p1 & 1) == (p2 & 1);
    }

    // Tensor (NN observation) shape — 2× per-player groups, 4× per-pairing.
    //   Group A:   624,  B.1:  48,  B.2: 336,  C: 312,  D: 14,  E: 432,  F: 360
    // See Yams1v1 above for the append-only versioning contract.
    static constexpr int kTensorSizeV1 = 2126;
    // Group G (V2): SS/LS interlock / poison-risk, per-player × col × 2.
    static constexpr int kGroupGSize   = 2 * kNumPlayers * 6;          // 48
    static constexpr int kTensorSizeV2 = kTensorSizeV1 + kGroupGSize;  // 2174
    // Group P (V3): SS/LS poison risk with probability, reach and stakes,
    // per-player × col × 7 (tensor.cc).
    static constexpr int kGroupPSize   = 7 * kNumPlayers * 6;          // 168
    static constexpr int kTensorSizeV3 = kTensorSizeV2 + kGroupPSize;  // 2342
    // Group R: as 1v1 plus team totals per column x tier x 2.
    static constexpr int kGroupRSize   = 4 * 6 * 38 + 4 * 6 * 15 + 4 * 6 * 6 + 6 + 36;  // 1458
    static constexpr int kTensorSizeV4 = kTensorSizeV3 + kGroupRSize;                   // 3800
#ifdef PRO_YAMS_RACE_EXPERIMENT
    static constexpr int kTensorSize   = kTensorSizeV4;                // latest
#else
    static constexpr int kTensorSize   = kTensorSizeV3;                // latest
#endif
    static constexpr int kNumPairings = 4;

    // Canonical view (relative to active player): canonical[0]=Active,
    // [1]=NextOpp, [2]=Teammate, [3]=PrevOpp. The four pairings are the
    // cross product {Active, Teammate} × {NextOpp, PrevOpp}, in this order:
    //   (Active, NextOpp), (Active, PrevOpp),
    //   (Teammate, NextOpp), (Teammate, PrevOpp).
    static constexpr int kCanonicalPairingT0[kNumPairings] = {0, 0, 2, 2};
    static constexpr int kCanonicalPairingT1[kNumPairings] = {1, 3, 1, 3};
};

// Contract validation
static_assert(Yams1v1::are_teammates(0, 0) && Yams1v1::are_teammates(1, 1),
              "Yams1v1: self must be teammate of self");
static_assert(!Yams1v1::are_teammates(0, 1),
              "Yams1v1: distinct players are not teammates");

static_assert(Yams2v2::are_teammates(0, 0) && Yams2v2::are_teammates(1, 1) &&
              Yams2v2::are_teammates(2, 2) && Yams2v2::are_teammates(3, 3),
              "Yams2v2: self must be teammate of self");
static_assert(Yams2v2::are_teammates(0, 2) && Yams2v2::are_teammates(2, 0),
              "Yams2v2: P0 and P2 are teammates");
static_assert(Yams2v2::are_teammates(1, 3) && Yams2v2::are_teammates(3, 1),
              "Yams2v2: P1 and P3 are teammates");
static_assert(!Yams2v2::are_teammates(0, 1) && !Yams2v2::are_teammates(0, 3) &&
              !Yams2v2::are_teammates(1, 2) && !Yams2v2::are_teammates(2, 3),
              "Yams2v2: cross-team pairs are not teammates");

// ---------------------------------------------------------------------------
// Tensor versioning (append-only). A newer version keeps every older feature
// at its original offset and appends new groups at the end, so the older layout
// is a byte-exact prefix of the newer one. generate_tensor always emits the
// LATEST layout (Traits::kTensorSize); a consumer trained on an older version
// reads the first tensor_size_for_version(version) columns of each row. This is
// what lets a distillation teacher on version N supervise a student on version
// M >= N without a second tensor generation.
// ---------------------------------------------------------------------------
constexpr int kTensorVersionV1     = 1;   // original 986/2126 layout
constexpr int kTensorVersionV2     = 2;   // + Group G (SS/LS interlock features)
constexpr int kTensorVersionV3     = 3;   // 1v1: experimental DP risk features; 2v2: Group P poison risk
constexpr int kTensorVersionV4     = 4;   // experimental 1v1 integrated duel moments
constexpr int kTensorVersionV5 = 5;  // exact one-turn high-score flexibility
constexpr int kTensorVersionV6 = 6;  // 1v1: V4 + Group P poison risk (no V5)
constexpr int kTensorVersionV7 = 7;  // 1v1: V6 + Group R race inputs
#ifdef PRO_YAMS_RACE_EXPERIMENT
constexpr int kTensorVersionLatest = kTensorVersionV7;
#elif defined(PRO_YAMS_POISON_1V1_EXPERIMENT)
constexpr int kTensorVersionLatest = kTensorVersionV6;
#elif defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
constexpr int kTensorVersionLatest = kTensorVersionV5;
#elif defined(PRO_YAMS_DP_DUEL_EXPERIMENT)
constexpr int kTensorVersionLatest = kTensorVersionV4;
#elif defined(PRO_YAMS_DP_RISK_EXPERIMENT)
constexpr int kTensorVersionLatest = kTensorVersionV3;
#else
constexpr int kTensorVersionLatest = kTensorVersionV2;
#endif

constexpr int latest_tensor_version_for_game(int game_variant) {
#ifdef PRO_YAMS_RACE_EXPERIMENT
    return game_variant == 2 ? kTensorVersionV4 : kTensorVersionLatest;
#else
    return game_variant == 2 ? kTensorVersionV3 : kTensorVersionLatest;
#endif
}

/// Number of leading columns occupied by `version`'s layout for this variant.
/// Versions at/above the latest map to the full current size.
template <typename Traits>
constexpr int tensor_size_for_version(int version) {
    if constexpr (Traits::kNumPlayers == 4) {
        if (version == kTensorVersionV3) return Traits::kTensorSizeV3;
    }
    if constexpr (Traits::kNumPlayers == 2) {
        if (version == kTensorVersionV6)
            return Traits::kTensorSize < Traits::kTensorSizeV6
                ? Traits::kTensorSize : Traits::kTensorSizeV6;
        if (version == kTensorVersionV5)
            return Traits::kTensorSize < Traits::kTensorSizeV5
                ? Traits::kTensorSize : Traits::kTensorSizeV5;
        if (version == kTensorVersionV4)
            return Traits::kTensorSize < Traits::kTensorSizeV4
                ? Traits::kTensorSize : Traits::kTensorSizeV4;
        if (version == kTensorVersionV3)
            return Traits::kTensorSize < Traits::kTensorSizeV3
                ? Traits::kTensorSize : Traits::kTensorSizeV3;
    }
    return (version <= kTensorVersionV1) ? Traits::kTensorSizeV1
         : (version == kTensorVersionV2) ? Traits::kTensorSizeV2 : Traits::kTensorSize;
}

/// True iff `(tensor_version, input_size)` is a valid append-only prefix of
/// the current build's tensor layout for `Traits`. Rejects:
///   - versions outside `[kTensorVersionV1, latest_tensor_version_for_game(...)]`
///   - widths wider than `Traits::kTensorSize`
///   - incompatible sibling branches off 1v1 V4 (V5 turn-flexibility in a V6
///     Group P build, or V6 in a V5 build)
///   - inconsistent `(tensor_version, input_size)` pairs
template <typename Traits>
constexpr bool is_compatible_tensor_layout(int tensor_version, int input_size) {
    constexpr int kGameVariant = (Traits::kNumPlayers == 4) ? 2 : 1;
    constexpr int kLatestVersion = latest_tensor_version_for_game(kGameVariant);
    if (tensor_version < kTensorVersionV1 || tensor_version > kLatestVersion) {
        return false;
    }
    if (input_size > Traits::kTensorSize) {
        return false;
    }
    if constexpr (Traits::kNumPlayers == 2) {
        // 1v1 V5 (turn flexibility) and V6 (Group P) are incompatible sibling
        // branches off V4 — neither is a prefix of the other.
        if (kLatestVersion >= kTensorVersionV6 && tensor_version == kTensorVersionV5) {
            return false;
        }
        if (kLatestVersion == kTensorVersionV5 && tensor_version == kTensorVersionV6) {
            return false;
        }
    }
    return input_size == tensor_size_for_version<Traits>(tensor_version);
}

/// True iff `input_size` matches a valid compatible ancestor layout width for
/// `Traits` in the current build (e.g. for 1v1 V6: V1, V2, V3, V4, V6 — NOT V5;
/// for 1v1 V5: V1, V2, V3, V4, V5; for 2v2: V1, V2, V3).
template <typename Traits>
constexpr bool is_compatible_input_width(int input_size) {
    constexpr int kGameVariant = (Traits::kNumPlayers == 4) ? 2 : 1;
    constexpr int kLatestVersion = latest_tensor_version_for_game(kGameVariant);
    for (int v = kTensorVersionV1; v <= kLatestVersion; ++v) {
        if (is_compatible_tensor_layout<Traits>(v, input_size)) {
            return true;
        }
    }
    return false;
}
