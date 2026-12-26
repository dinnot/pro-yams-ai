#pragma once

#include "solver/precomputed_tables.h"

// Exact expected value and non-scratch probability for a cell contested by
// up to three rivals. The first index selects normal (3-roll) or Turbo
// (2-roll) turns; row is a kNumRows row, threshold is in [0, 100], and k is
// the number of rivals who each fill the same cell before us.
struct RaceTables {
    float ev[2][13][101][4];
    float p[2][13][101][4];
};

// Build the independent-cell race table. SS and LS use the raw row score
// table only; their cross-row interlock is intentionally not applied.
void build_race_tables(const PrecomputedTables& tables, RaceTables& race);
