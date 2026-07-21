// ===========================================================================
// prob_tables_dump — T58 (pro-yams TS tensor port) support data.
//
// tensor.cc's Group C feature ("1-turn non-scratch probability") always reads
// PrecomputedTables.prob_tables.{prob_2rolls,prob_3rolls}_compound[row][thresh][1]
// — a FIXED index 1 on the third dimension, for every row (0-12) and
// threshold (0-100). Rather than re-derive the underlying optimal-holding
// dice-roll combinatorics in TypeScript (a real risk of subtle mismatch),
// this dumps exactly those (row, threshold) -> probability entries the
// tensor generator actually consumes, as a small static lookup table.
// ===========================================================================

#include <fstream>
#include <iostream>

#include <nlohmann/json.hpp>

#include "engine/constants.h"
#include "solver/precomputed_tables.h"

using json = nlohmann::ordered_json;

int main(int argc, char** argv) {
    std::string out_path = (argc > 1) ? argv[1] : "prob_tables.json";

    PrecomputedTables tables;
    init_precomputed_tables(tables);

    json j;
    j["note"] = "prob_{2,3}rolls_compound[row][threshold][T=1] — the fixed slice "
                "tensor.cc's Group C ('p_one') feature reads. row 0-12 matches "
                "kNumRows order (1s..6s, SS, LS, FH, K, STR, U8, Y); threshold 0-100.";
    json rolls2 = json::array();
    json rolls3 = json::array();
    for (int row = 0; row < kNumRows; ++row) {
        json r2 = json::array();
        json r3 = json::array();
        for (int thresh = 0; thresh <= 100; ++thresh) {
            r2.push_back(tables.prob_tables.prob_2rolls_compound[row][thresh][1]);
            r3.push_back(tables.prob_tables.prob_3rolls_compound[row][thresh][1]);
        }
        rolls2.push_back(r2);
        rolls3.push_back(r3);
    }
    j["prob_2rolls"] = rolls2;
    j["prob_3rolls"] = rolls3;

    std::ofstream ofs(out_path);
    ofs << j.dump();
    std::cout << "Wrote " << out_path << " (" << kNumRows << " rows x 101 thresholds x 2 tables)\n";
    return 0;
}
