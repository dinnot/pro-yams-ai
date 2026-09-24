// Native raw-score reference for the restricted two-turn Golden Rule probe.
#include <iostream>
#include "engine/solver_tables.h"
int main() {
    SolverTables tables{};
    init_solver_tables(tables);
    for (int sid=0;sid<252;++sid) {
        for (int i=0;i<5;++i) std::cout << int(tables.dice_states[sid][i]) << ',';
        for (int row=0;row<13;++row)
            std::cout << int(tables.dice_score[sid][row]) << (row==12?'\n':',');
    }
}
