#ifndef CONFIG_H
#define CONFIG_H

#include <string>
#include "types.h"

namespace config {
    inline bool verbose = true;
    inline bool debug = false;

    // Common
    constexpr size_t MAX_LEGAL_MOVES = 256;

    // MINIMAX
    inline unsigned int transposition_table_size = 1024; // in MB
    constexpr unsigned int PAWN_HASH_TABLE_SIZE = 32768; // 2^15
    constexpr int RFP_MARGIN_BASE = 120;
    constexpr int CHECK_TIME_AFTER_NODES = 2048;

    // MCTS
    constexpr U32 MAX_NODES = 15000000;

    inline std::string author = "Tomasz Cach";
    inline std::string name = "Chess Engine v1.0";
}

#endif // CONFIG_H
