#ifndef TRANSPOSITION_TABLE_NN_H
#define TRANSPOSITION_TABLE_NN_H

#include "io.h"
#include "moves.h"
#include "types.h"

struct TTEntry {
    U64 key;
    float position_score;
    alignas(64) std::array<std::pair<moves::Move, float>, config::MAX_LEGAL_MOVES> move_probabilities;
    size_t n_moves;
};

class TranspositionTable {
    TTEntry* table;
    size_t size;
public:
    explicit TranspositionTable(size_t mb_size);
    ~TranspositionTable();

    void clear() const;
    void store(U64 key, nn::Prediction& pred) const;
    void resize(size_t mb_size);

    bool get(U64 key, nn::Prediction& out_pred) const;
};

namespace tt {
    extern TranspositionTable table;
}

#endif // TRANSPOSITION_TABLE_NN_H