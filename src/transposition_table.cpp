#include "transposition_table_mcts.h"
#include <cstring>
#include "config.h"

namespace tt {
    TranspositionTable table(config::transposition_table_size);
}

TranspositionTable::TranspositionTable(const size_t mb_size) {
    size = (mb_size * 1024 * 1024) / sizeof(TTEntry);
    table = new TTEntry[size];
}

TranspositionTable::~TranspositionTable() {
    delete[] table;
}

void TranspositionTable::clear() const {
    for (size_t i = 0; i < size; i++) table[i] = TTEntry{0, 0, {}, 0};
}

void TranspositionTable::store(const U64 key, nn::Prediction& pred) const {
    TTEntry& entry = table[key % size];
    entry.key = key;
    entry.position_score = pred.value;
    entry.move_probabilities = pred.legal_policy;
    entry.n_moves = pred.n_moves;
}

void TranspositionTable::resize(const size_t mb_size) {
    delete[] table;
    size = (mb_size * 1024 * 1024) / sizeof(TTEntry);
    table = new TTEntry[size];
    clear();
}

bool TranspositionTable::get(const U64 key, nn::Prediction& out_pred) const {
    TTEntry& entry = table[key % size];
    if (entry.key == key) {
        out_pred.value = entry.position_score;
        out_pred.legal_policy = entry.move_probabilities;
        out_pred.n_moves = entry.n_moves;
        return true;
    }
    return false;
}
