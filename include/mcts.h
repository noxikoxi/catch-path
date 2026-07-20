#ifndef CHESSENGINE_MCTS_H
#define CHESSENGINE_MCTS_H

#include <vector>
#include "nn.h"
#include "moves.h"
#include "node_pool.h"

namespace mcts {

    // Leaves for batch
    inline std::vector<int32_t> leaf_nodes_idx;
    inline std::vector<Board> leaf_boards;
    inline std::vector<int> leaf_depths;
    inline std::vector<bool> from_cache;
    inline std::vector<Board*> boards_to_eval;
    inline std::vector<nn::Prediction> predictions;
    inline size_t batch_size;

    // Curiosity weight
    inline constexpr int max_cput_d = 100;
    inline float cpuct_lut[max_cput_d];
    inline constexpr float base_c_puct = 2.0f;

    inline void init(const size_t size) {
        batch_size = size;
        leaf_nodes_idx.resize(size);
        leaf_boards.resize(size);
        from_cache.resize(size);
        predictions.resize(size);
        boards_to_eval.resize(size);
        leaf_depths.resize(size);

        for(int d=0; d < max_cput_d; ++d) {
            cpuct_lut[d] = base_c_puct / std::sqrt(1.0f + d * 0.05f);
        }
        std::cout << std::format("info string initialized c_puct lut from depth {}: {} to depth {}: {}", 0, cpuct_lut[0], max_cput_d, cpuct_lut[max_cput_d - 1]) << std::endl;
    }

    // Node Pool
    extern NodePool pool_A;
    extern NodePool pool_B;
    extern NodePool* current_pool;
    extern NodePool* next_pool;

    moves::Move mcts_search(const Board &board, int max_depth, int max_time_ms, moves::Move last_move);
}

#endif //CHESSENGINE_MCTS_H