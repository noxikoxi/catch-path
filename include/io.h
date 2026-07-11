#ifndef CHESSENGINE_ENCODER_H
#define CHESSENGINE_ENCODER_H

#include <torch/torch.h>
#include "board.h"
#include "config.h"

namespace nn {
    struct RawPrediction {
        at::Tensor policy;
        float value;
        bool flipped;
    };
    struct Prediction {
        float value;
        alignas(64) std::array<std::pair<moves::Move, float>, config::MAX_LEGAL_MOVES> legal_policy;
        size_t n_moves;
    };
    struct MoveParts { int from, to, piece; };

    extern U16 move_encoding_lut[64][64][8];
    extern MoveParts index_to_move_parts[4672];

    // sq_from, sq_to, promotion_piece
    MoveParts process_move(int value);
    inline MoveParts process_move_73(const int value){return index_to_move_parts[value];}

    torch::Tensor board_to_tensor(const Board& board);
    U16 get_net_move_index(moves::Move move);
    void softmax_policy(Prediction& pred);

    inline U16 get_net_move_index_73(const moves::Move move) {
        const auto from = moves::get_from(move);
        const auto to = moves::get_to(move);
        const auto piece = moves::get_promoted_piece(moves::get_flag(move));

        // O(1) time complexity
        return move_encoding_lut[from][to][piece];
    }

    U16 calculate_move_index(int from, int to, int piece);
    inline U16 calculate_move_index(const moves::Move m) {return calculate_move_index(moves::get_from(m), moves::get_to(m), moves::get_promoted_piece(m));}

    void init_move_encoding_lut();
    void init_reverse_lut();
}

#endif //CHESSENGINE_ENCODER_H