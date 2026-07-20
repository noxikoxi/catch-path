#include <gtest/gtest.h>
#include "board.h"
#include "engine_init.h"
#include "moves.h"
#include "mcts.h"
#include "nn.h"
#include "search_common.h"

using namespace mcts;

class PlayTest : public ::testing::Test {
protected:
    Board board;
    void SetUp() override {
        Engine::init();
        nn::ChessNet::init(1);
        mcts::init(1);
        mcts::current_pool->resize(64);
        mcts::next_pool->resize(64);
        nn::init_move_encoding_lut();
        nn::init_reverse_lut();
        nn::ChessNet::instance->load_model("weights/small.pt", torch::Device(torch::kCPU));
        board.reset_position();
    }
};

TEST_F(PlayTest, SearchFindsMateInOne) {
    // Scholar's Mate position
    board.load_fen_position("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1");
    const moves::Move best = mcts::mcts_search(board, 0, 3000, 0);
    EXPECT_EQ(moves::to_string(best), "f3xf7");
}

TEST_F(PlayTest, SearchFindsMateInOneBlack) {
    board.load_fen_position("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 1");
    const moves::Move best = mcts::mcts_search(board, 0, 3000, 0);
    EXPECT_EQ(moves::to_string(best), "d8h4");
}

TEST_F(PlayTest, SearchFindsProtectMateInOneBlack) {
    board.load_fen_position("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR b KQkq - 0 1");
    const moves::Move best = mcts::mcts_search(board, 0, 3000, 0);
    EXPECT_EQ(moves::to_string(best), "g8f6");
}

TEST_F(PlayTest, SearchFindsProtectMateInOne) {
    board.load_fen_position("rnb1kbnr/pppp1ppp/5q2/8/4pPP1/8/PPPPP2P/RNBQKBNR w KQkq - 0 1");
    const moves::Move best = mcts::mcts_search(board, 0, 3000, 0);
    EXPECT_EQ(moves::to_string(best), "g1h3");
}

// Regression: "bench" reaches mcts_search after stop_and_join() leaves
// stop_search == true. mcts_search must reset it and actually search, rather
// than exit its loop immediately and return an unsearched move.
TEST_F(PlayTest, SearchRunsWhenStopFlagLeftSet) {
    search::stop_search = true;
    const moves::Move best = mcts::mcts_search(board, 0, 500, 0);
    EXPECT_GT(search::nodes, 0u);
    EXPECT_NE(best, 0);
}
