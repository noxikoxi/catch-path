#include <iostream>
#include "CLI/CLI.hpp"
#include "config.h"
#include "engine_init.h"
#include "mcts.h"
#include "nn.h"
#include "transposition_table_mcts.h"
#include "uci.h"

int main(const int argc, char** argv) {
    torch::jit::setGraphExecutorOptimize(false);
    CLI::App app{"Chess Engine NN"};

    config::debug = false;

    std::string model_path;
    std::string device_type = "auto";
    int batch_size = 64;
    int tree_mb = 1024;

    app.add_option("-m,--model", model_path, "Path to model.pt")
        ->required()
        ->check(CLI::ExistingFile);
    app.add_option("-d,--device", device_type, "Device: auto, cpu, or cuda")->default_val("auto");
    app.add_option("--batch_size", batch_size, "Batch size")
        ->default_val(64)
        ->check(CLI::PositiveNumber);
    app.add_option("--max_mb_tree", tree_mb, "Max memory in mb for storing game nodes")
        ->default_val(1024)
        ->check(CLI::PositiveNumber);;

    CLI11_PARSE(app, argc, argv);

    // NN singleton initialization
    nn::ChessNet::init(batch_size);
    // MCTS tables init
    mcts::init(batch_size);
    // NodePool resize
    mcts::current_pool->resize(tree_mb);
    mcts::next_pool->resize(tree_mb);

    torch::Device device(torch::kCPU);

    if (device_type == "cuda" || (device_type == "auto" && torch::cuda::is_available())) {
        if (torch::cuda::is_available()) {
            device = torch::Device(torch::kCUDA);
            std::cout << "info string Using GPU (CUDA)" << std::endl;
        } else if (device_type == "cuda") {
            std::cerr << "Error: CUDA requested but not available! Falling back to CPU." << std::endl;
        }
    } else {
        std::cout << "info string Using CPU" << std::endl;
    }

    std::cout << "info string Using Batch Size " << batch_size << std::endl;

    Engine::init();
    config::name = "ChessEngine mcts";

    if (!nn::ChessNet::instance->load_model(model_path, device)) {
        return 1;
    }

    auto nn_reset = [] {
        std::cout << "info string NN Engine Reset" << std::endl;
        mcts::current_pool->clear();
        mcts::next_pool->clear();
    };
    auto hash_option = [](const int value) {
        config::transposition_table_size = value;
        tt::table.resize(config::transposition_table_size);
    };

    nn::init_move_encoding_lut();
    nn::init_reverse_lut();

    UCIHandler uci(config::name.c_str(), config::author.c_str(), mcts::mcts_search, nn_reset, hash_option);
    uci.loop();

    return 0;
}
