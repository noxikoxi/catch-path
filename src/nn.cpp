#include <ostream>
#include <torch/script.h>
#include <iostream>
#include "nn.h"
#include "config.h"
#include "io.h"

namespace nn {
    struct MoveDisplay {
        std::string move_str;
        float score;
    };

    void print_results_table(std::ostream& os, const std::string& title, const float value, const std::vector<MoveDisplay>& top_moves, const int n_moves=0) {
        os << title << "\n";
        os << "Position Evaluation (Value): " << std::fixed << std::setprecision(4) << value << "\n";
        os << "Top Candidates:\n";

        size_t display_count = top_moves.size();
        if (n_moves > 0) {
            display_count = std::min(display_count, static_cast<size_t>(n_moves));
        }

        for (size_t i = 0; i < display_count; ++i) {
            os << "  " << std::setw(2) << i + 1 << ". "
               << std::setw(8) << top_moves[i].move_str
               << " (score: " << std::setw(8) << top_moves[i].score << ")\n";
        }
        os << "------------------------------\n";
    }

    std::ostream& operator<<(std::ostream& os, const RawPrediction& pred) {
        std::vector<MoveDisplay> display_list;

        const auto flattened = pred.policy.cpu().flatten();
        const int k = std::min<int>(10, flattened.size(0));
        auto [values, indices] = flattened.topk(k);

        const auto v_ptr = values.data_ptr<float>();
        const auto i_ptr = indices.data_ptr<int64_t>();

        for (int i = 0; i < k; ++i) {
            auto parts = process_move_73(static_cast<int>(i_ptr[i]));

            if (pred.flipped) {
                parts.from ^= 56;
                parts.to ^= 56;
            }

            display_list.push_back({move_to_str(parts), v_ptr[i]});
        }
        print_results_table(os, "Raw Predictions", pred.value, display_list);
        return os;
    }

    std::ostream& operator<<(std::ostream& os, const Prediction& pred) {
        std::vector<MoveDisplay> display_list;

        // Create a temporary copy to avoid modifying the original Prediction
        std::vector sorted_policy(
            pred.legal_policy.begin(),
            pred.legal_policy.begin() + pred.n_moves // only legal moves
        );

        // Sort descending by probability
        std::ranges::sort(sorted_policy, [](const auto& a, const auto& b) {
            return a.second > b.second;
        });

        for (const auto&[move, move_pred] : sorted_policy) {
            display_list.push_back({moves::to_string(move), move_pred});
        }

        print_results_table(os, "Legal Filtered Predictions", pred.value, display_list, 10);
        return os;
    }

    bool ChessNet::load_model(const std::filesystem::path &path, const torch::Device device) {
        try {
            model = torch::jit::load(path.string(), device);

            if (model.hasattr("gather_map")) {
                if (const at::Tensor current_map = model.attr("gather_map").toTensor(); current_map.scalar_type() != torch::kLong) {
                    std::cout << "Fixing gather_map type from Float to Long..." << std::endl;
                    const at::Tensor fixed_map = current_map.to(torch::kLong);
                    model.setattr("gather_map", fixed_map);
                }
            }

            // Evaluation mode
            model.eval();
            loaded = true;
            this->device = device;

            // Logs
            if (config::debug) {
                std::cout << "Loaded model architecture:\n";
                for (const auto& param : model.named_parameters()) {
                    std::cout << param.name
                              << " | shape: " << param.value.sizes()
                              << " | dtype: " << param.value.dtype()
                              << std::endl;
                }
            }
            int64_t total_params = 0;
            for (const auto& param : model.parameters()) {
                total_params += param.numel();
            }
            std::cout << "Total params: " << total_params << std::endl;

            return true;
        }
        catch (const c10::Error& e) {
            std::cerr << "Error loading the model: " << e.msg() << std::endl;
            return false;
        }
    }

    RawPrediction ChessNet::raw_predict(const Board &board) {
        const auto input = board_to_tensor(board).to(device);

        torch::NoGradGuard no_grad;

        // Forward Pass
        const std::vector<torch::jit::IValue> inputs = { input };
        const auto output_tuple = model.forward(inputs).toTuple();

        const at::Tensor value_tensor = output_tuple->elements()[1].toTensor();

        return {
            output_tuple->elements()[0].toTensor(),
            value_tensor.item<float>(),
            board.color_to_move == BLACK
        };

    }

    // Returns only legal moves with score
    Prediction ChessNet::predict(Board &board) {
        auto [policy_tensor, value, flip] = raw_predict(board);
        auto legal_moves = moves::MoveList();
        Prediction res{};

        moves::generate_legal_moves(board, legal_moves);

        if (legal_moves.size() == 0) {
            res.value = board.is_in_check() ? -1.0f : 0.0f;
            res.n_moves = 0;
            return res;
        }

        const auto cpu_policy = policy_tensor.to(torch::kCPU).flatten();
        const auto* policy_data = cpu_policy.data_ptr<float>();

        res.value = value;
        res.n_moves = legal_moves.size();
        for (int i = 0; i < legal_moves.size(); ++i) {
            const auto move = legal_moves.moves[i];
            int idx;
            if (flip) {
                const auto mirrored_move = moves::mirror_move(move);
                idx = get_net_move_index_73(mirrored_move);
            } else {
                idx = get_net_move_index_73(move);
            }
            float logit = policy_data[idx];
            res.legal_policy[i] = {move, logit};
        }

        softmax_policy(res);

        return res;
    }

    std::span<const Prediction> ChessNet::predict_batch(const std::span<Board* const> boards, const int count) {
        // Stack all board tensors
        auto input = torch::zeros({count, 19, 8, 8});
        for (int i = 0; i < count; ++i) {
            input[i] = board_to_tensor(*boards[i]).squeeze(0); // Delete batch dimension
        }

        input = input.to(device);
        torch::NoGradGuard no_grad;

        const std::vector<torch::jit::IValue> inputs = { input };
        const auto output = model.forward(inputs).toTuple();

        const at::Tensor policy_batch = output->elements()[0].toTensor().to(torch::kCPU); // [count, moves_dim]
        const at::Tensor value_batch  = output->elements()[1].toTensor().to(torch::kCPU); // [count, 1]

        for (int i = 0; i < count; ++i) {
            Prediction res{};
            auto legal_moves = moves::MoveList();
            moves::generate_legal_moves(*boards[i], legal_moves);

            if (legal_moves.size() == 0) {
                res.value = boards[i]->is_in_check() ? -10.0f : 0.0f;
                res.n_moves = 0;
                predictions[i] = res;
                continue;
            }

            res.value = value_batch[i].item<float>();
            res.n_moves = legal_moves.size();

            const bool flip = boards[i]->color_to_move == BLACK;

            const auto* policy_data = policy_batch[i].data_ptr<float>();
            for (int j = 0; j < legal_moves.size(); ++j) {
                const auto move = legal_moves.moves[j];
                int idx;
                if (flip) {
                    const auto mirrored_move = moves::mirror_move(move);
                    idx = get_net_move_index_73(mirrored_move);
                } else {
                    idx = get_net_move_index_73(move);
                }
                res.legal_policy[j] = { move, policy_data[idx] };
            }

            softmax_policy(res);
            predictions[i] = res;
        }
        return {predictions.get(), static_cast<size_t>(count)};
    }
}
