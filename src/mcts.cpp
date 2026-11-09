#include "config.h"
#include "mcts.h"
#include "transposition_table_mcts.h"
#include "search_common.h"
#include "node_pool.h"
#include <algorithm>
#include <vector>

namespace mcts {
    // Node Pool
    NodePool pool_A(config::MAX_NODES);
    NodePool pool_B(config::MAX_NODES);
    NodePool* current_pool = &pool_A;
    NodePool* next_pool = &pool_B;

    // Reduction of parent q when selecting children
    constexpr float fpu_reduction = 0.4f;

    // Discount value, [non_terminal_node, terminal_nodes]
    constexpr float discounts[] = {0.001f, 0.005f};

    // Global state for tree reuse
    int32_t root_idx = -1;

    int32_t get_most_visited_node_idx(const int32_t root_node_idx) {
        if (root_node_idx < 0 || root_node_idx >= static_cast<int32_t>(current_pool->current_size)) {
            return -1;
        }

        const auto& root = current_pool->get_node(root_node_idx);

        if (root.num_children == 0) {
            return -1;
        }

        int32_t best_child_idx = -1;
        U32 max_visits = 0;

        for (U16 i = 0; i < root.num_children; ++i) {
            const int32_t child_idx = root.first_child_idx + i;
            const Node& child = current_pool->get_node(child_idx);

            if (best_child_idx == -1 || child.visits > max_visits) {
                max_visits = child.visits;
                best_child_idx = child_idx;
            }
        }

        return best_child_idx;
    }

    int32_t select_best_child(const int32_t parent_idx, const float c_puct) {
        const auto& parent = current_pool->get_node(parent_idx);

        // Defend against an inconsistent node (children count set but no valid
        // first_child_idx): descending it would index the pool at -1.
        if (parent.first_child_idx < 0) return -1;

        // low visit count, high probability of a move being good, high position value
        float best_score = -std::numeric_limits<float>::infinity();
        int32_t best_child_idx = -1;

        const float sqrt_n_parent = std::sqrt(static_cast<float>(parent.visits));
        const auto parent_q = parent.get_q();

        for (U16 i = 0; i < parent.num_children; ++i) {
            const int32_t child_idx = parent.first_child_idx + i;
            const auto& child = current_pool->get_node(child_idx);

            // Average position value, perspective for opponent, FPU (first play urgency)
            const float q_perspective = (child.visits > 0) ? -child.get_q() : parent_q - fpu_reduction;

            // Curiosity (to explore unvisited nodes)
            const float u_value = c_puct * child.net_p * (sqrt_n_parent / (child.visits + 1.0f));

            if (const float score = q_perspective + u_value; score > best_score) {
                best_score = score;
                best_child_idx = child_idx;
            }
        }
        return best_child_idx;
    }

    // [pv_string, length]
    std::pair<std::string, int> get_pv_string(const int32_t node_idx) {
        std::string pv;
        int len = 0;
        int32_t current_idx = node_idx;

        while (current_idx != -1) {
            const int32_t best_child_idx = get_most_visited_node_idx(current_idx);
            if (best_child_idx != -1 && current_pool->get_node(best_child_idx).visits > 0) {
                pv += moves::to_string(current_pool->get_node(best_child_idx).move, true) + " ";
                current_idx = best_child_idx;
                ++len;
            } else {
                break;
            }
        }
        return {pv, len};
    }

    std::vector<moves::Move> get_pv_moves(const int32_t node_idx) {
        std::vector<moves::Move> pv;
        for (int32_t idx = get_most_visited_node_idx(node_idx);
             idx != -1 && current_pool->get_node(idx).visits > 0;
             idx = get_most_visited_node_idx(idx)) {
            pv.push_back(current_pool->get_node(idx).move);
        }
        return pv;
    }

    // Root children ranked by visits, as statistics for search::on_info.
    search::SearchInfo make_search_info(const std::vector<int32_t>& ranked_children, const U64 nps,
                                        const long long elapsed_ms) {
        U64 total_visits = 0;
        for (const int32_t idx : ranked_children) total_visits += current_pool->get_node(idx).visits;

        search::SearchInfo info;
        info.seldepth = search::max_seldepth;
        info.nodes = search::nodes;
        info.nps = nps;
        info.time_ms = static_cast<int>(elapsed_ms);
        info.root_moves.reserve(ranked_children.size());
        for (const int32_t idx : ranked_children) {
            const Node& child = current_pool->get_node(idx);
            info.root_moves.push_back({
                child.move,
                child.visits,
                total_visits > 0 ? static_cast<float>(child.visits) / static_cast<float>(total_visits) : 0.0f,
                child.visits > 0 ? -child.get_q() : 0.0f,
                child.net_p,
            });
        }

        const Node& best = current_pool->get_node(ranked_children.front());
        info.pv = {best.move};
        for (const auto m : get_pv_moves(ranked_children.front())) info.pv.push_back(m);
        info.depth = static_cast<int>(info.pv.size());
        info.score_cp = static_cast<int>(-best.get_q() * 100);
        return info;
    }

    // Reports the root to search::on_info when a front end set it; otherwise
    // emits search::multipv UCI "info" lines, ranked by visits. Called during
    // the search (live GUI updates) and once at the end. nps uses elapsed
    // wall-clock, not max_time_ms, so it stays correct under "go infinite".
    void print_info(const int32_t root_idx,
                    const std::chrono::steady_clock::time_point start_time,
                    const int cache_hits) {
        if (!config::verbose && !search::on_info) return;

        const auto& root = current_pool->get_node(root_idx);
        if (root.num_children == 0) return;

        std::vector<int32_t> children;
        children.reserve(root.num_children);
        for (U16 i = 0; i < root.num_children; ++i)
            children.push_back(root.first_child_idx + i);
        std::sort(children.begin(), children.end(), [](const int32_t a, const int32_t b) {
            return current_pool->get_node(a).visits > current_pool->get_node(b).visits;
        });

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time).count();
        const U64 nps = elapsed_ms > 0 ? search::nodes * 1000 / elapsed_ms : 0;

        if (search::on_info) {
            search::on_info(make_search_info(children, nps, elapsed_ms));
            return;
        }

        const int n = std::clamp(search::multipv, 1, static_cast<int>(root.num_children));
        const int hit_rate = search::nodes > 0 ? static_cast<int>(cache_hits * 100 / search::nodes) : 0;

        for (int i = 0; i < n; ++i) {
            const int32_t child_idx = children[i];
            const Node& child = current_pool->get_node(child_idx);
            // continuation below child; child.move is the +1 ply prepended below
            const auto [cont, cont_len] = get_pv_string(child_idx);

            std::cout << "info depth " << (cont_len + 1)
                << " seldepth " << search::max_seldepth
                << " multipv " << (i + 1)
                << " nodes " << search::nodes << " nps " << nps
                << " score cp " << static_cast<int>(-child.get_q() * 100)
                << " pv " << moves::to_string(child.move, true) << " " << cont
                << std::endl;
        }

        std::cout << "info string cache_hit " << cache_hits
            << " hit_rate " << hit_rate << "%" << std::endl;
    }

    // PUCT (Predictor + Upper Confidence Bound tree search)
    moves::Move mcts_search(const Board &board, [[maybe_unused]] const int max_depth, const int max_time_ms, const moves::Move last_move) {
        search::nodes = 0;
        search::max_seldepth = 0;
        // "bench" reaches this via stop_and_join(), which leaves stop_search
        // true; without resetting it the loop below runs zero iterations and
        // returns an unsearched move. Idempotent on the "go" path. See negamax.
        search::stop_search = false;
        int cache_hits = 0;
        const auto start_time = std::chrono::steady_clock::now();

        auto& net = nn::ChessNet::instance;

        // Tree reuse
        if (root_idx == -1 || last_move == 0) {
            current_pool->clear();
            root_idx = current_pool->claim_nodes(1);
            auto& root = current_pool->get_node(root_idx);
            root = Node();
            root.value_sum = 1.0f;
            root.net_p = 1.0f;
        }else {
            int32_t new_root_old_idx = -1;
            const auto& old_root = current_pool->get_node(root_idx);
            // Search for the last_move in root children
            for (U16 i = 0; i < old_root.num_children; ++i) {
                const int32_t child_idx = old_root.first_child_idx + i;
                if (current_pool->get_node(child_idx).move == last_move) {
                    new_root_old_idx = child_idx;
                    break;
                }
            }
            if (new_root_old_idx != -1) {
                // Move found, prepare second node pool
                next_pool->clear();
                // Root allocate
                const auto new_root_idx = next_pool->claim_nodes(1);

                // Copy used move tree
                copy_subtree(new_root_old_idx, *current_pool, new_root_idx, *next_pool);

                next_pool->get_node(new_root_idx).parent_idx = -1;

                // Swap pools and update global root
                std::swap(current_pool, next_pool);
                root_idx = new_root_idx;
            } else {
                // Last move not found in tree
                current_pool->clear();
                root_idx = current_pool->claim_nodes(1);
                auto& root = current_pool->get_node(root_idx);
                root = Node();
                root.value_sum = 1.0f;
                root.net_p = 1.0f;
            }
        }

        constexpr auto INFO_INTERVAL = std::chrono::milliseconds(200);
        auto last_info_time = start_time;

        while (!search::stop_search && std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start_time).count() < max_time_ms) {
            int eval_count = 0;

            for (size_t b = 0; b < batch_size; ++b) {
                int32_t node_idx = root_idx;
                leaf_boards[b] = board;
                leaf_depths[b] = 0;

                // Selection
                while (current_pool->get_node(node_idx).num_children > 0) {
                    const int32_t child_idx = select_best_child(node_idx, cpuct_lut[std::min(leaf_depths[b], max_cput_d - 1)]);
                    // No valid child (e.g. NaN scores): stop here and treat the
                    // current node as the leaf instead of dereferencing -1.
                    if (child_idx == -1) break;
                    node_idx = child_idx;
                    leaf_boards[b].make_move(current_pool->nodes[node_idx].move);
                    ++leaf_depths[b];
                }

                leaf_nodes_idx[b] = node_idx;
                auto& node = current_pool->get_node(node_idx);

                if (node.is_terminal) {
                    from_cache[b] = true; // Imitate cache so it won't be sent to nn
                    predictions[b].value = node.terminal_value;
                    predictions[b].n_moves = 0;
                    continue;
                }

                // Draws dependent on game history
                if (leaf_boards[b].is_repetition(2) || leaf_boards[b].is_fifty_moves()) {
                    node.is_terminal = true;
                    node.terminal_value = 0.0f;
                    node.num_children = 0;

                    from_cache[b] = true;
                    predictions[b].value = 0.0f;
                    predictions[b].n_moves = 0;
                    continue;
                }

                // Check if position is in cache
                if (tt::table.get(leaf_boards[b].hash(), predictions[b])) {
                    // Data is now safely copied from TT into current prediction
                    from_cache[b] = true;
                    ++cache_hits;
                }else {
                    from_cache[b] = false;
                    boards_to_eval[eval_count++] = &leaf_boards[b];

                    // Virtual loss - used so next iterations would choose other node
                    node.visits += 1;
                    node.value_sum -= 1.0f;
                }
            }
            // Batch evaluation
            if (eval_count > 0) {
                const auto& batch_results = net->predict_batch(boards_to_eval, eval_count);
                int result_idx = 0;
                for (size_t b = 0; b < batch_size; ++b) {
                    if (!from_cache[b]) {
                        predictions[b] = batch_results[result_idx++];
                        tt::table.store(leaf_boards[b].hash(), predictions[b]);
                    }
                }
            }

            // Expand + Backpropagation
            for (size_t b = 0; b < batch_size; ++b) {
                auto& node = current_pool->get_node(leaf_nodes_idx[b]);
                const auto& pred = predictions[b];

                // Remove Virtual Loss
                if (!from_cache[b]) {
                    node.visits -= 1;
                    node.value_sum += 1.0f;
                }

                if (pred.n_moves == 0 && !node.is_terminal) {
                    node.is_terminal = true;
                    node.terminal_value = pred.value;
                }

                // Expand only if another leaf didn't do this in batch and node is not terminal
                if (!node.is_terminal && node.num_children == 0 && pred.n_moves > 0) {
                    const int32_t children_start_idx = current_pool->claim_nodes(pred.n_moves);
                    // If not enough memory to expand tree, return best possible move
                    if (children_start_idx == -1) {
                        search::stop_search=true;
                    }else {
                        node.first_child_idx = children_start_idx;
                        node.num_children = pred.n_moves;

                        for (size_t i = 0; i < pred.n_moves; ++i) {
                            auto& [move, prob] = pred.legal_policy[i];
                            Node& child = current_pool->nodes[children_start_idx + i];

                            child = Node();

                            child.parent_idx = leaf_nodes_idx[b];
                            child.move = move;
                            child.net_p = prob;
                        }
                    }
                }

                if (leaf_depths[b] > search::max_seldepth)
                    search::max_seldepth = leaf_depths[b];

                // Backprop
                float value = node.is_terminal ? node.terminal_value : pred.value;
                value *= std::max(0.0f, 1.0f - static_cast<float>(leaf_depths[b]) * discounts[node.is_terminal]);
                int32_t curr_idx = leaf_nodes_idx[b];
                while (curr_idx != -1) {
                    Node& n = current_pool->get_node(curr_idx);
                    ++n.visits;
                    n.value_sum += value;
                    value = -value; // Opponent perspective
                    curr_idx = n.parent_idx;
                }
            }

            search::nodes += batch_size;

            // Throttled live info for GUIs.
            const auto now = std::chrono::steady_clock::now();
            if (now - last_info_time >= INFO_INTERVAL) {
                print_info(root_idx, start_time, cache_hits);
                last_info_time = now;
            }
        }

        const auto& best_move_node = current_pool->get_node(get_most_visited_node_idx(root_idx));

        print_info(root_idx, start_time, cache_hits);

        if (config::verbose && config::debug) {
            nn::Prediction prediction;
            tt::table.get(board.hash(), prediction);
            std::cout << prediction << std::endl;
        }

        return best_move_node.move;
    }
}
