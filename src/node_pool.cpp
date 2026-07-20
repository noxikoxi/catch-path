#include <stdexcept>
#include "node_pool.h"

#include <iostream>

namespace mcts {
    float Node::get_q() const  {
        if (is_terminal){ return value_sum; }
        return visits > 0 ? value_sum / visits : 0.0f;
    }

    int32_t NodePool::claim_nodes(const size_t count) {
        if (current_size + count >= max_size) {
            return -1; // Tree is full, no more space for full batch
        }
        const auto first_idx = static_cast<int32_t>(current_size);
        current_size += count;
        return first_idx;
    }

    void NodePool::resize(const size_t mb_size) {
        delete[] nodes;
        max_size = (mb_size * 1024 * 1024) / sizeof(Node);
        current_size = 0;
        nodes = new Node[max_size];
        std::cout << "Changed max Nodes in NodePool: " << max_size << ", which is " << mb_size << " mb" << std::endl;
    }

    void copy_subtree(const int32_t old_idx, const NodePool& old_pool,
                      const int32_t new_idx, NodePool& new_pool) {
        // Copy data
        new_pool.nodes[new_idx] = old_pool.nodes[old_idx];

        // If Node has children, they need to be allocated
        if (const auto num_children = old_pool.nodes[old_idx].num_children; num_children > 0) {
            const auto new_children_start = new_pool.claim_nodes(num_children);

            // Pool full: keep this node a consistent leaf instead of leaving
            // num_children > 0 with first_child_idx = -1.
            if (new_children_start == -1) {
                new_pool.nodes[new_idx].num_children = 0;
                new_pool.nodes[new_idx].first_child_idx = -1;
                return;
            }

            // New pointers
            new_pool.nodes[new_idx].first_child_idx = new_children_start;

            // Recursive copy for each child
            for (U16 i = 0; i < num_children; ++i) {
                const auto old_child_idx = old_pool.nodes[old_idx].first_child_idx + i;
                const auto new_child_idx = new_children_start + i;

                copy_subtree(old_child_idx, old_pool, new_child_idx, new_pool);

                // Update parent idx
                new_pool.nodes[new_child_idx].parent_idx = new_idx;
            }
        }
    }
}
