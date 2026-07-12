#ifndef CHESSENGINE_NODE_POOL_H
#define CHESSENGINE_NODE_POOL_H

#include "moves.h"
#include "types.h"

namespace mcts {
    struct Node {
        // 4 bytes
        U32 visits = 0;
        int32_t parent_idx = -1;
        int32_t first_child_idx = -1;
        float terminal_value = 0.0f;
        float value_sum = 0;
        float net_p = 0.0f;

        // 2 bytes
        U16 num_children = 0;
        moves::Move move;

        // 1 byte
        bool is_terminal = false;

        // q represents knowledge (how good, in average, this position is)
        [[nodiscard]] float get_q() const;

        Node() = default;
    };

    class NodePool {
    public:
        Node* nodes;
        U32 current_size{0};
        U32 max_size{0};

        explicit NodePool(const size_t max_capacity) {
            nodes = new Node[max_capacity];
            max_size = max_capacity;
        }
        void clear() { current_size = 0; }

        Node& get_node(const U32 idx) const { return nodes[idx]; }

        void resize(size_t mb_size);
        // Returns index of the first node in a group
        int32_t claim_nodes(size_t count = 1);
    };

    void copy_subtree(int32_t old_idx, const NodePool& old_pool, int32_t new_idx, NodePool& new_pool);
}

#endif //CHESSENGINE_NODE_POOL_H