# ♟️ ChessEngine — MCTS/NN (catch-path)

This repository contains the neural-network-guided search engine for the ChessEngine project (developed as part of a Master's thesis): a **Monte Carlo Tree Search** (AlphaZero-style) guided by a residual convolutional network trained on human games, running on LibTorch.

Board representation, move generation, and the UCI protocol live in the separate [`catch-chess-core`](https://github.com/noxikoxi/catch-chess-core) repository — this repo only implements the search, the network, and the training pipeline on top of it.

---

## 🔗 Relationship to catch-chess-core

The core engine is vendored as a git submodule at `.engine_core` and consumed as a Bazel module override:

```python
# MODULE.bazel
bazel_dep(name = "catch_chess_core", version = "1.0")
local_path_override(
    module_name = "catch_chess_core",
    path = "./.engine_core",
)
```

`.bazelrc` and `.bazelversion` are symlinked from `.engine_core/` so both repos always build with the same toolchain and Bazel version.

Because of the submodule, clone with:

```bash
git clone --recurse-submodules git@github.com:noxikoxi/catch-path.git
# or, if already cloned:
git submodule update --init --recursive
```

---

## 🛠 System Requirements

### Bazel
The project strictly requires **Bazel version `8.5.1`** (defined in `.bazelversion`). Using [Bazelisk](https://github.com/bazelbuild/bazelisk) is highly recommended as it will automatically fetch and use the correct version.

### Compiler
- **Linux / macOS:** Clang (configured automatically via `.bazelrc`).
- **Windows:** Clang-cl / MSVC.

### LibTorch
The C++ engine links against LibTorch. Its location is resolved by `extensions.bzl` in this order:
1. `LIBTORCH_PATH` environment variable, if set.
2. On macOS: the prefix of Homebrew's `pytorch` formula (`brew install pytorch`), which ships the LibTorch C++ library.
3. On Linux: `/opt/libtorch` — download a `libtorch-cxx11-abi-shared-with-deps-*.zip` build from [pytorch.org](https://pytorch.org/get-started/locally/) and extract it there (CPU or CUDA build, matching your setup).

CUDA is picked up automatically on Linux if `libtorch_cuda.so` is present; macOS builds are CPU-only (no CUDA on Apple Silicon).

### Python
Bazel automatically fetches Python **3.13** via `rules_python`, along with the pinned dependencies in `requirements_lock.txt` (used for the training scripts, not the C++ engine).

---

## 🏗️ Project Structure

- **`nn_lib` (cc_library):** MCTS search, the `ChessNet` LibTorch wrapper, board-to-tensor encoding, node pool, and the NN prediction cache (`mcts.cpp`, `nn.cpp`, `io.cpp`, `node_pool.cpp`, `transposition_table_mcts.cpp`). Links against `@catch_chess_core//src:engine_core` and `@libtorch`.
- **`chess_engine_nn` (cc_binary):** The UCI entry point (`main_nn.cpp`). Wires `nn_lib`'s MCTS search into core's `UCIHandler`.
- **`src/*.py`:** the training pipeline (see below).

---

## 🚀 Building & Running

```bash
bazel build //...
```

```bash
./bazel-bin/src/chess_engine_nn --model weights/small.pt
```

The engine speaks UCI and can be plugged into any chess GUI (e.g. Arena, CuteChess).

| Flag                | Description                                | Default |
|----------------------|--------------------------------------------|---------|
| `-m, --model <path>` | **[required]** Path to a `.pt` model file  | —       |
| `-d, --device <type>`| Compute device: `auto`, `cpu`, `cuda`      | `auto`  |
| `--batch_size <n>`   | NN evaluation batch size                   | `64`    |
| `--max_mb_tree <n>`  | Max memory (MB) for MCTS tree nodes        | `1024`  |

Three checkpoints of increasing size are checked in under `weights/` (`small.pt`, `medium.pt`, `large.pt`).

---

## 🧪 Testing

```bash
# Run all tests
bazel test //...

# Play-out sanity tests (mate-in-one / defend-mate-in-one positions, using weights/small.pt)
bazel test //tests:play_test_mcts

# LibTorch install sanity check
bazel test //tests:libtorch_check

# Move-encoding round-trip tests (Python)
bazel test //tests:nn_encoding
```

---

## 🧠 Training pipeline

```
PGN → [pgn_filter] → filtered PGN → [pgn_parser] → data.bin → [nn.py] → model.pt
```

1. **`pgn_filter`** — filters PGN files down to games between players above a given ELO, and merges multiple files into one.
   ```bash
   bazel run //src:pgn_filter -- <in1.pgn> [in2.pgn ...] <out.pgn> --min-elo 2400 --max-games-per-file 10000
   ```
2. **`pgn_parser`** — converts a filtered PGN into the binary `data.bin` format the data loader consumes (plus a move-index mapping).
   ```bash
   bazel run //src:pgn_parser -- <filtered.pgn> <output_dir>
   ```
3. **`nn`** — trains the network on `data.bin`, checkpointing `best_model.pt` / `final_model.pt` plus training/test loss curves.
   ```bash
   bazel run //src:nn -- --dataset_path <output_dir>/data.bin [--blocks 10] [--channels 256] [--iterations 50000]
   ```

### Network architecture

`ChessNet` is an AlphaZero-style residual network:
- **Input:** 20 binary `8×8` planes (piece placement, castling rights, en passant, side to move, ...).
- **Trunk:** `N` residual blocks (default 10, `--blocks`), `--channels` convolutional channels each (default 256), with an optional Squeeze-and-Excitation variant (`--use_se`).
- **Policy head:** predicts a move — 4672 raw AlphaZero-style `(square, direction/underpromotion)` logits, filtered down to the 1858 moves that are physically representable.
- **Value head:** predicts the position's evaluation in `[-1, 1]` (Tanh).

See `src/nn.py` for the full model and training loop.

---

## 🔗 Useful Links

- [Bazel Documentation](https://bazel.build/docs)
- [Bazelisk — Bazel version manager](https://github.com/bazelbuild/bazelisk)
- [PyTorch / LibTorch downloads](https://pytorch.org/get-started/locally/)
- [UCI Protocol Specification](https://www.chessprogramming.org/UCI)
- [catch-chess-core](https://github.com/noxikoxi/catch-chess-core)
