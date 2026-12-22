# ♟️ CatchPath (`catch-path`)

An AlphaZero-style **C++23 / LibTorch** chess engine developed as part of the Master's thesis *"Implementation and Comparative Analysis of Chess Algorithms"*: **Monte Carlo Tree Search (MCTS)** guided by a residual convolutional neural network trained on human games, together with the full Python training pipeline.

> **Note:** This repository is the neural/MCTS research engine from the thesis (maintained as-is). For the stronger, actively developed classical engine, see [`catch-mate`](https://github.com/noxikoxi/catch-mate).

Board representation, move generation, the UCI protocol, and the terminal UI live in the separate [`catch-chess-core`](https://github.com/noxikoxi/catch-chess-core) repository — this repo implements MCTS, LibTorch inference, and the training pipeline on top of it.

---

## 🧭 Project Ecosystem

| Repository | Role |
|---|---|
| **[`catch-chess-core`](https://github.com/noxikoxi/catch-chess-core)** | Shared C++23 core: bitboards, move generation, hashing, UCI, Perft, bench, FTXUI terminal UI. |
| **[`catch-mate`](https://github.com/noxikoxi/catch-mate)** | Classical alpha-beta chess engine (Negamax + PVS, Lazy SMP, PeSTO-based eval, pondering). |
| **[`catch-path`](https://github.com/noxikoxi/catch-path)** *(this repo)* | AlphaZero-style MCTS + residual CNN engine (LibTorch) with a Python training pipeline. |

---

## 🔗 Relationship to `catch-chess-core`

The core library is vendored as a git submodule at `.engine_core` and consumed as a Bazel module override (`MODULE.bazel`). `.bazelrc` and `.bazelversion` are symlinked from `.engine_core/` so both repositories always build with the same toolchain and Bazel version.

Clone with submodules initialized:

```bash
git clone --recurse-submodules https://github.com/noxikoxi/catch-path.git
# or, if already cloned:
git submodule update --init --recursive
```

> **Windows Note:** Because `.bazelrc` and `.bazelversion` are git symlinks, enable symlink support when cloning on Windows (requires Developer Mode or an elevated shell):
> ```powershell
> git clone -c core.symlinks=true --recurse-submodules https://github.com/noxikoxi/catch-path.git
> ```

---

## 🛠 System Requirements

### Bazel
The project requires **Bazel `8.5.1`** (pinned in `.bazelversion`). Using [Bazelisk](https://github.com/bazelbuild/bazelisk) is recommended so the right version is fetched automatically.

### Compiler & Platform Notes
- **macOS (Apple Silicon):** `.bazelrc` expects Homebrew LLVM (`brew install llvm`) and targets Apple Silicon (`-mcpu=apple-m1`). To build with Apple's system Clang instead, pass `--repo_env=CC=/usr/bin/clang`.
- **Linux (x86_64):** Clang (`CC=clang`) on a CPU supporting `BMI2` and `POPCNT` (`-mbmi2 -mpopcnt`).
- **Windows:** Clang-cl / MSVC — run Bazel inside **Developer PowerShell for VS**.

### LibTorch
The C++ engine links against LibTorch. Its location is resolved by `extensions.bzl` in this order:
1. `LIBTORCH_PATH` environment variable, if set.
2. **macOS:** Homebrew's `pytorch` formula (`brew install pytorch`), which ships the LibTorch C++ library (CPU and Apple Silicon `mps` supported).
3. **Linux:** `/opt/libtorch` — download a `libtorch-cxx11-abi-shared-with-deps-*.zip` archive from [pytorch.org](https://pytorch.org/get-started/locally/) and extract it there (CPU or CUDA build, matching your setup). CUDA is picked up automatically on Linux when `libtorch_cuda.so` is present.

### Python
Bazel automatically fetches Python **3.13** via `rules_python`, along with the pinned dependencies in `requirements_lock.txt` (used for the training scripts, not the C++ engine).

---

## 🏗️ Project Structure

- **`//src:nn_lib`** (`cc_library`): MCTS search, the `ChessNet` LibTorch wrapper, board-to-tensor encoding, node pool, and the NN prediction cache (`mcts.cpp`, `nn.cpp`, `io.cpp`, `node_pool.cpp`, `transposition_table.cpp`). Links against `@catch_chess_core//src:engine_core` and `@libtorch`.
- **`//src:chess_engine_nn`** (`cc_binary`): Entry point (`src/main.cpp`) supporting both UCI mode (with `MultiPV` and `bench`) and interactive `--tui` mode.
- **`src/*.py`**: Python training pipeline (`pgn_filter.py`, `pgn_parser.py`, `encoder.py`, `dataloader.py`, `nn.py`).

---

## 🚀 Building & Running

### Build
```bash
bazel build --config=release //src:chess_engine_nn
```

### Run in UCI mode
```bash
./bazel-bin/src/chess_engine_nn --model weights/small.pt
```

The engine speaks UCI (including `MultiPV` and `bench`) and can be plugged into any chess GUI (e.g., Nibbler, CuteChess, Arena).

| Flag | Description | Default |
|---|---|---|
| `-m, --model <path>` | **[required]** Path to a `.pt` TorchScript model file | — |
| `-d, --device <type>` | Compute device: `auto`, `cpu`, `cuda`, or `mps` | `auto` |
| `--batch_size <n>` | NN evaluation batch size | `64` |
| `--max_mb_tree <n>` | Max memory (MB) for MCTS tree nodes | `1024` |

Three checkpoints of increasing size are included under `weights/` (`small.pt`, `medium.pt`, `large.pt`).

### Play in the Terminal UI (`--tui`)
```bash
./bazel-bin/src/chess_engine_nn --model weights/small.pt --tui --movetime 1000
```
Additional TUI flags: `--black` (play as Black), `--fen "<FEN>"` (custom starting position), `--ascii` (ASCII pieces instead of Unicode glyphs).

---

## 🧪 Testing

```bash
# Run all engine & pipeline tests
bazel test //tests/...

# Play-out sanity tests (mate-in-one / defend-mate-in-one positions, using weights/small.pt)
bazel test //tests:play_test_mcts

# LibTorch install sanity check
bazel test //tests:libtorch_check

# Move-encoding round-trip tests (Python)
bazel test //tests:nn_encoding
```

---

## 🧠 Training Pipeline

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

### Network Architecture

`ChessNet` is an AlphaZero-style residual network:
- **Input:** 20 binary `8×8` planes (piece placement, castling rights, en passant, side to move, ...).
- **Trunk:** `N` residual blocks (default 10, `--blocks`), `--channels` convolutional channels each (default 256), with an optional Squeeze-and-Excitation variant (`--use_se`).
- **Policy head:** predicts a move — 4672 raw AlphaZero-style `(square, direction/underpromotion)` logits, filtered down to the 1858 moves that are physically representable.
- **Value head:** predicts the position's evaluation in `[-1, 1]` (Tanh).

See `src/nn.py` for the full model and training loop.

---

## 📄 License

Licensed under the [MIT License](LICENSE).

---

## 🔗 Useful Links

- [catch-chess-core](https://github.com/noxikoxi/catch-chess-core)
- [catch-mate](https://github.com/noxikoxi/catch-mate)
- [Bazel Documentation](https://bazel.build/docs)
- [Bazelisk — Bazel version manager](https://github.com/bazelbuild/bazelisk)
- [PyTorch / LibTorch downloads](https://pytorch.org/get-started/locally/)
- [UCI Protocol Specification](https://www.chessprogramming.org/UCI)
