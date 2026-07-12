import argparse
import struct
import time
import os
import pathlib
import chess.pgn
from src.nn.encoder import to_bitboard_table, encode_move_73, build_physical_mapping

MOVES_GATHER_MAP, UCI_LIST = build_physical_mapping()
REVERSE_MOVES_MAPPING = {}
for idx, calculated_value in enumerate(MOVES_GATHER_MAP):
    REVERSE_MOVES_MAPPING[calculated_value] = idx

class PGNParser:
    def __init__(self, pgn_path: pathlib.Path):
        self.pgn_path = pgn_path

        if not self.pgn_path.exists():
            raise FileNotFoundError(f"File not found: {self.pgn_path}")

        if self.pgn_path.suffix != '.pgn':
            print(f"Warning: File {self.pgn_path.name} is not in pgn format.")

    def parse_and_export(self, output_path: pathlib.Path):
        total_size = os.path.getsize(self.pgn_path)
        start_time = time.time()

        output_path.mkdir(parents=True, exist_ok=True)
        moves_output_file = output_path / "moves_mapping.txt"
        cpp_file = output_path / "73_to_prediction_idx_mapping.cpp"
        with open(moves_output_file, "w", encoding="utf-8") as f:
            f.write("// List of all physically possible chess moves from net\n")

            for i, move in enumerate(UCI_LIST):
                f.write(f'{i} : {move}\n')
        print(f"UCI Moves list file saved at: {moves_output_file}")

        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write("// Mapping: [Calculated idx 73*64] -> [Idx in prediction policy 1858]\n")
            f.write("// Value -1 means impossible move\n")
            f.write("const int global_to_policy_idx[4672] = {\n")
            for i in range(4672):
                val = REVERSE_MOVES_MAPPING.get(i, -1)
                f.write(f"{val:>4}")

                if i < 4671:
                    f.write(",")
                if (i + 1) % 12 == 0:
                    f.write("\n")

            f.write("\n};")
        print(f"Mapping C++ saved to: {cpp_file}")

        with open(output_path / "data.bin", "ab") as output_file:
            position_counter = 0
            game_counter = 0

            with open(self.pgn_path, "r", encoding="latin-1") as input_file :
                while True:
                    game = chess.pgn.read_game(input_file)
                    if game is None:
                        break

                    # Game result for Value Head
                    result_str = game.headers.get("Result", "*")
                    game_result = 0.0
                    if result_str == "1-0":
                        game_result = 1.0
                    elif result_str == "0-1":
                        game_result = -1.0

                    board = game.board()
                    for move in game.mainline_moves():
                        if board.turn == chess.BLACK:
                            # Flip move if Black turn
                            mirrored_from = chess.square_mirror(move.from_square)
                            mirrored_to = chess.square_mirror(move.to_square)
                            network_move = chess.Move(mirrored_from, mirrored_to, move.promotion)
                        else:
                            network_move = move

                        # Prepare data
                        x_data = to_bitboard_table(board)
                        y_policy = encode_move_73(network_move)
                        y_value = game_result if board.turn == chess.WHITE else -game_result

                        # Write to file
                        output_file.write(x_data.tobytes())  # 1216 bytes
                        output_file.write(struct.pack('<H', y_policy))  # 2 bytes (uint16)
                        output_file.write(struct.pack('<f', y_value))  # 4 bytes (float32)

                        position_counter += 1
                        board.push(move)

                    game_counter += 1
                    if (game_counter % 200) == 0:
                        # Calculate progress
                        current_pos = input_file.tell()
                        elapsed = time.time() - start_time
                        progress = current_pos / total_size

                        # Speed and ETA
                        pos_per_sec = position_counter / elapsed if elapsed > 0 else 0
                        eta_seconds = (elapsed / progress) - elapsed if progress > 0 else 0
                        eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))

                        print(f"[{progress:>6.2%}] Games: {game_counter} | "
                              f"Pos: {position_counter} | "
                              f"{pos_per_sec:>6.0f} pos/s | "
                              f"ETA: {eta_str}")

            print(f"\nFinished! Total positions: {position_counter} in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PGN to binary format converter")
    parser.add_argument("pgn_path", help="Filepath to PGN", type=pathlib.Path)
    parser.add_argument("output_dir_path", help="Path to output directory", type=pathlib.Path)

    args = parser.parse_args()

    try:
        pgn_parser = PGNParser(args.pgn_path)
        print(f"Starting export to {args.output_dir_path}...")
        pgn_parser.parse_and_export(args.output_dir_path)
        print("Export finished successfully.")
    except Exception as e:
        print(f"Error during export: {e}")
