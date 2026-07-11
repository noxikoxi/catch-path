import chess.pgn
import sys
from typing import Iterable
import pathlib
import argparse


def filter_pgn_to_pgn(input_paths: Iterable, output_path: pathlib.Path, min_elo: int, max_games_per_file: int=None):
    games_count = 0
    total_processed = 0

    with open(output_path, "w", encoding="latin-1") as pgn_out:
        for p_path in input_paths:
            if not p_path.exists():
                print(f"Warning: File {p_path} does not exist. Skipping.")
                continue

            print(f"Processing: {p_path.name}...")
            saved_from_this_file = 0

            with open(p_path, encoding="latin-1") as pgn_in:
                while True:
                    if max_games_per_file and saved_from_this_file >= max_games_per_file:
                        print(f"Reached limit of {max_games_per_file} games for {p_path.name}.")
                        break

                    game = chess.pgn.read_game(pgn_in)
                    if game is None:
                        break

                    total_processed += 1

                    w_elo = game.headers.get("WhiteElo", "0")
                    b_elo = game.headers.get("BlackElo", "0")

                    try:
                        # Both players must have min Elo
                        if int(w_elo) >= min_elo and int(b_elo) >= min_elo:
                            print(game, file=pgn_out, end="\n\n")
                            saved_from_this_file += 1
                            games_count += 1
                    except ValueError:
                        continue

            print(f"Finished file: {p_path.name}")

    return games_count, total_processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PGN Filter: Merges pgn files into one filtering min ELO")

    parser.add_argument("pgn_paths", help="Paths to pgn files", nargs='+', type=pathlib.Path)
    parser.add_argument("output_path", help="Path to output file", type=pathlib.Path)
    parser.add_argument("--min-elo", help="Minimal Elo for both players", type=int, default=2400)
    parser.add_argument("--max-games-per-file", help="Maximum number of games from single file", type=int, default=10000)

    args = parser.parse_args()

    try:
        print(f"--- Filtering started (Min Elo: {args.min_elo}, Max Games per File: {args.max_games_per_file}) ---")
        saved, total = filter_pgn_to_pgn(args.pgn_paths, args.output_path, args.min_elo, args.max_games_per_file)

        print("-" * 30)
        print(f"Processed {total} games.")
        print(f"Saved {saved} games to: {args.output_path}")

    except Exception as e:
        print(f"Critical Error: {e}")
        sys.exit(1)