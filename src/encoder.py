import numpy as np
import chess

# For move encoding
QUEEN_DIRECTIONS = [
    (1, 0), (-1, 0), (0, 1), (0, -1),   # N S E W
    (1, 1), (1, -1), (-1, 1), (-1, -1)  # NE NW SE SW
]

KNIGHT_DELTAS = [
    (2, 1), (2, -1), (-2, 1), (-2, -1),
    (1, 2), (1, -2), (-1, 2), (-1, -2)
]

def bitboard_to_array(bb: int):
    return np.unpackbits(np.array([bb], dtype='<u8').view(np.uint8), bitorder='little').reshape(8, 8).astype(np.uint8)


def to_bitboard_table(board: chess.Board):
    """
    Returns:
        - 12 tables for each piece.
        - 4 tables for castling.
        - 1 table for en-passant square.
        - 1 table for halfmoves.
        - 1 table for 3-fold rules (1 if 2 repetitions were made, else 0)
    """
    data_tensor = np.zeros((19, 8, 8), dtype=np.uint8)

    # Instead of a color tensor, board is flipped
    if board.turn is chess.BLACK:
        board = board.mirror()

    layer_idx = 0
    # Pieces (0 - 11)
    for color in [chess.WHITE, chess.BLACK]:
        for piece in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
            bb = board.pieces_mask(piece, color)
            data_tensor[layer_idx] = bitboard_to_array(bb)
            layer_idx += 1

    # White King-side (12)
    if board.has_kingside_castling_rights(chess.WHITE): data_tensor[12] = 1
    # White Queen-side (13)
    if board.has_queenside_castling_rights(chess.WHITE): data_tensor[13] = 1
    # Black King-side (14)
    if board.has_kingside_castling_rights(chess.BLACK): data_tensor[14] = 1
    # Black Queen-side (15)
    if board.has_queenside_castling_rights(chess.BLACK): data_tensor[15] = 1

    # EN-passant (16)
    if board.ep_square is not None:
        row, col = divmod(board.ep_square, 8)
        data_tensor[16, row, col] = 1

    # Halfmoves (17)
    data_tensor[17] = min(board.halfmove_clock, 100)

    # Repetitions (18)
    if board.is_repetition(2):
        data_tensor[18] = 1

    return data_tensor


def encode_move(move: chess.Move):
    # move.from_square * 64 is in range 0 - 4096
    base_idx = move.from_square * 64 + move.to_square
    if not move.promotion or move.promotion == chess.QUEEN: # Promotion to queen by default
        return base_idx

    if move.promotion == chess.KNIGHT: return 4096 + move.to_square
    if move.promotion == chess.BISHOP: return 4160 + move.to_square
    if move.promotion == chess.ROOK:   return 4224 + move.to_square

    return base_idx # Total of 4288 possible values


def encode_move_73(move: chess.Move) -> int:
    """
    In total 73 values:
    - 56 for queen moves
    - 8 for knight moves
    - 9 for promotions
    """
    from_sq = move.from_square
    to_sq = move.to_square

    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)
    dc = chess.square_file(to_sq) - chess.square_file(from_sq)

    # Under-promotions
    if move.promotion and move.promotion != chess.QUEEN:
        promo_map = {
            chess.KNIGHT : 0,
            chess.BISHOP: 1,
            chess.ROOK : 2,
        }
        direction = dc + 1 # 0 - left, 1 - center, 2 - right
        move_idx = 64 + promo_map[move.promotion] * 3 + direction
        return from_sq * 73 + move_idx

    # Knight moves
    if (dr, dc) in KNIGHT_DELTAS:
        move_idx = 56 + KNIGHT_DELTAS.index((dr, dc))
        return from_sq * 73 + move_idx

    # Queen moves and promotion
    for dir_idx, (ddr, ddc) in enumerate(QUEEN_DIRECTIONS):
        for dist in range(1, 8):
            if dr == ddr * dist and dc == ddc * dist:
                move_idx = dir_idx * 7 + (dist-1) # 0-55
                return from_sq * 73 + move_idx

    raise ValueError(f"Cannot encode move {move}")


def build_physical_mapping(flip: bool = True):
    gather_indices = []
    uci_moves = []

    # (from_row, to_row)
    possible_promotions = {(6,7)} if flip else {(6, 7), (1, 0)}

    # Each start square
    for from_sq in range(64):
        r, c = divmod(from_sq, 8)

        # Each of 73 planes
        for move_idx in range(73):
            target_to_sq = None
            promotion = None

            if move_idx < 56:  # Queen moves (0-55)
                dir_idx = move_idx // 7
                dist = (move_idx % 7) + 1
                dr, dc = QUEEN_DIRECTIONS[dir_idx]
                tr, tc = r + dr * dist, c + dc * dist
                if 0 <= tr < 8 and 0 <= tc < 8:
                    target_to_sq = tr * 8 + tc
                    # Queen promotions
                    if dist == 1 and (r, tr) in possible_promotions:
                        promotion = chess.QUEEN

            elif move_idx < 64:  # Knight moves (56-63)
                dr, dc = KNIGHT_DELTAS[move_idx - 56]
                tr, tc = r + dr, c + dc
                if 0 <= tr < 8 and 0 <= tc < 8:
                    target_to_sq = tr * 8 + tc

            else:  # Under-promotions (64-72)
                if r in [1, 6]:  # Only last rows
                    promo_piece_idx = (move_idx - 64) // 3
                    direction = (move_idx - 64) % 3 - 1  # -1, 0, 1
                    tr = 7 if r == 6 else 0
                    tc = c + direction
                    if 0 <= tc < 8 and (r, tr) in possible_promotions:
                        target_to_sq = tr * 8 + tc
                        promotion = [chess.KNIGHT, chess.BISHOP, chess.ROOK][promo_piece_idx]

            if target_to_sq is not None:
                m = chess.Move(from_sq, target_to_sq, promotion=promotion)
                try:
                    idx = encode_move_73(m)

                    gather_indices.append(idx)
                    uci_moves.append(m.uci())
                except ValueError:
                    continue

    return gather_indices, uci_moves

