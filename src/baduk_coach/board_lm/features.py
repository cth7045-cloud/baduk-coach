"""Pure-NumPy 14-channel 2D Go spatial feature & multi-task target encoder (zero target leakage)."""

from __future__ import annotations

from typing import Any

import numpy as np

from baduk_coach.coords import gtp_to_rc, rc_to_gtp
from baduk_coach.core.board import BLACK, EMPTY, WHITE, GoBoard

BOARD_FEATURE_CHANNELS = 14

CHANNEL_NAMES = [
    "on_board_mask",
    "my_stones",
    "opp_stones",
    "empty",
    "black_stones",
    "white_stones",
    "to_play_is_black",
    "last_move_1",
    "last_move_2",
    "ko_forbidden",
    "row_coord_norm",
    "col_coord_norm",
    "query_marker_a",
    "query_marker_b",
]


def board_to_tensor(
    board: GoBoard,
    marker_a: str | None = None,
    marker_b: str | None = None,
    pad_to: int = 19,
) -> np.ndarray:
    """Encode GoBoard into a (14, pad_to, pad_to) float32 tensor with zero pre-computed tactical leakage."""
    n = board.size
    if pad_to < n:
        raise ValueError(f"pad_to={pad_to} cannot be smaller than board size {n}")

    x = np.zeros((BOARD_FEATURE_CHANNELS, pad_to, pad_to), dtype=np.float32)
    grid_np = np.asarray(board.grid, dtype=np.int8)

    my_val = BLACK if board.to_play == "B" else WHITE
    opp_val = WHITE if my_val == BLACK else BLACK

    x[0, :n, :n] = 1.0
    x[1, :n, :n] = (grid_np == my_val).astype(np.float32)
    x[2, :n, :n] = (grid_np == opp_val).astype(np.float32)
    x[3, :n, :n] = (grid_np == EMPTY).astype(np.float32)
    x[4, :n, :n] = (grid_np == BLACK).astype(np.float32)
    x[5, :n, :n] = (grid_np == WHITE).astype(np.float32)
    x[6, :n, :n] = 1.0 if board.to_play == "B" else 0.0

    if len(board.move_history) >= 1:
        mv1 = board.move_history[-1][1]
        rc1 = gtp_to_rc(mv1, n)
        if rc1 is not None:
            x[7, rc1[0], rc1[1]] = 1.0
    if len(board.move_history) >= 2:
        mv2 = board.move_history[-2][1]
        rc2 = gtp_to_rc(mv2, n)
        if rc2 is not None:
            x[8, rc2[0], rc2[1]] = 1.0

    if board.ko_point is not None:
        kr, kc = board.ko_point
        if 0 <= kr < n and 0 <= kc < n:
            x[9, kr, kc] = 1.0

    denom = float(max(1, n - 1))
    rows_norm = np.arange(n, dtype=np.float32) / denom
    cols_norm = np.arange(n, dtype=np.float32) / denom
    x[10, :n, :n] = rows_norm[:, None]
    x[11, :n, :n] = cols_norm[None, :]

    if marker_a:
        rc_a = gtp_to_rc(marker_a, n)
        if rc_a is not None:
            x[12, rc_a[0], rc_a[1]] = 1.0
    if marker_b:
        rc_b = gtp_to_rc(marker_b, n)
        if rc_b is not None:
            x[13, rc_b[0], rc_b[1]] = 1.0

    return x


def board_to_spatial_targets(
    board: GoBoard,
    target_move: str | None = None,
    pad_to: int = 19,
) -> dict[str, np.ndarray]:
    """Compute exact multi-task ground-truth spatial supervision targets for GoBoard."""
    from baduk_coach.curriculum.concepts import detect_empty_triangles

    n = board.size
    if pad_to < n:
        raise ValueError(f"pad_to={pad_to} cannot be smaller than board size {n}")

    liberty_class = np.full((pad_to, pad_to), -100, dtype=np.int64)
    liberty_class[:n, :n] = 0

    atari_mask = np.zeros((pad_to, pad_to), dtype=np.float32)

    eye_class = np.full((pad_to, pad_to), -100, dtype=np.int64)
    eye_class[:n, :n] = 0

    empty_triangle_mask = np.zeros((pad_to, pad_to), dtype=np.float32)
    legal_mask = np.zeros((pad_to, pad_to), dtype=np.float32)

    groups = board.get_all_groups()
    for g in groups:
        nlibs = len(g.liberties)
        lib_cls = min(4, max(1, nlibs))
        for sr, sc in g.stones:
            liberty_class[sr, sc] = lib_cls
            if nlibs == 1:
                atari_mask[sr, sc] = 1.0

        for e_gtp in g.true_eyes:
            erc = gtp_to_rc(e_gtp, n)
            if erc is not None and board.grid[erc[0]][erc[1]] == EMPTY:
                eye_class[erc[0], erc[1]] = 1
        for f_gtp in g.false_eyes:
            frc = gtp_to_rc(f_gtp, n)
            if frc is not None and board.grid[frc[0]][frc[1]] == EMPTY and eye_class[frc[0], frc[1]] == 0:
                eye_class[frc[0], frc[1]] = 2

    for tri in detect_empty_triangles(board):
        for s_gtp in tri["stones"]:
            rc = gtp_to_rc(s_gtp, n)
            if rc is not None:
                empty_triangle_mask[rc[0], rc[1]] = 1.0

    for lm in board.legal_moves(board.to_play):
        rc = gtp_to_rc(lm, n)
        if rc is not None:
            legal_mask[rc[0], rc[1]] = 1.0

    policy_target = np.array(-100, dtype=np.int64)
    if target_move:
        rc_t = gtp_to_rc(target_move, n)
        if rc_t is not None:
            policy_target = np.array(rc_t[0] * pad_to + rc_t[1], dtype=np.int64)

    return {
        "liberty_class": liberty_class,
        "atari_mask": atari_mask,
        "eye_class": eye_class,
        "empty_triangle_mask": empty_triangle_mask,
        "legal_mask": legal_mask,
        "policy_target": policy_target,
    }


def board_to_dict(board: GoBoard) -> dict[str, Any]:
    """Serialize GoBoard losslessly (including initialStones, moves, to_play, and ko_point)."""
    return {
        "size": board.size,
        "komi": board.komi,
        "rules": board.rules,
        "to_play": board.to_play,
        "initialStones": [pair[:] for pair in board.initial_stones],
        "moves": [pair[:] for pair in board.move_history],
        "ko_point": rc_to_gtp(board.ko_point[0], board.ko_point[1], board.size) if board.ko_point else None,
    }


def board_from_dict(spec: dict[str, Any]) -> GoBoard:
    """Reconstruct GoBoard losslessly from board_to_dict() or KataGo query base dict."""
    size = int(spec.get("size") or spec.get("boardXSize") or 19)
    komi = float(spec.get("komi", 6.5))
    rules = str(spec.get("rules", "korean"))
    init_player = str(spec.get("initialPlayer") or spec.get("to_play") or "B")

    board = GoBoard(size=size, komi=komi, rules=rules, to_play=init_player)
    for pair in spec.get("initialStones", []):
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            board.add_initial_stone(str(pair[0]), str(pair[1]))

    moves = spec.get("moves") or []
    for pair in moves:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            board.play(str(pair[0]), str(pair[1]), allow_out_of_turn=True)

    if spec.get("to_play"):
        board.to_play = "B" if str(spec["to_play"]).upper().startswith("B") else "W"

    if spec.get("ko_point"):
        krc = gtp_to_rc(str(spec["ko_point"]), size)
        board.ko_point = krc
    return board
