"""Symbolic Go concept detectors for Stage 1 (30급 → 20급) foundational understanding."""

from __future__ import annotations

from typing import Any

from baduk_coach.coords import gtp_to_rc, rc_to_gtp
from baduk_coach.core.board import BLACK, COLOR_TO_INT, EMPTY, WHITE, GoBoard, opponent_of


def _target_colors(color: str | None) -> list[str]:
    if color is None:
        return ["B", "W"]
    return ["B" if color.upper().startswith("B") else "W"]


def detect_empty_triangles(board: GoBoard, color: str | None = None) -> list[dict[str, Any]]:
    """Detect all 2x2 empty triangles (빈삼각: 3 same-color stones + 1 empty point)."""
    out: list[dict[str, Any]] = []
    n = board.size
    for c_str in _target_colors(color):
        c_int = COLOR_TO_INT[c_str]
        for r in range(n - 1):
            for c in range(n - 1):
                cells = [(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)]
                same: list[tuple[int, int]] = []
                empties: list[tuple[int, int]] = []
                for cr, cc in cells:
                    v = board.grid[cr][cc]
                    if v == c_int:
                        same.append((cr, cc))
                    elif v == EMPTY:
                        empties.append((cr, cc))
                if len(same) == 3 and len(empties) == 1:
                    out.append(
                        {
                            "color": c_str,
                            "stones": sorted(rc_to_gtp(sr, sc, n) for sr, sc in same),
                            "empty_corner": rc_to_gtp(empties[0][0], empties[0][1], n),
                        }
                    )
    return out


def move_creates_empty_triangle(board: GoBoard, color: str, move: str) -> bool:
    """Return True if playing `move` creates an empty triangle containing `move`."""
    sim = board.clone()
    res = sim.play(color, move, allow_out_of_turn=True)
    if not res.legal or res.move == "pass":
        return False
    c_str = res.color
    tris = detect_empty_triangles(sim, color=c_str)
    return any(res.move in t["stones"] for t in tris)


def detect_tigers_mouths(board: GoBoard, color: str | None = None) -> list[dict[str, Any]]:
    """Detect classic interior 3-stone tiger's mouths (호구: 3 orthogonal stones + 1 open entrance)."""
    out: list[dict[str, Any]] = []
    n = board.size
    for c_str in _target_colors(color):
        c_int = COLOR_TO_INT[c_str]
        for r in range(n):
            for c in range(n):
                if board.grid[r][c] != EMPTY:
                    continue
                nbrs = board._neighbors(r, c)
                if len(nbrs) != 4:
                    continue
                same = [p for p in nbrs if board.grid[p[0]][p[1]] == c_int]
                empties = [p for p in nbrs if board.grid[p[0]][p[1]] == EMPTY]
                if len(same) == 3 and len(empties) == 1:
                    out.append(
                        {
                            "color": c_str,
                            "mouth_center": rc_to_gtp(r, c, n),
                            "entrance": rc_to_gtp(empties[0][0], empties[0][1], n),
                            "stones": sorted(rc_to_gtp(sr, sc, n) for sr, sc in same),
                        }
                    )
    return out


def move_forms_tigers_mouth(board: GoBoard, color: str, move: str) -> bool:
    """Return True if playing `move` forms a tiger's mouth (호구) including `move` among its 3 wall stones."""
    sim = board.clone()
    res = sim.play(color, move, allow_out_of_turn=True)
    if not res.legal or res.move == "pass":
        return False
    c_str = res.color
    mouths = detect_tigers_mouths(sim, color=c_str)
    return any(res.move in m["stones"] for m in mouths)


def find_connecting_and_cutting_moves(board: GoBoard, color: str) -> dict[str, list[dict[str, Any]]]:
    """Find legal moves for `color` that merge >=2 friendly chains and legal opponent moves that cut >=2 chains."""
    c_str = "B" if color.upper().startswith("B") else "W"
    opp = opponent_of(c_str)
    n = board.size

    connect_moves: list[dict[str, Any]] = []
    for mv in board.legal_moves(c_str):
        rc = gtp_to_rc(mv, n)
        if rc is None:
            continue
        adj_chains: dict[tuple[int, int], Any] = {}
        for nr, nc in board._neighbors(rc[0], rc[1]):
            grp = board.get_group((nr, nc))
            if grp is not None and grp.color == c_str:
                adj_chains[grp.stones[0]] = grp
        if len(adj_chains) >= 2:
            sim = board.clone()
            res = sim.play(c_str, mv, allow_out_of_turn=True)
            if res.legal and not res.self_atari:
                connect_moves.append(
                    {
                        "move": res.move,
                        "connected_anchors": sorted(rc_to_gtp(k[0], k[1], n) for k in adj_chains),
                        "result_liberties": res.mover_group_liberties,
                    }
                )

    cut_moves: list[dict[str, Any]] = []
    for mv in board.legal_moves(opp):
        rc = gtp_to_rc(mv, n)
        if rc is None:
            continue
        adj_target_chains: dict[tuple[int, int], Any] = {}
        for nr, nc in board._neighbors(rc[0], rc[1]):
            grp = board.get_group((nr, nc))
            if grp is not None and grp.color == c_str:
                adj_target_chains[grp.stones[0]] = grp
        if len(adj_target_chains) >= 2:
            sim = board.clone()
            res = sim.play(opp, mv, allow_out_of_turn=True)
            if res.legal and not res.self_atari:
                cut_moves.append(
                    {
                        "move": res.move,
                        "mover": opp,
                        "cut_anchors": sorted(rc_to_gtp(k[0], k[1], n) for k in adj_target_chains),
                        "result_liberties": res.mover_group_liberties,
                    }
                )

    return {"connect_moves": connect_moves, "cut_moves": cut_moves}


def find_double_atari_moves(board: GoBoard, color: str) -> list[dict[str, Any]]:
    """Find legal moves by `color` putting >=2 distinct enemy chains into atari without self-atari."""
    c_str = "B" if color.upper().startswith("B") else "W"
    out: list[dict[str, Any]] = []
    for mv in board.legal_moves(c_str):
        sim = board.clone()
        res = sim.play(c_str, mv, allow_out_of_turn=True)
        if res.legal and not res.self_atari and len(res.enemy_groups_in_atari) >= 2:
            out.append(
                {
                    "move": res.move,
                    "atari_anchors": sorted(res.enemy_groups_in_atari),
                    "captured": res.captured,
                }
            )
    return out


def find_snapback_moves(board: GoBoard, color: str) -> list[dict[str, Any]]:
    """Find legal snapback (환격) sacrifice moves capturing >=2 enemy stones after opponent captures 1 stone."""
    c_str = "B" if color.upper().startswith("B") else "W"
    opp = opponent_of(c_str)
    out: list[dict[str, Any]] = []
    for mv in board.legal_moves(c_str):
        sim = board.clone()
        res = sim.play(c_str, mv, allow_out_of_turn=True)
        if not (res.legal and res.self_atari and not res.captured):
            continue
        grp = sim.get_group(res.move)
        if grp is None or len(grp.stones) != 1 or len(grp.liberties) != 1:
            continue
        cap_pt = grp.gtp_liberties[0]
        sim2 = sim.clone()
        res_opp = sim2.play(opp, cap_pt, allow_out_of_turn=True)
        if not res_opp.legal or len(res_opp.captured) != 1:
            continue
        res_recap = sim2.play(c_str, res.move, allow_out_of_turn=True)
        if res_recap.legal and len(res_recap.captured) >= 2:
            out.append(
                {
                    "move": res.move,
                    "opponent_capture": cap_pt,
                    "recaptured": res_recap.captured,
                    "recaptured_count": len(res_recap.captured),
                }
            )
    return out


def find_capture_and_escape_moves(board: GoBoard, color: str) -> dict[str, list[dict[str, Any]]]:
    """Find all immediate capturing moves and friendly atari-saving moves for `color`."""
    c_str = "B" if color.upper().startswith("B") else "W"
    legal = board.legal_moves(c_str)

    capture_moves: list[dict[str, Any]] = []
    for mv in legal:
        sim = board.clone()
        res = sim.play(c_str, mv, allow_out_of_turn=True)
        if res.legal and len(res.captured) >= 1:
            capture_moves.append(
                {
                    "move": res.move,
                    "captured": res.captured,
                    "captured_count": len(res.captured),
                }
            )

    atari_friendlies = [g for g in board.get_all_groups() if g.color == c_str and len(g.liberties) == 1]
    escape_moves: list[dict[str, Any]] = []
    if atari_friendlies:
        for grp in atari_friendlies:
            anchor_rc = grp.stones[0]
            anchor_gtp = grp.gtp_stones[0]
            # Candidate escapes: its liberty + liberties of adjacent 1-lib enemies
            candidates = set(grp.gtp_liberties)
            for adj in grp.adjacent_enemies:
                if adj["liberty_count"] == 1:
                    egrp = board.get_group(adj["anchor"])
                    if egrp:
                        candidates.update(egrp.gtp_liberties)
            for mv in sorted(candidates):
                sim = board.clone()
                res = sim.play(c_str, mv, allow_out_of_turn=True)
                if not res.legal:
                    continue
                after_grp = sim.get_group(anchor_rc)
                if after_grp is not None and after_grp.color == c_str and len(after_grp.liberties) >= 2:
                    escape_moves.append(
                        {
                            "move": res.move,
                            "saved_anchor": anchor_gtp,
                            "new_liberties": len(after_grp.liberties),
                            "via_capture": bool(res.captured),
                        }
                    )

    return {"capture_moves": capture_moves, "escape_moves": escape_moves}
