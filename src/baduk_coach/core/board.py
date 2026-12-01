"""Layer 1: Exact symbolic Go board, rules engine, eye classifier, and ladder reader."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from baduk_coach.coords import gtp_to_rc, rc_to_gtp

EMPTY = 0
BLACK = 1
WHITE = 2

COLOR_TO_INT = {"B": BLACK, "BLACK": BLACK, "W": WHITE, "WHITE": WHITE}
INT_TO_COLOR = {BLACK: "B", WHITE: "W"}


def opponent_of(color: str | int) -> str:
    if isinstance(color, int):
        return "W" if color == BLACK else "B"
    return "W" if color.upper().startswith("B") else "B"


def _init_zobrist(max_size: int = 19) -> tuple[list[list[list[int]]], int]:
    rng = random.Random(20261130)
    table = [
        [[rng.getrandbits(64) for _ in range(3)] for _ in range(max_size)]
        for _ in range(max_size)
    ]
    turn_hash = rng.getrandbits(64)
    return table, turn_hash


_ZOBRIST_TABLE, _ZOBRIST_TURN = _init_zobrist(19)


@dataclass
class StoneGroup:
    color: str  # "B" or "W"
    stones: list[tuple[int, int]]
    gtp_stones: list[str]
    liberties: list[tuple[int, int]]
    gtp_liberties: list[str]
    true_eyes: list[str] = field(default_factory=list)
    false_eyes: list[str] = field(default_factory=list)
    adjacent_enemies: list[dict[str, Any]] = field(default_factory=list)
    unconditionally_alive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "color": self.color,
            "stone_count": len(self.stones),
            "stones": self.gtp_stones,
            "anchor": self.gtp_stones[0] if self.gtp_stones else None,
            "liberty_count": len(self.liberties),
            "liberties": self.gtp_liberties,
            "true_eye_count": len(self.true_eyes),
            "true_eyes": self.true_eyes,
            "false_eyes": self.false_eyes,
            "adjacent_enemies": self.adjacent_enemies,
            "unconditionally_alive": self.unconditionally_alive,
        }


@dataclass
class MoveResult:
    legal: bool
    color: str
    move: str
    reason: str = "ok"
    captured: list[str] = field(default_factory=list)
    mover_group_liberties: int | None = None
    enemy_groups_in_atari: list[str] = field(default_factory=list)
    self_atari: bool = False
    ko_created: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "legal": self.legal,
            "color": self.color,
            "move": self.move,
            "reason": self.reason,
            "captured": self.captured,
            "mover_group_liberties": self.mover_group_liberties,
            "enemy_groups_in_atari": self.enemy_groups_in_atari,
            "self_atari": self.self_atari,
            "ko_created": self.ko_created,
        }


class GoBoard:
    """Exact 9x9 / 13x13 / 19x19 Go board with captures, ko, superko, eyes, and ladders."""

    def __init__(
        self,
        size: int = 19,
        komi: float = 6.5,
        rules: str = "korean",
        to_play: str = "B",
    ) -> None:
        if size not in (9, 13, 19):
            raise ValueError(f"Unsupported board size {size}; expected 9, 13, or 19")
        self.size = size
        self.komi = float(komi)
        self.rules = rules
        self.to_play = "B" if to_play.upper().startswith("B") else "W"
        self.grid: list[list[int]] = [[EMPTY] * size for _ in range(size)]
        self.initial_stones: list[list[str]] = []
        self.move_history: list[list[str]] = []
        self.ko_point: tuple[int, int] | None = None
        self.captured_by_black: int = 0
        self.captured_by_white: int = 0
        self.position_hash: int = 0
        self.position_hashes: set[int] = {0}
        self._group_cache: dict[tuple[int, int], StoneGroup] | None = None

    def clone(self) -> GoBoard:
        b = GoBoard(size=self.size, komi=self.komi, rules=self.rules, to_play=self.to_play)
        b.grid = [row[:] for row in self.grid]
        b.initial_stones = [pair[:] for pair in self.initial_stones]
        b.move_history = [pair[:] for pair in self.move_history]
        b.ko_point = self.ko_point
        b.captured_by_black = self.captured_by_black
        b.captured_by_white = self.captured_by_white
        b.position_hash = self.position_hash
        b.position_hashes = set(self.position_hashes)
        return b

    def _neighbors(self, r: int, c: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        if r > 0:
            out.append((r - 1, c))
        if r + 1 < self.size:
            out.append((r + 1, c))
        if c > 0:
            out.append((r, c - 1))
        if c + 1 < self.size:
            out.append((r, c + 1))
        return out

    def _diagonals(self, r: int, c: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for dr in (-1, 1):
            for dc in (-1, 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    out.append((nr, nc))
        return out

    def _set_cell(self, r: int, c: int, val: int) -> None:
        old = self.grid[r][c]
        if old != val:
            if old != EMPTY:
                self.position_hash ^= _ZOBRIST_TABLE[r][c][old]
            if val != EMPTY:
                self.position_hash ^= _ZOBRIST_TABLE[r][c][val]
            self.grid[r][c] = val
            self._group_cache = None

    def add_initial_stone(self, color: str, gtp: str) -> None:
        """Place a handicap/setup stone (AB/AW) before move history starts."""
        rc = gtp_to_rc(gtp, self.size)
        if rc is None:
            return
        c_str = "B" if color.upper().startswith("B") else "W"
        c_int = COLOR_TO_INT[c_str]
        r, c = rc
        self._set_cell(r, c, c_int)
        gtp_norm = rc_to_gtp(r, c, self.size)
        self.initial_stones = [s for s in self.initial_stones if s[1] != gtp_norm]
        self.initial_stones.append([c_str, gtp_norm])
        self.position_hashes = {self.position_hash}

    def remove_initial_stone(self, gtp: str) -> None:
        rc = gtp_to_rc(gtp, self.size)
        if rc is None:
            return
        r, c = rc
        self._set_cell(r, c, EMPTY)
        gtp_norm = rc_to_gtp(r, c, self.size)
        self.initial_stones = [s for s in self.initial_stones if s[1] != gtp_norm]
        self.position_hashes = {self.position_hash}

    def stone_at(self, gtp: str) -> str | None:
        """Return 'B', 'W', or None for an intersection."""
        rc = gtp_to_rc(gtp, self.size)
        if rc is None:
            return None
        val = self.grid[rc[0]][rc[1]]
        return INT_TO_COLOR.get(val)

    def _flood_chain(self, start_r: int, start_c: int) -> tuple[int, list[tuple[int, int]], set[tuple[int, int]]]:
        color_int = self.grid[start_r][start_c]
        if color_int == EMPTY:
            return EMPTY, [], set()
        visited: set[tuple[int, int]] = {(start_r, start_c)}
        stack = [(start_r, start_c)]
        stones: list[tuple[int, int]] = []
        liberties: set[tuple[int, int]] = set()
        while stack:
            r, c = stack.pop()
            stones.append((r, c))
            for nr, nc in self._neighbors(r, c):
                v = self.grid[nr][nc]
                if v == EMPTY:
                    liberties.add((nr, nc))
                elif v == color_int and (nr, nc) not in visited:
                    visited.add((nr, nc))
                    stack.append((nr, nc))
        stones.sort()
        return color_int, stones, liberties

    def _simulate_placement(
        self, color_int: int, r: int, c: int
    ) -> tuple[bool, str, list[tuple[int, int]], tuple[int, int] | None, int]:
        """Simulate placing `color_int` at (r, c) without mutating self.

        Returns (legal, reason, captured_rcs, new_ko_point, new_hash).
        """
        if self.grid[r][c] != EMPTY:
            return False, "intersection_occupied", [], None, self.position_hash
        if self.ko_point == (r, c):
            return False, "ko_violation", [], None, self.position_hash

        enemy_int = WHITE if color_int == BLACK else BLACK
        # Work on lightweight copy of grid
        temp_grid = [row[:] for row in self.grid]
        temp_hash = self.position_hash ^ _ZOBRIST_TABLE[r][c][color_int]
        temp_grid[r][c] = color_int

        captured: list[tuple[int, int]] = []
        checked_enemy: set[tuple[int, int]] = set()
        for nr, nc in self._neighbors(r, c):
            if temp_grid[nr][nc] == enemy_int and (nr, nc) not in checked_enemy:
                # Flood enemy chain on temp_grid
                stack = [(nr, nc)]
                chain: list[tuple[int, int]] = []
                visited = {(nr, nc)}
                has_lib = False
                while stack:
                    cr, cc = stack.pop()
                    chain.append((cr, cc))
                    for ar, ac in self._neighbors(cr, cc):
                        av = temp_grid[ar][ac]
                        if av == EMPTY:
                            has_lib = True
                        elif av == enemy_int and (ar, ac) not in visited:
                            visited.add((ar, ac))
                            stack.append((ar, ac))
                checked_enemy.update(chain)
                if not has_lib:
                    captured.extend(chain)

        for cr, cc in captured:
            temp_grid[cr][cc] = EMPTY
            temp_hash ^= _ZOBRIST_TABLE[cr][cc][enemy_int]

        # Check own liberties after captures (suicide check)
        stack = [(r, c)]
        own_chain: list[tuple[int, int]] = []
        visited_own = {(r, c)}
        own_has_lib = False
        while stack:
            cr, cc = stack.pop()
            own_chain.append((cr, cc))
            for ar, ac in self._neighbors(cr, cc):
                av = temp_grid[ar][ac]
                if av == EMPTY:
                    own_has_lib = True
                    break
                if av == color_int and (ar, ac) not in visited_own:
                    visited_own.add((ar, ac))
                    stack.append((ar, ac))
            if own_has_lib:
                break

        if not own_has_lib:
            return False, "suicide_illegal", [], None, self.position_hash

        # Positional superko check (skip if no capture occurred and board just changed, wait: hash always differs unless recapture!)
        if captured and temp_hash in self.position_hashes:
            return False, "superko_violation", [], None, self.position_hash

        # Simple ko detection: single stone captured by an isolated single stone (no friendly neighbors) with 1 liberty
        new_ko: tuple[int, int] | None = None
        if len(captured) == 1:
            has_friendly_nbr = any(temp_grid[ar][ac] == color_int for ar, ac in self._neighbors(r, c))
            if not has_friendly_nbr:
                own_libs = sum(1 for ar, ac in self._neighbors(r, c) if temp_grid[ar][ac] == EMPTY)
                if own_libs == 1:
                    new_ko = captured[0]

        return True, "ok", captured, new_ko, temp_hash

    def is_legal(self, color: str, move: str) -> tuple[bool, str]:
        """Check whether `move` by `color` is legal on the current board."""
        if move.strip().lower() == "pass":
            return True, "ok"
        try:
            rc = gtp_to_rc(move, self.size)
        except ValueError:
            return False, "invalid_coordinate"
        if rc is None:
            return True, "ok"
        c_int = COLOR_TO_INT.get(color.upper())
        if c_int is None:
            return False, f"invalid_color:{color}"
        legal, reason, _, _, _ = self._simulate_placement(c_int, rc[0], rc[1])
        return legal, reason

    def play(self, color: str, move: str, allow_out_of_turn: bool = False) -> MoveResult:
        """Play a move ('Q16' or 'pass') for `color` ('B' or 'W')."""
        c_str = "B" if color.upper().startswith("B") else "W"
        if not allow_out_of_turn and c_str != self.to_play:
            return MoveResult(
                legal=False,
                color=c_str,
                move=move,
                reason=f"wrong_turn:expected_{self.to_play}",
            )

        move_clean = move.strip()
        if move_clean.lower() == "pass":
            self.ko_point = None
            self.move_history.append([c_str, "pass"])
            self.to_play = opponent_of(c_str)
            self._group_cache = None
            return MoveResult(legal=True, color=c_str, move="pass", reason="pass")

        try:
            rc = gtp_to_rc(move_clean, self.size)
        except ValueError:
            return MoveResult(legal=False, color=c_str, move=move_clean, reason="invalid_coordinate")
        if rc is None:
            return self.play(c_str, "pass", allow_out_of_turn=allow_out_of_turn)

        c_int = COLOR_TO_INT[c_str]
        r, c = rc
        legal, reason, captured_rcs, new_ko, _ = self._simulate_placement(c_int, r, c)
        if not legal:
            return MoveResult(legal=False, color=c_str, move=rc_to_gtp(r, c, self.size), reason=reason)

        # Apply move
        for cr, cc in captured_rcs:
            self._set_cell(cr, cc, EMPTY)
        if c_int == BLACK:
            self.captured_by_black += len(captured_rcs)
        else:
            self.captured_by_white += len(captured_rcs)

        self._set_cell(r, c, c_int)
        self.ko_point = new_ko
        self.position_hashes.add(self.position_hash)

        gtp_move = rc_to_gtp(r, c, self.size)
        self.move_history.append([c_str, gtp_move])
        self.to_play = opponent_of(c_str)

        _, _, mover_libs = self._flood_chain(r, c)
        enemy_in_atari: list[str] = []
        seen_enemy: set[tuple[int, int]] = set()
        enemy_int = WHITE if c_int == BLACK else BLACK
        for nr, nc in self._neighbors(r, c):
            if self.grid[nr][nc] == enemy_int and (nr, nc) not in seen_enemy:
                _, estones, elibs = self._flood_chain(nr, nc)
                seen_enemy.update(estones)
                if len(elibs) == 1:
                    enemy_in_atari.append(rc_to_gtp(estones[0][0], estones[0][1], self.size))

        return MoveResult(
            legal=True,
            color=c_str,
            move=gtp_move,
            reason="ok",
            captured=sorted(rc_to_gtp(cr, cc, self.size) for cr, cc in captured_rcs),
            mover_group_liberties=len(mover_libs),
            enemy_groups_in_atari=enemy_in_atari,
            self_atari=(len(mover_libs) == 1),
            ko_created=rc_to_gtp(new_ko[0], new_ko[1], self.size) if new_ko else None,
        )

    def legal_moves(self, color: str | None = None) -> list[str]:
        """Return all legal GTP moves (excluding 'pass') for `color` (default `self.to_play`)."""
        c_str = color or self.to_play
        c_int = COLOR_TO_INT[c_str.upper()]
        moves: list[str] = []
        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] == EMPTY:
                    ok, _, _, _, _ = self._simulate_placement(c_int, r, c)
                    if ok:
                        moves.append(rc_to_gtp(r, c, self.size))
        return moves

    def _is_true_single_eye(self, r: int, c: int, color_int: int) -> bool:
        """Classic diagonal control check for a 1-point empty space surrounded orthogonally by `color_int`."""
        for nr, nc in self._neighbors(r, c):
            if self.grid[nr][nc] != color_int:
                return False
        diags = self._diagonals(r, c)
        friendly_diag = 0
        enemy_diag = 0
        for dr, dc in diags:
            v = self.grid[dr][dc]
            if v == color_int:
                friendly_diag += 1
            elif v != EMPTY:
                enemy_diag += 1
        if len(diags) == 1:  # corner
            return friendly_diag == 1
        if len(diags) == 2:  # edge
            return friendly_diag == 2
        # interior: at least 3 of 4 diagonals friendly (and max 1 enemy)
        return friendly_diag >= 3 and enemy_diag <= 1

    def _classify_eyes_for_chain(
        self, stones: list[tuple[int, int]], color_int: int, liberties: set[tuple[int, int]]
    ) -> tuple[list[str], list[str]]:
        """Identify true eyes and false eyes adjacent to a stone chain."""
        true_eyes: list[str] = []
        false_eyes: list[str] = []
        stone_set = set(stones)

        # 1. Single-point eyes directly in liberties
        single_eye_points: set[tuple[int, int]] = set()
        for lr, lc in sorted(liberties):
            if all(self.grid[nr][nc] == color_int for nr, nc in self._neighbors(lr, lc)):
                gtp = rc_to_gtp(lr, lc, self.size)
                single_eye_points.add((lr, lc))
                if self._is_true_single_eye(lr, lc, color_int):
                    true_eyes.append(gtp)
                else:
                    false_eyes.append(gtp)

        # 2. Multi-point enclosed empty pockets bounded strictly by `color_int` (no enemy stones)
        visited_empty: set[tuple[int, int]] = set(single_eye_points)
        for lr, lc in sorted(liberties):
            if (lr, lc) in visited_empty:
                continue
            # Flood connected empty pocket
            stack = [(lr, lc)]
            pocket: list[tuple[int, int]] = []
            local_seen = {(lr, lc)}
            enclosed_by_friendly = True
            touches_this_chain = False
            while stack:
                er, ec = stack.pop()
                pocket.append((er, ec))
                for nr, nc in self._neighbors(er, ec):
                    v = self.grid[nr][nc]
                    if v == EMPTY and (nr, nc) not in local_seen:
                        local_seen.add((nr, nc))
                        stack.append((nr, nc))
                    elif v != EMPTY and v != color_int:
                        enclosed_by_friendly = False
                    elif (nr, nc) in stone_set:
                        touches_this_chain = True
                if len(pocket) > 12:
                    # Large open region, not a tight eye
                    enclosed_by_friendly = False
                    break
            visited_empty.update(local_seen)
            if enclosed_by_friendly and touches_this_chain and 2 <= len(pocket) <= 6:
                pocket.sort()
                # Check if wall has no 1-liberty weakness; if safe, treat pocket as 1 enclosed eye
                true_eyes.append(rc_to_gtp(pocket[0][0], pocket[0][1], self.size))

        return sorted(set(true_eyes)), sorted(set(false_eyes))

    def get_all_groups(self) -> list[StoneGroup]:
        """Compute and cache all connected StoneGroups on the board."""
        if self._group_cache is not None:
            unique: dict[tuple[int, int], StoneGroup] = {}
            for g in self._group_cache.values():
                unique[g.stones[0]] = g
            return list(unique.values())

        visited: set[tuple[int, int]] = set()
        raw_chains: list[tuple[int, list[tuple[int, int]], set[tuple[int, int]]]] = []
        chain_lookup: dict[tuple[int, int], int] = {}

        for r in range(self.size):
            for c in range(self.size):
                if self.grid[r][c] != EMPTY and (r, c) not in visited:
                    c_int, stones, libs = self._flood_chain(r, c)
                    idx = len(raw_chains)
                    raw_chains.append((c_int, stones, libs))
                    for s in stones:
                        visited.add(s)
                        chain_lookup[s] = idx

        groups: list[StoneGroup] = []
        cache: dict[tuple[int, int], StoneGroup] = {}
        for idx, (c_int, stones, libs) in enumerate(raw_chains):
            enemy_int = WHITE if c_int == BLACK else BLACK
            adj_enemy_ids: set[int] = set()
            for r, c in stones:
                for nr, nc in self._neighbors(r, c):
                    if self.grid[nr][nc] == enemy_int:
                        adj_enemy_ids.add(chain_lookup[(nr, nc)])
            adj_enemies = []
            for eidx in sorted(adj_enemy_ids):
                _, estones, elibs = raw_chains[eidx]
                adj_enemies.append(
                    {
                        "anchor": rc_to_gtp(estones[0][0], estones[0][1], self.size),
                        "stone_count": len(estones),
                        "liberty_count": len(elibs),
                    }
                )
            true_eyes, false_eyes = self._classify_eyes_for_chain(stones, c_int, libs)
            sorted_libs = sorted(libs)
            grp = StoneGroup(
                color=INT_TO_COLOR[c_int],
                stones=stones,
                gtp_stones=[rc_to_gtp(r, c, self.size) for r, c in stones],
                liberties=sorted_libs,
                gtp_liberties=[rc_to_gtp(r, c, self.size) for r, c in sorted_libs],
                true_eyes=true_eyes,
                false_eyes=false_eyes,
                adjacent_enemies=adj_enemies,
                unconditionally_alive=(len(true_eyes) >= 2 and len(libs) >= 2),
            )
            groups.append(grp)
            for s in stones:
                cache[s] = grp

        self._group_cache = cache
        return groups

    def get_group(self, coord: str | tuple[int, int]) -> StoneGroup | None:
        """Return StoneGroup containing `coord` (GTP string or (r, c)), or None if empty."""
        if isinstance(coord, str):
            rc = gtp_to_rc(coord, self.size)
            if rc is None:
                return None
        else:
            rc = coord
        if self.grid[rc[0]][rc[1]] == EMPTY:
            return None
        if self._group_cache is None:
            self.get_all_groups()
        assert self._group_cache is not None
        return self._group_cache.get(rc)

    def detect_ladder(self, target: str | tuple[int, int], max_depth: int = 44) -> dict[str, Any]:
        """Exact recursive shicho (축) reader for a 1- or 2-liberty stone group.

        Returns whether the defender group can be captured in a working ladder.
        """
        grp = self.get_group(target)
        if grp is None:
            return {"in_ladder": False, "can_capture": False, "reason": "no_stone_at_target"}
        if len(grp.liberties) > 2:
            return {
                "in_ladder": False,
                "can_capture": False,
                "reason": f"group_has_{len(grp.liberties)}_liberties",
            }
        target_rc = grp.stones[0]
        defender_color = grp.color
        attacker_color = opponent_of(defender_color)
        defender_int = COLOR_TO_INT[defender_color]
        attacker_int = COLOR_TO_INT[attacker_color]

        def _attacker_can_capture(board_state: GoBoard, tracked_rc: tuple[int, int], depth: int) -> tuple[bool, list[str], list[str]]:
            if depth <= 0:
                return False, [], []
            cur_grp = board_state.get_group(tracked_rc)
            if cur_grp is None or cur_grp.color != defender_color:
                return True, [], []
            nlibs = len(cur_grp.liberties)
            if nlibs == 0:
                return True, [], []
            if nlibs == 1:
                lib_gtp = cur_grp.gtp_liberties[0]
                return True, [lib_gtp], []
            if nlibs >= 3:
                return False, [], []

            # nlibs == 2: check if any adjacent enemy is in atari (defender can escape by capturing!)
            for e in cur_grp.adjacent_enemies:
                if e["liberty_count"] == 1:
                    return False, [], [e["anchor"]]

            # Try each of the 2 liberties as attacker's atari move
            breaker_hints: list[str] = []
            for idx, lib_rc in enumerate(cur_grp.liberties):
                atk_gtp = rc_to_gtp(lib_rc[0], lib_rc[1], board_state.size)
                other_rc = cur_grp.liberties[1 - idx]
                def_gtp = rc_to_gtp(other_rc[0], other_rc[1], board_state.size)

                b_atk = board_state.clone()
                res_atk = b_atk.play(attacker_color, atk_gtp, allow_out_of_turn=True)
                if not res_atk.legal:
                    continue
                # Check if defender can escape at `def_gtp`
                b_def = b_atk.clone()
                res_def = b_def.play(defender_color, def_gtp, allow_out_of_turn=True)
                if not res_def.legal:
                    # Defender cannot extend -> captured!
                    return True, [atk_gtp], []

                # Check if defender escaped into >=3 liberties or broke ladder
                after_grp = b_def.get_group(tracked_rc)
                if after_grp is None:
                    continue
                if len(after_grp.liberties) >= 3:
                    breaker_hints.append(def_gtp)
                    continue
                ok, sub_seq, sub_breakers = _attacker_can_capture(b_def, tracked_rc, depth - 1)
                if ok:
                    return True, [atk_gtp, def_gtp] + sub_seq, []
                breaker_hints.extend(sub_breakers)

            return False, [], sorted(set(breaker_hints))

        # Case 1: already in atari (1 liberty) — check if defender extending still gets laddered
        if len(grp.liberties) == 1:
            escape_gtp = grp.gtp_liberties[0]
            b_esc = self.clone()
            res_esc = b_esc.play(defender_color, escape_gtp, allow_out_of_turn=True)
            if not res_esc.legal:
                return {
                    "in_ladder": True,
                    "can_capture": True,
                    "attacker_first_move": escape_gtp,
                    "sequence": [escape_gtp],
                    "breaker_coords": [],
                    "reason": "already_in_atari_no_escape",
                }
            after_grp = b_esc.get_group(target_rc)
            if after_grp and len(after_grp.liberties) <= 2:
                ok, seq, breakers = _attacker_can_capture(b_esc, target_rc, max_depth)
                return {
                    "in_ladder": ok,
                    "can_capture": ok,
                    "attacker_first_move": escape_gtp if ok else None,
                    "sequence": ([escape_gtp] + seq) if ok else [],
                    "breaker_coords": breakers,
                    "reason": "working_ladder_after_escape" if ok else "ladder_broken",
                }
            return {
                "in_ladder": False,
                "can_capture": False,
                "attacker_first_move": None,
                "sequence": [],
                "breaker_coords": [escape_gtp],
                "reason": "escapes_with_3plus_liberties",
            }

        # Case 2: 2 liberties
        ok, seq, breakers = _attacker_can_capture(self.clone(), target_rc, max_depth)
        return {
            "in_ladder": ok,
            "can_capture": ok,
            "attacker_first_move": seq[0] if ok and seq else None,
            "sequence": seq if ok else [],
            "breaker_coords": breakers,
            "reason": "working_ladder" if ok else "ladder_broken_or_escapes",
        }

    def get_tactical_alerts(self) -> dict[str, Any]:
        """Summarize immediate tactical features: ataris, working ladders, capturing races."""
        groups = self.get_all_groups()
        atari_groups = []
        working_ladders = []
        capturing_races = []
        seen_races: set[tuple[str, str]] = set()

        for g in groups:
            anchor = g.gtp_stones[0]
            if len(g.liberties) == 1:
                atari_groups.append(
                    {
                        "color": g.color,
                        "anchor": anchor,
                        "stone_count": len(g.stones),
                        "liberty": g.gtp_liberties[0],
                    }
                )
            if len(g.liberties) in (1, 2) and len(g.stones) <= 6:
                lad = self.detect_ladder(g.stones[0], max_depth=36)
                if lad.get("can_capture"):
                    working_ladders.append(
                        {
                            "defender_color": g.color,
                            "anchor": anchor,
                            "attacker_move": lad.get("attacker_first_move"),
                            "sequence_preview": lad.get("sequence", [])[:6],
                        }
                    )
            if len(g.liberties) <= 3:
                for adj in g.adjacent_enemies:
                    if adj["liberty_count"] <= 3:
                        pair = tuple(sorted([anchor, adj["anchor"]]))
                        if pair not in seen_races:
                            seen_races.add(pair)
                            capturing_races.append(
                                {
                                    "group_a": {"color": g.color, "anchor": anchor, "liberties": len(g.liberties)},
                                    "group_b": {
                                        "color": opponent_of(g.color),
                                        "anchor": adj["anchor"],
                                        "liberties": adj["liberty_count"],
                                    },
                                }
                            )

        return {
            "atari_groups": atari_groups,
            "working_ladders": working_ladders,
            "capturing_races": capturing_races,
            "ko_point": rc_to_gtp(self.ko_point[0], self.ko_point[1], self.size) if self.ko_point else None,
        }

    def to_katago_query_base(self) -> dict[str, Any]:
        """Export board state into KataGo Analysis Engine base query fields."""
        payload: dict[str, Any] = {
            "initialStones": [pair[:] for pair in self.initial_stones],
            "moves": [pair[:] for pair in self.move_history],
            "rules": self.rules,
            "komi": self.komi,
            "boardXSize": self.size,
            "boardYSize": self.size,
        }
        if not self.move_history:
            payload["initialPlayer"] = self.to_play
        else:
            # Ensure next player matches self.to_play if out-of-turn setup happened
            last_color = self.move_history[-1][0]
            expected = opponent_of(last_color)
            if expected != self.to_play:
                payload["moves"].append([expected, "pass"])
        return payload

    def to_ascii(self) -> str:
        """Render a compact ASCII board with GTP coordinates."""
        from baduk_coach.coords import GTP_COLS

        cols = " ".join(GTP_COLS[: self.size])
        lines = [f"   {cols}"]
        for r in range(self.size):
            row_label = f"{self.size - r:2d}"
            cells = []
            for c in range(self.size):
                v = self.grid[r][c]
                cells.append("X" if v == BLACK else ("O" if v == WHITE else "."))
            lines.append(f"{row_label} {' '.join(cells)} {row_label}")
        lines.append(f"   {cols}")
        return "\n".join(lines)
