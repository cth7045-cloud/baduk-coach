"""Deterministic heuristic fallback engine for offline testing when KataGo is absent."""

from __future__ import annotations

import math
from typing import Any

from baduk_coach.coords import gtp_to_rc, rc_to_gtp
from baduk_coach.core.board import BLACK, EMPTY, WHITE, GoBoard, opponent_of
from baduk_coach.engine.base import AnalysisEngine, EngineAnalysis, MoveInfo


class HeuristicFallbackEngine(AnalysisEngine):
    """Pure-Python heuristic Go evaluator for offline unit tests and fallback mode."""

    def _compute_ownership(self, board: GoBoard) -> tuple[list[float], list[float]]:
        size = board.size
        groups = board.get_all_groups()
        stone_strength: dict[tuple[int, int], float] = {}
        for g in groups:
            if g.unconditionally_alive or len(g.liberties) >= 5:
                mag = 0.92
            elif len(g.liberties) == 1:
                mag = 0.25
            elif len(g.liberties) == 2:
                mag = 0.48
            else:
                mag = 0.72
            sign = 1.0 if g.color == "B" else -1.0
            for rc in g.stones:
                stone_strength[rc] = sign * mag

        ownership: list[float] = []
        stdev: list[float] = []
        for r in range(size):
            for c in range(size):
                if (r, c) in stone_strength:
                    val = stone_strength[(r, c)]
                    ownership.append(round(val, 4))
                    stdev.append(round(max(0.05, 0.45 * (1.0 - abs(val))), 4))
                    continue
                acc = 0.0
                for (sr, sc), s_val in stone_strength.items():
                    dist = abs(r - sr) + abs(c - sc)
                    if dist <= 6:
                        acc += s_val * math.exp(-dist * 0.55)
                val = max(-0.98, min(0.98, math.tanh(acc * 0.65)))
                ownership.append(round(val, 4))
                stdev.append(round(0.18 + 0.35 * (1.0 - abs(val)), 4))
        return ownership, stdev

    def _score_board_black(self, board: GoBoard, ownership: list[float]) -> float:
        raw_area = sum(ownership)
        capture_bonus = (board.captured_by_black - board.captured_by_white) * 0.4
        return raw_area + capture_bonus - board.komi

    def analyze(
        self,
        board: GoBoard,
        max_visits: int = 100,
        include_ownership: bool = True,
        include_ownership_stdev: bool = True,
        include_policy: bool = True,
        include_moves_ownership: bool = False,
        allow_moves: list[dict[str, Any]] | None = None,
        avoid_moves: list[dict[str, Any]] | None = None,
        override_settings: dict[str, Any] | None = None,
    ) -> EngineAnalysis:
        ownership, stdev = self._compute_ownership(board)
        size = board.size
        player = board.to_play
        sign = 1.0 if player == "B" else -1.0

        allowed_set: set[str] | None = None
        if allow_moves:
            for item in allow_moves:
                if item.get("player") == player:
                    allowed_set = {m.upper() for m in item.get("moves", [])}
        avoid_set: set[str] = set()
        if avoid_moves:
            for item in avoid_moves:
                if item.get("player") == player:
                    avoid_set.update(m.upper() for m in item.get("moves", []))

        candidates: list[str] = []
        for m in board.legal_moves(player):
            mu = m.upper()
            if allowed_set is not None and mu not in allowed_set:
                continue
            if mu in avoid_set:
                continue
            candidates.append(m)

        # Heuristic move scoring: tactical captures/atari, liberty saving, near existing stones/3rd-4th line
        scored: list[tuple[float, str, float, list[float]]] = []
        enemy_int = WHITE if player == "B" else BLACK
        own_int = BLACK if player == "B" else WHITE

        # Sort candidates by local activity so we evaluate top ~16 fast
        activity_list: list[tuple[float, str]] = []
        for m in candidates:
            rc = gtp_to_rc(m, size)
            assert rc is not None
            r, c = rc
            score = 0.0
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size:
                        if board.grid[nr][nc] != EMPTY:
                            score += 2.5 / (abs(dr) + abs(dc) + 0.5)
            # 3rd/4th line star/approach bonus
            line_r = min(r, size - 1 - r) + 1
            line_c = min(c, size - 1 - c) + 1
            if line_r in (3, 4) and line_c in (3, 4):
                score += 2.2
            elif line_r in (3, 4) or line_c in (3, 4):
                score += 0.9
            elif line_r == 1 or line_c == 1:
                score -= 0.8
            activity_list.append((score, m))

        activity_list.sort(key=lambda x: x[0], reverse=True)
        top_cands = [m for _, m in activity_list[:14]]
        if not top_cands:
            top_cands = ["pass"]

        for base_act, m in [(a, mv) for a, mv in activity_list[:14]] or [(0.0, "pass")]:
            b2 = board.clone()
            res = b2.play(player, m, allow_out_of_turn=True)
            if not res.legal:
                continue
            own2, _ = self._compute_ownership(b2)
            sb = self._score_board_black(b2, own2)
            # Add small tactical adjustment
            tac_adj = len(res.captured) * 2.2 + len(res.enemy_groups_in_atari) * 0.9
            if res.self_atari and not res.captured:
                tac_adj -= 2.5
            sb_adj = sb + sign * (tac_adj + 0.15 * base_act)
            player_util = sign * sb_adj
            scored.append((player_util, m, sb_adj, own2))

        scored.sort(key=lambda x: x[0], reverse=True)
        move_infos: list[MoveInfo] = []
        total_visits = max(20, int(max_visits))
        for idx, (_, mv, sb, own2) in enumerate(scored[:6]):
            wr_b = 1.0 / (1.0 + math.exp(-sb * 0.14))
            v_share = max(1, int(total_visits * (0.45 / (idx + 1))))
            # Build 3-ply greedy PV
            pv = [mv]
            b_pv = board.clone()
            b_pv.play(player, mv, allow_out_of_turn=True)
            for _ in range(2):
                next_p = b_pv.to_play
                best_reply = None
                best_r_score = -1e9
                for rm in b_pv.legal_moves(next_p)[:25]:
                    rc = gtp_to_rc(rm, size)
                    assert rc is not None
                    rr, cc = rc
                    if allowed_set is not None and rm.upper() not in allowed_set:
                        continue
                    local = sum(
                        1.0
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if 0 <= rr + dr < size and 0 <= cc + dc < size and b_pv.grid[rr + dr][cc + dc] != EMPTY
                    )
                    if local > best_r_score:
                        best_r_score = local
                        best_reply = rm
                if best_reply:
                    b_pv.play(next_p, best_reply, allow_out_of_turn=True)
                    pv.append(best_reply)

            move_infos.append(
                MoveInfo(
                    move=mv,
                    visits=v_share,
                    winrate_black=wr_b,
                    score_lead_black=sb,
                    prior=max(0.01, 0.45 / (idx + 1)),
                    utility=math.tanh(sb * 0.08) * sign,
                    pv=pv,
                    ownership=own2 if include_moves_ownership else None,
                )
            )

        if move_infos:
            root_sb = move_infos[0].score_lead_black
            root_wr = move_infos[0].winrate_black
        else:
            root_sb = self._score_board_black(board, ownership)
            root_wr = 1.0 / (1.0 + math.exp(-root_sb * 0.14))

        policy = None
        if include_policy:
            policy = [0.0005] * (size * size + 1)
            for mi in move_infos:
                if mi.move != "pass":
                    rc = gtp_to_rc(mi.move, size)
                    if rc:
                        policy[rc[0] * size + rc[1]] = mi.prior

        return EngineAnalysis(
            turn_number=len(board.move_history),
            current_player=player,
            visits=total_visits,
            winrate_black=root_wr,
            score_lead_black=root_sb,
            move_infos=move_infos,
            ownership=ownership if include_ownership else None,
            ownership_stdev=stdev if include_ownership_stdev else None,
            policy=policy,
            raw_response={"engine": "heuristic_fallback"},
        )
