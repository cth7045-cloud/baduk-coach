"""Executable 9-tool BadukToolkit backed by Layer 1 GoBoard + Layer 2 KataGo + Pillow Renderer + Textbook KB."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from baduk_coach.coords import (
    REGION_LABELS_KO,
    format_bounds_gtp,
    gtp_to_rc,
    parse_region_bounds,
    rc_to_gtp,
)
from baduk_coach.core.board import GoBoard, opponent_of
from baduk_coach.engine.base import AnalysisEngine
from baduk_coach.engine.features import (
    assess_weak_groups,
    compute_9_region_ownership,
    diff_9_region_ownership,
    group_ownership_stats,
    summarize_position_facts,
)
from baduk_coach.knowledge.textbook_kb import TextbookKnowledgeBase
from baduk_coach.vision.renderer import BoardRenderer


@dataclass
class ToolInvocationRecord:
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    simulated_boards: list[GoBoard] = field(default_factory=list)
    image_path: str | None = None


class BadukToolkit:
    """Active neuro-symbolic verification toolkit for a Go position."""

    def __init__(
        self,
        board: GoBoard,
        engine: AnalysisEngine,
        renderer: BoardRenderer | None = None,
        output_dir: str | Path = "renders",
        default_visits: int = 100,
        kb: TextbookKnowledgeBase | None = None,
    ) -> None:
        self.board = board
        self.engine = engine
        self.renderer = renderer or BoardRenderer()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.default_visits = default_visits
        self.kb = kb or TextbookKnowledgeBase()
        self.trace: list[ToolInvocationRecord] = []
        self._render_counter = 0

    def reset_trace(self) -> None:
        self.trace = []

    def _record(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        simulated_boards: list[GoBoard] | None = None,
        image_path: str | None = None,
    ) -> dict[str, Any]:
        self.trace.append(
            ToolInvocationRecord(
                tool_name=tool_name,
                arguments=arguments,
                result=result,
                simulated_boards=simulated_boards or [],
                image_path=image_path,
            )
        )
        return result

    def analyze_position(self, visits: int | None = None, top_k: int = 5) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        analysis = self.engine.analyze(
            self.board,
            max_visits=v,
            include_ownership=True,
            include_ownership_stdev=True,
            include_policy=True,
        )
        facts = summarize_position_facts(self.board, analysis)
        facts["top_moves"] = [m.to_dict(perspective=self.board.to_play) for m in analysis.move_infos[:top_k]]
        return self._record("analyze_position", {"visits": v, "top_k": top_k}, facts)

    def compare_moves(self, move_a: str, move_b: str, visits: int | None = None) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        player = self.board.to_play
        opp = opponent_of(player)

        b_a = self.board.clone()
        res_a = b_a.play(player, move_a)
        b_b = self.board.clone()
        res_b = b_b.play(player, move_b)

        if not res_a.legal or not res_b.legal:
            out = {
                "error": "illegal_candidate_move",
                "player": player,
                "move_a": {"move": move_a, "legal": res_a.legal, "reason": res_a.reason},
                "move_b": {"move": move_b, "legal": res_b.legal, "reason": res_b.reason},
            }
            return self._record("compare_moves", {"move_a": move_a, "move_b": move_b, "visits": v}, out)

        ana_a = self.engine.analyze(b_a, max_visits=v, include_ownership=True, include_ownership_stdev=True)
        ana_b = self.engine.analyze(b_b, max_visits=v, include_ownership=True, include_ownership_stdev=True)

        score_a = ana_a.score_lead_for(player)
        score_b = ana_b.score_lead_for(player)
        wr_a = ana_a.winrate_for(player)
        wr_b = ana_b.winrate_for(player)

        region_tradeoff = {}
        if ana_a.ownership and ana_b.ownership:
            raw_diff = diff_9_region_ownership(ana_a.ownership, ana_b.ownership, self.board.size, perspective=player)
            # Keep regions with meaningful shift (>= 0.4 pts) or top 4
            sorted_regs = sorted(raw_diff.items(), key=lambda kv: abs(kv[1]["delta_for_player"]), reverse=True)
            region_tradeoff = {k: val for k, val in sorted_regs[:5]}

        better = res_a.move if score_a >= score_b else res_b.move
        out = {
            "player": player,
            "better_move": better,
            "score_diff_a_minus_b": round(score_a - score_b, 2),
            "winrate_diff_a_minus_b": round(wr_a - wr_b, 4),
            "move_a": {
                "move": res_a.move,
                "winrate_for_player": round(wr_a, 4),
                "score_lead_for_player": round(score_a, 2),
                "winrate_black": round(ana_a.winrate_black, 4),
                "score_lead_black": round(ana_a.score_lead_black, 2),
                "tactical": res_a.to_dict(),
                "best_opponent_reply": ana_a.move_infos[0].move if ana_a.move_infos else None,
                "opponent_continuation_pv": ana_a.move_infos[0].pv[:6] if ana_a.move_infos else [],
                "opponent_perspective_score": round(ana_a.score_lead_for(opp), 2),
            },
            "move_b": {
                "move": res_b.move,
                "winrate_for_player": round(wr_b, 4),
                "score_lead_for_player": round(score_b, 2),
                "winrate_black": round(ana_b.winrate_black, 4),
                "score_lead_black": round(ana_b.score_lead_black, 2),
                "tactical": res_b.to_dict(),
                "best_opponent_reply": ana_b.move_infos[0].move if ana_b.move_infos else None,
                "opponent_continuation_pv": ana_b.move_infos[0].pv[:6] if ana_b.move_infos else [],
                "opponent_perspective_score": round(ana_b.score_lead_for(opp), 2),
            },
            "region_tradeoff_a_minus_b": region_tradeoff,
        }
        return self._record(
            "compare_moves",
            {"move_a": move_a, "move_b": move_b, "visits": v},
            out,
            simulated_boards=[b_a, b_b],
        )

    def simulate_sequence(
        self, moves: list[Any], analyze_end: bool = True, visits: int | None = None
    ) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        root_player = self.board.to_play
        sim = self.board.clone()
        steps: list[dict[str, Any]] = []
        aborted = False
        abort_reason = None

        for idx, item in enumerate(moves, start=1):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                color, mv = str(item[0]), str(item[1])
                res = sim.play(color, mv, allow_out_of_turn=True)
            else:
                color = sim.to_play
                mv = str(item)
                res = sim.play(color, mv, allow_out_of_turn=False)

            step_rec = {"ply": idx, **res.to_dict()}
            if res.legal and res.move != "pass":
                # Check if any newly placed or adjacent enemy is in a working ladder
                alerts = sim.get_tactical_alerts()
                if alerts["working_ladders"]:
                    step_rec["working_ladders"] = alerts["working_ladders"]
            steps.append(step_rec)
            if not res.legal:
                aborted = True
                abort_reason = f"ply_{idx}_{res.move}_{res.reason}"
                break

        out: dict[str, Any] = {
            "root_player": root_player,
            "sequence_valid": not aborted,
            "abort_reason": abort_reason,
            "steps": steps,
            "final_to_play": sim.to_play,
            "total_captured_during_sim": {
                "B": sim.captured_by_black - self.board.captured_by_black,
                "W": sim.captured_by_white - self.board.captured_by_white,
            },
            "final_tactical_alerts": sim.get_tactical_alerts(),
        }

        if analyze_end and not aborted:
            root_ana = self.engine.analyze(self.board, max_visits=v, include_ownership=False, include_ownership_stdev=False)
            end_ana = self.engine.analyze(sim, max_visits=v, include_ownership=True, include_ownership_stdev=True)
            out["evaluation"] = {
                "root_winrate_for_root_player": round(root_ana.winrate_for(root_player), 4),
                "root_score_for_root_player": round(root_ana.score_lead_for(root_player), 2),
                "end_winrate_for_root_player": round(end_ana.winrate_for(root_player), 4),
                "end_score_for_root_player": round(end_ana.score_lead_for(root_player), 2),
                "winrate_delta_for_root_player": round(
                    end_ana.winrate_for(root_player) - root_ana.winrate_for(root_player), 4
                ),
                "score_delta_for_root_player": round(
                    end_ana.score_lead_for(root_player) - root_ana.score_lead_for(root_player), 2
                ),
                "end_winrate_black": round(end_ana.winrate_black, 4),
                "end_score_lead_black": round(end_ana.score_lead_black, 2),
                "best_continuation": [m.to_dict(perspective=sim.to_play) for m in end_ana.move_infos[:3]],
            }

        return self._record(
            "simulate_sequence",
            {"moves": moves, "analyze_end": analyze_end, "visits": v},
            out,
            simulated_boards=[sim],
        )

    def check_group_vitality(self, stone: str, visits: int | None = None) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        grp = self.board.get_group(stone)
        if grp is None:
            # Help the agent by listing nearby occupied stones
            rc = gtp_to_rc(stone, self.board.size)
            nearby: list[dict[str, str]] = []
            if rc is not None:
                for g in self.board.get_all_groups():
                    for sr, sc in g.stones:
                        if abs(sr - rc[0]) + abs(sc - rc[1]) <= 3:
                            nearby.append({"color": g.color, "anchor": g.gtp_stones[0]})
                            break
            out = {
                "error": "no_stone_at_coordinate",
                "stone": stone,
                "nearby_groups": nearby[:5],
            }
            return self._record("check_group_vitality", {"stone": stone, "visits": v}, out)

        target_color = grp.color
        opp_color = opponent_of(target_color)

        # Base board analysis
        base_ana = self.engine.analyze(
            self.board, max_visits=v, include_ownership=True, include_ownership_stdev=True
        )
        base_own = base_ana.ownership or [0.0] * (self.board.size * self.board.size)
        base_stats = group_ownership_stats(grp, base_own, base_ana.ownership_stdev, self.board.size)

        # Construct two counterfactual boards: friendly-to-move vs opponent-to-move
        if self.board.to_play == target_color:
            b_friend = self.board.clone()
            ana_friend = base_ana
            b_opp = self.board.clone()
            b_opp.play(target_color, "pass")
            ana_opp = self.engine.analyze(b_opp, max_visits=v, include_ownership=True, include_ownership_stdev=True)
        else:
            b_opp = self.board.clone()
            ana_opp = base_ana
            b_friend = self.board.clone()
            b_friend.play(opp_color, "pass")
            ana_friend = self.engine.analyze(b_friend, max_visits=v, include_ownership=True, include_ownership_stdev=True)

        # Measure group ownership AFTER top defensive move vs top attacking move
        def _after_top_move(src_board: GoBoard, src_ana: Any, mover: str) -> tuple[str | None, list[str], float, GoBoard]:
            if not src_ana.move_infos:
                own_list = src_ana.ownership or [0.0] * (src_board.size * src_board.size)
                st = group_ownership_stats(grp, own_list, None, src_board.size)
                return None, [], st["mean_ownership"], src_board
            top = src_ana.move_infos[0]
            b_after = src_board.clone()
            b_after.play(mover, top.move, allow_out_of_turn=True)
            ana_after = self.engine.analyze(b_after, max_visits=max(40, v // 2), include_ownership=True, include_ownership_stdev=False)
            own_after = ana_after.ownership or [0.0] * (src_board.size * src_board.size)
            sign = 1.0 if target_color == "B" else -1.0
            vals = [
                sign * float(own_after[r * src_board.size + c])
                for r, c in grp.stones
            ]
            return top.move, top.pv[:5], round(sum(vals) / len(vals), 3), b_after

        best_def_move, def_pv, own_if_defend, b_after_def = _after_top_move(b_friend, ana_friend, target_color)
        best_atk_move, atk_pv, own_if_attack, b_after_atk = _after_top_move(b_opp, ana_opp, opp_color)

        vitality_swing = round(own_if_defend - own_if_attack, 3)
        n_eyes = len(grp.true_eyes)
        n_libs = len(grp.liberties)
        ladder_info = self.board.detect_ladder(grp.stones[0]) if n_libs <= 2 else None

        if grp.unconditionally_alive or (n_eyes >= 2 and base_stats["mean_ownership"] >= 0.8):
            verdict = "unconditionally_alive"
            advice = "완생(두 집 이상 확정)"
        elif own_if_attack >= 0.72 and base_stats["mean_ownership"] >= 0.65:
            verdict = "alive_settled"
            advice = "안정된 살아있는 돌"
        elif own_if_defend < -0.25 and n_eyes < 2:
            verdict = "likely_dead"
            advice = "선수 보강으로도 생존 확률 낮음 (타개 또는 버림돌 고려)"
        elif n_libs <= 2 and own_if_attack < 0.1:
            verdict = "critical_in_danger"
            advice = "즉시 타개/보강이 필요한 위험한 미생마"
        else:
            verdict = "unsettled_weak"
            # Determine if defense stays near stones (base) or jumps out
            advice = "미생 상태: 선/후수 관계와 주변 세력에 따라 근거 확보 또는 중앙 탈출 필요"

        out = {
            "group": grp.to_dict(),
            "current_ownership": base_stats,
            "if_friendly_defends_first": {
                "best_move": best_def_move,
                "pv": def_pv,
                "resulting_group_ownership": own_if_defend,
            },
            "if_opponent_attacks_first": {
                "best_move": best_atk_move,
                "pv": atk_pv,
                "resulting_group_ownership": own_if_attack,
            },
            "vitality_swing": vitality_swing,
            "ladder_check": ladder_info,
            "verdict": verdict,
            "advice_summary_ko": advice,
        }
        return self._record(
            "check_group_vitality",
            {"stone": stone, "visits": v},
            out,
            simulated_boards=[b_after_def, b_after_atk],
        )

    def probe_tenuki(self, visits: int | None = None) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        player = self.board.to_play
        opp = opponent_of(player)

        normal_ana = self.engine.analyze(
            self.board, max_visits=v, include_ownership=True, include_ownership_stdev=True
        )
        b_tenuki = self.board.clone()
        b_tenuki.play(player, "pass")
        tenuki_ana = self.engine.analyze(
            b_tenuki, max_visits=v, include_ownership=True, include_ownership_stdev=True
        )

        normal_score = normal_ana.score_lead_for(player)
        tenuki_score = tenuki_ana.score_lead_for(player)
        point_loss = round(normal_score - tenuki_score, 2)
        wr_drop = round(normal_ana.winrate_for(player) - tenuki_ana.winrate_for(player), 4)

        largest_impacted_region = None
        if normal_ana.ownership and tenuki_ana.ownership:
            diffs = diff_9_region_ownership(
                normal_ana.ownership, tenuki_ana.ownership, self.board.size, perspective=player
            )
            top_reg = max(diffs.items(), key=lambda kv: abs(kv[1]["delta_for_player"]))
            largest_impacted_region = {"region": top_reg[0], **top_reg[1]}

        if point_loss >= 6.0 or wr_drop >= 0.15:
            urgency = "urgent_sente"
        elif point_loss >= 2.5 or wr_drop >= 0.06:
            urgency = "clear_sente"
        else:
            urgency = "small_or_gote"

        punishment_move = tenuki_ana.move_infos[0].move if tenuki_ana.move_infos else None
        punishment_pv = tenuki_ana.move_infos[0].pv[:6] if tenuki_ana.move_infos else []

        out = {
            "player": player,
            "best_local_or_whole_move": normal_ana.move_infos[0].move if normal_ana.move_infos else None,
            "tenuki_point_loss": point_loss,
            "tenuki_winrate_drop": wr_drop,
            "urgency": urgency,
            "opponent_punishment_move": punishment_move,
            "opponent_punishment_pv": punishment_pv,
            "largest_impacted_region": largest_impacted_region,
            "normal_eval_for_player": {
                "winrate": round(normal_ana.winrate_for(player), 4),
                "score_lead": round(normal_score, 2),
            },
            "after_tenuki_eval_for_player": {
                "winrate": round(tenuki_ana.winrate_for(player), 4),
                "score_lead": round(tenuki_score, 2),
            },
        }
        return self._record("probe_tenuki", {"visits": v}, out, simulated_boards=[b_tenuki])

    def solve_local_region(
        self, bounds: str | dict[str, Any], visits: int | None = None, until_depth: int = 6
    ) -> dict[str, Any]:
        v = int(visits or self.default_visits)
        r_min, r_max, c_min, c_max = parse_region_bounds(bounds, self.board.size)
        bounds_gtp = format_bounds_gtp(r_min, r_max, c_min, c_max, self.board.size)
        player = self.board.to_play
        opp = opponent_of(player)

        local_coords = {
            rc_to_gtp(r, c, self.board.size)
            for r in range(r_min, r_max + 1)
            for c in range(c_min, c_max + 1)
        }
        b_moves = [m for m in self.board.legal_moves("B") if m in local_coords]
        w_moves = [m for m in self.board.legal_moves("W") if m in local_coords]
        if "pass" not in b_moves:
            b_moves.append("pass")
        if "pass" not in w_moves:
            w_moves.append("pass")

        allow_moves = [
            {"player": "B", "moves": b_moves, "untilDepth": int(until_depth)},
            {"player": "W", "moves": w_moves, "untilDepth": int(until_depth)},
        ]
        ana = self.engine.analyze(
            self.board,
            max_visits=v,
            include_ownership=True,
            include_ownership_stdev=True,
            allow_moves=allow_moves,
        )

        # Mean ownership inside the local region
        local_own_vals: list[float] = []
        if ana.ownership:
            for r in range(r_min, r_max + 1):
                for c in range(c_min, c_max + 1):
                    local_own_vals.append(ana.ownership[r * self.board.size + c])

        out = {
            "bounds_gtp": bounds_gtp,
            "until_depth": int(until_depth),
            "player": player,
            "local_legal_count": len(b_moves if player == "B" else w_moves) - 1,
            "local_top_moves": [m.to_dict(perspective=player) for m in ana.move_infos[:5]],
            "local_mean_ownership_black": round(sum(local_own_vals) / len(local_own_vals), 3) if local_own_vals else None,
            "root_winrate_for_player": round(ana.winrate_for(player), 4),
            "root_score_for_player": round(ana.score_lead_for(player), 2),
        }
        return self._record(
            "solve_local_region",
            {"bounds": bounds, "visits": v, "until_depth": until_depth},
            out,
        )

    def render_board_image(
        self,
        overlay: str = "ownership",
        region: str | dict[str, Any] | None = None,
        variation: list[str] | None = None,
        markers: dict[str, str] | None = None,
        crop_padding: int = 2,
    ) -> dict[str, Any]:
        overlay_l = (overlay or "none").lower()
        ownership: list[float] | None = None
        weak_groups: list[dict[str, Any]] | None = None

        if overlay_l in {"ownership", "ownership+variation", "weak_groups", "all"}:
            ana = self.engine.analyze(
                self.board,
                max_visits=max(40, self.default_visits // 2),
                include_ownership=True,
                include_ownership_stdev=True,
            )
            ownership = ana.ownership
            if overlay_l in {"weak_groups", "all"}:
                weak_groups = assess_weak_groups(self.board, ana)

        self._render_counter += 1
        out_path = self.output_dir / f"board_{self._render_counter:03d}.png"
        meta = self.renderer.render(
            board=self.board,
            output_path=out_path,
            overlay=overlay_l,
            region=region,
            ownership=ownership,
            weak_groups=weak_groups,
            variation=variation,
            markers=markers,
            crop_padding=crop_padding,
            include_base64=False,
        )
        return self._record(
            "render_board_image",
            {
                "overlay": overlay_l,
                "region": region,
                "variation": variation,
                "markers": markers,
                "crop_padding": crop_padding,
            },
            meta,
            image_path=meta["image_path"],
        )

    def _validate_variation(self, raw_moves: list[str], max_len: int) -> tuple[list[str], GoBoard]:
        """Sequentially validate a PV/variation on a cloned board and return legal moves + end board."""
        sim = self.board.clone()
        legal_seq: list[str] = []
        for mv in raw_moves:
            if len(legal_seq) >= max_len:
                break
            m_str = str(mv).strip().upper()
            if not m_str or m_str == "PASS":
                break
            res = sim.play(sim.to_play, m_str, allow_out_of_turn=False)
            if not res.legal:
                break
            legal_seq.append(res.move)
        return legal_seq, sim

    def build_textbook_diagrams(
        self,
        focus_move: str | None = None,
        compare_move: str | None = None,
        region: str | None = "auto",
        max_pv_len: int = 6,
        visits: int | None = None,
    ) -> dict[str, Any]:
        """Build <1도>~<4도> textbook-style comparison diagrams grounded in KataGo reading."""
        v = int(visits or self.default_visits)
        pv_cap = max(2, min(10, int(max_pv_len or 6)))
        player = self.board.to_play
        opp = opponent_of(player)

        root_ana = self.engine.analyze(
            self.board,
            max_visits=v,
            include_ownership=True,
            include_ownership_stdev=False,
        )
        top_moves = root_ana.move_infos
        if not top_moves:
            return self._record(
                "build_textbook_diagrams",
                {"focus_move": focus_move, "compare_move": compare_move, "region": region},
                {"error": "no_moves_from_engine", "diagrams": []},
            )

        # 1. Best move & verified <3도> PV
        best_info = top_moves[0]
        best_move = best_info.move
        raw_best_pv = list(best_info.pv) if best_info.pv else [best_move]
        if raw_best_pv[0].upper() != best_move.upper():
            raw_best_pv = [best_move] + raw_best_pv
        best_seq, b_best_end = self._validate_variation(raw_best_pv, pv_cap)

        best_score_p = best_info.score_lead_for(player)
        best_wr_p = best_info.winrate_for(player)

        # 2. Alternative / failure move for <2도>
        alt_move: str | None = None
        for cand in (focus_move, compare_move):
            if cand:
                c_up = str(cand).strip().upper()
                if c_up != best_move.upper() and self.board.is_legal(player, c_up)[0]:
                    alt_move = c_up
                    break

        if alt_move is None:
            for mi in top_moves[1:]:
                if mi.move.upper() != best_move.upper() and self.board.is_legal(player, mi.move)[0]:
                    alt_move = mi.move
                    if len(top_moves) >= 3 and abs(mi.score_lead_for(player) - best_score_p) < 0.25:
                        # Prefer a more instructive contrast if top2 is almost identical
                        for mi3 in top_moves[2:]:
                            if mi3.move.upper() != best_move.upper() and self.board.is_legal(player, mi3.move)[0]:
                                alt_move = mi3.move
                                break
                    break

        if alt_move is None:
            for lm in self.board.legal_moves(player):
                if lm != "pass" and lm.upper() != best_move.upper():
                    alt_move = lm
                    break

        alt_seq: list[str] = []
        b_alt_end: GoBoard | None = None
        ana_alt = None
        region_tradeoff: dict[str, Any] = {}
        score_vs_best = 0.0

        if alt_move:
            b_alt_start = self.board.clone()
            b_alt_start.play(player, alt_move)
            ana_alt = self.engine.analyze(
                b_alt_start,
                max_visits=max(35, v // 2),
                include_ownership=True,
                include_ownership_stdev=False,
            )
            opp_pv = ana_alt.move_infos[0].pv[: pv_cap - 1] if ana_alt.move_infos else []
            alt_seq, b_alt_end = self._validate_variation([alt_move] + opp_pv, pv_cap)
            alt_score_p = ana_alt.score_lead_for(player)
            score_vs_best = round(alt_score_p - best_score_p, 2)

            b_best_start = self.board.clone()
            b_best_start.play(player, best_move)
            ana_best_start = self.engine.analyze(
                b_best_start,
                max_visits=max(35, v // 2),
                include_ownership=True,
                include_ownership_stdev=False,
            )
            if ana_alt.ownership and ana_best_start.ownership:
                diffs = diff_9_region_ownership(
                    ana_alt.ownership, ana_best_start.ownership, self.board.size, perspective=player
                )
                sorted_regs = sorted(
                    diffs.items(), key=lambda kv: abs(kv[1]["delta_for_player"]), reverse=True
                )
                region_tradeoff = {k: val for k, val in sorted_regs[:3] if abs(val["delta_for_player"]) >= 0.25}

        # 3. Opponent alternative branch after best_move for <4도>
        branch_seq: list[str] = []
        b_branch_end: GoBoard | None = None
        ana_after_best = None
        b_after_best = self.board.clone()
        if b_after_best.play(player, best_move).legal:
            ana_after_best = self.engine.analyze(
                b_after_best,
                max_visits=max(35, v // 2),
                include_ownership=False,
                include_ownership_stdev=False,
            )
            main_opp_reply = best_seq[1] if len(best_seq) >= 2 else (
                ana_after_best.move_infos[0].move if ana_after_best.move_infos else None
            )
            for mi in ana_after_best.move_infos:
                if mi.move != "pass" and mi.move != main_opp_reply and b_after_best.is_legal(opp, mi.move)[0]:
                    raw_branch = [best_move] + (mi.pv[: pv_cap - 1] if mi.pv else [mi.move])
                    cand_seq, cand_end = self._validate_variation(raw_branch, pv_cap)
                    if len(cand_seq) >= 2:
                        branch_seq, b_branch_end = cand_seq, cand_end
                    break

        # 4. Shared crop bounds across all diagrams
        last_move_gtp = self.board.move_history[-1][1] if self.board.move_history else None
        all_coords: list[str] = []
        if last_move_gtp and last_move_gtp != "pass":
            all_coords.append(last_move_gtp)
        all_coords.extend(best_seq)
        all_coords.extend(alt_seq)
        all_coords.extend(branch_seq)

        shared_bounds = self.renderer.compute_shared_window(
            self.board, coords=all_coords, region=region or "auto", crop_padding=2
        )
        bounds_gtp = format_bounds_gtp(*shared_bounds, self.board.size)

        self._render_counter += 1
        set_id = self._render_counter
        set_dir = self.output_dir / f"textbook_{set_id:03d}"
        set_dir.mkdir(parents=True, exist_ok=True)

        diagrams: list[dict[str, Any]] = []
        sim_boards: list[GoBoard] = []

        # <1도> Question/current position (△ + A/B)
        q_markers: dict[str, str] = {"A": best_move}
        if alt_move:
            q_markers["B"] = alt_move
        tri_1 = [last_move_gtp] if (last_move_gtp and last_move_gtp != "pass") else None
        m1 = self.renderer.render(
            board=self.board,
            output_path=set_dir / "diagram_1.png",
            overlay="none",
            markers=q_markers,
            triangle_markers=tri_1,
            fixed_bounds=shared_bounds,
            style="textbook",
            caption="1도",
        )
        diagrams.append(
            {
                "diagram_number": 1,
                "label": "<1도>",
                "role": "question_position",
                "title_ko": "현재 국면 (후보 비교)",
                "markers": q_markers,
                "triangle": tri_1 or [],
                "sequence": [],
                "winrate_black": round(root_ana.winrate_black, 4),
                "score_lead_black": round(root_ana.score_lead_black, 2),
                "image_path": m1["image_path"],
            }
        )

        # <2도> Failure / alternative move variation
        if alt_seq and b_alt_end is not None and ana_alt is not None:
            tri_2 = (
                [last_move_gtp]
                if (last_move_gtp and last_move_gtp != "pass" and last_move_gtp not in alt_seq)
                else None
            )
            m2 = self.renderer.render(
                board=self.board,
                output_path=set_dir / "diagram_2.png",
                overlay="variation",
                variation=alt_seq,
                triangle_markers=tri_2,
                fixed_bounds=shared_bounds,
                style="textbook",
                caption="2도",
            )
            sim_boards.append(b_alt_end)
            diagrams.append(
                {
                    "diagram_number": 2,
                    "label": "<2도>",
                    "role": "alternative_or_failure",
                    "title_ko": f"비교·실패 변화도 ({alt_move})",
                    "focus_move": alt_move,
                    "sequence": alt_seq,
                    "winrate_black": round(ana_alt.winrate_black, 4),
                    "score_lead_black": round(ana_alt.score_lead_black, 2),
                    "winrate_for_player": round(ana_alt.winrate_for(player), 4),
                    "score_lead_for_player": round(ana_alt.score_lead_for(player), 2),
                    "score_vs_best": score_vs_best,
                    "region_tradeoff_alt_minus_best": region_tradeoff,
                    "image_path": m2["image_path"],
                }
            )

        # <3도> Best move variation
        tri_3 = (
            [last_move_gtp]
            if (last_move_gtp and last_move_gtp != "pass" and last_move_gtp not in best_seq)
            else None
        )
        m3 = self.renderer.render(
            board=self.board,
            output_path=set_dir / "diagram_3.png",
            overlay="variation",
            variation=best_seq,
            triangle_markers=tri_3,
            fixed_bounds=shared_bounds,
            style="textbook",
            caption="3도",
        )
        sim_boards.append(b_best_end)
        diagrams.append(
            {
                "diagram_number": 3,
                "label": "<3도>",
                "role": "best_variation",
                "title_ko": f"정답·최선 변화도 ({best_move})",
                "best_move": best_move,
                "sequence": best_seq,
                "winrate_black": round(best_info.winrate_black, 4),
                "score_lead_black": round(best_info.score_lead_black, 2),
                "winrate_for_player": round(best_wr_p, 4),
                "score_lead_for_player": round(best_score_p, 2),
                "score_vs_best": 0.0,
                "image_path": m3["image_path"],
            }
        )

        # <4도> Opponent alternative reply branch (optional)
        if branch_seq and b_branch_end is not None and ana_after_best is not None:
            tri_4 = (
                [last_move_gtp]
                if (last_move_gtp and last_move_gtp != "pass" and last_move_gtp not in branch_seq)
                else None
            )
            m4 = self.renderer.render(
                board=self.board,
                output_path=set_dir / "diagram_4.png",
                overlay="variation",
                variation=branch_seq,
                triangle_markers=tri_4,
                fixed_bounds=shared_bounds,
                style="textbook",
                caption="4도",
            )
            sim_boards.append(b_branch_end)
            diagrams.append(
                {
                    "diagram_number": 4,
                    "label": "<4도>",
                    "role": "opponent_branch",
                    "title_ko": f"상대 다른 응수 변화도 ({branch_seq[1]})",
                    "sequence": branch_seq,
                    "winrate_black": round(ana_after_best.winrate_black, 4),
                    "score_lead_black": round(ana_after_best.score_lead_black, 2),
                    "image_path": m4["image_path"],
                }
            )

        sheet_meta = self.renderer.render_diagram_grid(
            diagram_paths=[d["image_path"] for d in diagrams],
            output_path=set_dir / "diagram_sheet.png",
            cols=2,
        )

        out = {
            "player": player,
            "shared_bounds_gtp": bounds_gtp,
            "root_winrate_black": round(root_ana.winrate_black, 4),
            "root_score_lead_black": round(root_ana.score_lead_black, 2),
            "best_move": best_move,
            "alternative_move": alt_move,
            "diagram_count": len(diagrams),
            "diagrams": diagrams,
            "sheet_image_path": sheet_meta["sheet_image_path"],
        }
        return self._record(
            "build_textbook_diagrams",
            {
                "focus_move": focus_move,
                "compare_move": compare_move,
                "region": region,
                "max_pv_len": pv_cap,
                "visits": v,
            },
            out,
            simulated_boards=sim_boards,
            image_path=sheet_meta["sheet_image_path"],
        )

    def retrieve_textbook_principles(
        self,
        query: str,
        domain: str | None = None,
        level: str | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Retrieve relevant principles from 표준기력체계교과서 KB using query + board context."""
        latest_facts = None
        for rec in reversed(self.trace):
            if rec.tool_name == "analyze_position":
                latest_facts = rec.result
                break
        inferred_tags = self.kb.infer_position_tags(self.board, latest_facts)
        principles = self.kb.retrieve(
            query=query,
            domain=domain,
            level=level,
            position_tags=inferred_tags,
            top_k=top_k,
        )
        out = {
            "query": query,
            "domain": domain,
            "level": level,
            "inferred_tags": inferred_tags,
            "kb_size": len(self.kb.entries),
            "principles": principles,
        }
        return self._record(
            "retrieve_textbook_principles",
            {"query": query, "domain": domain, "level": level, "top_k": top_k},
            out,
        )

    def dispatch(self, tool_name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Dispatch a tool call by name and JSON/dict arguments."""
        if isinstance(arguments, str):
            args = json.loads(arguments) if arguments.strip() else {}
        else:
            args = dict(arguments or {})

        if tool_name == "analyze_position":
            return self.analyze_position(visits=args.get("visits"), top_k=int(args.get("top_k", 5)))
        if tool_name == "compare_moves":
            return self.compare_moves(
                move_a=str(args["move_a"]),
                move_b=str(args["move_b"]),
                visits=args.get("visits"),
            )
        if tool_name == "simulate_sequence":
            return self.simulate_sequence(
                moves=list(args.get("moves", [])),
                analyze_end=bool(args.get("analyze_end", True)),
                visits=args.get("visits"),
            )
        if tool_name == "check_group_vitality":
            return self.check_group_vitality(stone=str(args["stone"]), visits=args.get("visits"))
        if tool_name == "probe_tenuki":
            return self.probe_tenuki(visits=args.get("visits"))
        if tool_name == "solve_local_region":
            return self.solve_local_region(
                bounds=args["bounds"],
                visits=args.get("visits"),
                until_depth=int(args.get("until_depth", 6)),
            )
        if tool_name == "render_board_image":
            return self.render_board_image(
                overlay=str(args.get("overlay", "ownership")),
                region=args.get("region"),
                variation=args.get("variation"),
                markers=args.get("markers"),
                crop_padding=int(args.get("crop_padding", 2)),
            )
        if tool_name == "build_textbook_diagrams":
            return self.build_textbook_diagrams(
                focus_move=args.get("focus_move"),
                compare_move=args.get("compare_move"),
                region=args.get("region", "auto"),
                max_pv_len=int(args.get("max_pv_len", 6)),
                visits=args.get("visits"),
            )
        if tool_name == "retrieve_textbook_principles":
            return self.retrieve_textbook_principles(
                query=str(args.get("query", "")),
                domain=args.get("domain"),
                level=args.get("level"),
                top_k=int(args.get("top_k", 3)),
            )
        raise ValueError(f"Unknown tool: {tool_name}")
