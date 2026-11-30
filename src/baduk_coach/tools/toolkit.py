"""Executable 7-tool BadukToolkit backed by Layer 1 GoBoard + Layer 2 KataGo + Pillow Renderer."""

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
    ) -> None:
        self.board = board
        self.engine = engine
        self.renderer = renderer or BoardRenderer()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.default_visits = default_visits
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
        raise ValueError(f"Unknown tool: {tool_name}")
