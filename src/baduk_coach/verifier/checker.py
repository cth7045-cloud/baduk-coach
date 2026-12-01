"""Neuro-symbolic HallucinationVerifier checking LLM answers against Layer 1+2 tool facts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from baduk_coach.coords import extract_gtp_coords, gtp_to_rc
from baduk_coach.core.board import GoBoard
from baduk_coach.tools.toolkit import ToolInvocationRecord


@dataclass
class VerificationIssue:
    code: str
    severity: str  # "error" or "warning"
    message: str
    penalty: float


@dataclass
class VerificationResult:
    passed: bool
    total_score: float  # [-1.0, 1.0]
    issues: list[VerificationIssue] = field(default_factory=list)
    reward_components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_score": round(self.total_score, 4),
            "issues": [
                {
                    "code": i.code,
                    "severity": i.severity,
                    "message": i.message,
                    "penalty": i.penalty,
                }
                for i in self.issues
            ],
            "reward_components": self.reward_components,
        }


class HallucinationVerifier:
    """Validates coordinates, stone occupancy, legality, liberties/eyes, evals, tags, language, and diagrams."""

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        strict_textbook_format: bool = False,
    ) -> None:
        self.strict_textbook_format = strict_textbook_format
        self.weights = {
            "pass_bonus": 1.0,
            "coord_penalty": -0.4,
            "occupancy_penalty": -0.5,
            "legality_penalty": -0.6,
            "liberty_eye_penalty": -0.5,
            "eval_direction_penalty": -0.5,
            "ungrounded_penalty": -0.4,
            "raw_tag_leak_penalty": -0.6,
            "language_leak_penalty": -0.5,
            "diagram_penalty": -0.4,
            **(weights or {}),
        }

    def _collect_all_boards(self, board: GoBoard, tool_trace: list[ToolInvocationRecord]) -> list[GoBoard]:
        boards = [board]
        for rec in tool_trace:
            boards.extend(rec.simulated_boards)
        return boards

    def _collect_eval_snapshots(self, tool_trace: list[ToolInvocationRecord]) -> list[dict[str, float]]:
        """Collect all (wr_black, score_black) observations reported across tool calls."""
        snaps: list[dict[str, float]] = []
        for rec in tool_trace:
            res = rec.result
            name = rec.tool_name
            if name == "analyze_position":
                if "winrate_black" in res and "score_lead_black" in res:
                    snaps.append({"wr_b": float(res["winrate_black"]), "score_b": float(res["score_lead_black"])})
                for m in res.get("top_moves", []):
                    if "winrate_black" in m and "score_lead_black" in m:
                        snaps.append({"wr_b": float(m["winrate_black"]), "score_b": float(m["score_lead_black"])})
            elif name == "compare_moves":
                for key in ("move_a", "move_b"):
                    sub = res.get(key, {})
                    if "winrate_black" in sub and "score_lead_black" in sub:
                        snaps.append({"wr_b": float(sub["winrate_black"]), "score_b": float(sub["score_lead_black"])})
            elif name == "simulate_sequence":
                ev = res.get("evaluation", {})
                if "end_winrate_black" in ev and "end_score_lead_black" in ev:
                    snaps.append({"wr_b": float(ev["end_winrate_black"]), "score_b": float(ev["end_score_lead_black"])})
                for m in ev.get("best_continuation", []):
                    if "winrate_black" in m and "score_lead_black" in m:
                        snaps.append({"wr_b": float(m["winrate_black"]), "score_b": float(m["score_lead_black"])})
            elif name == "probe_tenuki":
                p = res.get("player", "B")
                for key in ("normal_eval_for_player", "after_tenuki_eval_for_player"):
                    sub = res.get(key, {})
                    if "winrate" in sub and "score_lead" in sub:
                        wr = float(sub["winrate"])
                        sc = float(sub["score_lead"])
                        snaps.append(
                            {
                                "wr_b": wr if p == "B" else 1.0 - wr,
                                "score_b": sc if p == "B" else -sc,
                            }
                        )
            elif name == "solve_local_region":
                p = res.get("player", "B")
                if "root_winrate_for_player" in res and "root_score_for_player" in res:
                    wr = float(res["root_winrate_for_player"])
                    sc = float(res["root_score_for_player"])
                    snaps.append({"wr_b": wr if p == "B" else 1.0 - wr, "score_b": sc if p == "B" else -sc})
            elif name == "build_textbook_diagrams":
                if "root_winrate_black" in res and "root_score_lead_black" in res:
                    snaps.append(
                        {"wr_b": float(res["root_winrate_black"]), "score_b": float(res["root_score_lead_black"])}
                    )
                for d in res.get("diagrams", []):
                    if "winrate_black" in d and "score_lead_black" in d:
                        snaps.append({"wr_b": float(d["winrate_black"]), "score_b": float(d["score_lead_black"])})
        return snaps

    def verify(
        self, response_text: str, board: GoBoard, tool_trace: list[ToolInvocationRecord]
    ) -> VerificationResult:
        issues: list[VerificationIssue] = []
        rewards: dict[str, float] = {}
        all_boards = self._collect_all_boards(board, tool_trace)
        eval_snaps = self._collect_eval_snapshots(tool_trace)

        # 1. Coordinate validity
        valid_coords, invalid_coords = extract_gtp_coords(response_text, board.size)
        if invalid_coords:
            pen = self.weights["coord_penalty"]
            issues.append(
                VerificationIssue(
                    code="invalid_coordinate",
                    severity="error",
                    message=f"Invalid GTP coordinates mentioned: {invalid_coords}",
                    penalty=pen,
                )
            )
            rewards["coord"] = pen

        # 2. Board occupancy & stone color grounding
        # Match explicit claims like "Q16에 있는 흑돌", "Q16 흑 그룹", "Q16(흑)"
        occ_pattern = re.compile(
            r"(?<![A-Za-z0-9_])([A-HJ-T](?:1[0-9]|[1-9]))(?![A-Za-z0-9_])(?:\s*\(\s*(흑|백)\s*\)|\s*(?:에\s*(?:있는|놓인|자리한)\s*)?(흑돌|백돌|흑\s*그룹|백\s*그룹|흑\s*돌|백\s*돌))"
        )
        for m in occ_pattern.finditer(response_text):
            coord = m.group(1).upper()
            claimed_ko = (m.group(2) or m.group(3) or "").strip()
            claimed_color = "B" if claimed_ko.startswith("흑") else "W"
            matched_any_board = any(b.stone_at(coord) == claimed_color for b in all_boards)
            if not matched_any_board:
                actual = board.stone_at(coord)
                pen = self.weights["occupancy_penalty"]
                issues.append(
                    VerificationIssue(
                        code="stone_occupancy_mismatch",
                        severity="error",
                        message=f"Claimed {coord} is {claimed_color}, but root stone is {actual} and no simulated state matches.",
                        penalty=pen,
                    )
                )
                rewards["occupancy"] = pen
                break

        # 3. Move legality grounding for explicit recommended moves
        rec_pattern = re.compile(
            r"(?:추천수|최선(?:의\s*수)?|추천|후보수|recommended\s*move)\s*[:：]?\s*\*{0,2}([A-HJ-T](?:1[0-9]|[1-9]))(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        for m in rec_pattern.finditer(response_text):
            mv = m.group(1).upper()
            legal_root, reason = board.is_legal(board.to_play, mv)
            if not legal_root:
                # Allow if it's a recommended continuation in a simulated board
                legal_sim = any(b.is_legal(b.to_play, mv)[0] for b in all_boards[1:])
                if not legal_sim:
                    pen = self.weights["legality_penalty"]
                    issues.append(
                        VerificationIssue(
                            code="illegal_recommended_move",
                            severity="error",
                            message=f"Recommended move {mv} is illegal on root board ({reason}).",
                            penalty=pen,
                        )
                    )
                    rewards["legality"] = pen
                    break

        # 4. Liberty & eye-count consistency
        lib_pattern = re.compile(
            r"(?<![A-Za-z0-9_])([A-HJ-T](?:1[0-9]|[1-9]))(?![A-Za-z0-9_])[^.\n]{0,30}?활로\s*(?:가|는|은|:)?\s*(\d+)\s*(?:개|수)"
        )
        for m in lib_pattern.finditer(response_text):
            coord = m.group(1).upper()
            claimed_libs = int(m.group(2))
            found_groups = [b.get_group(coord) for b in all_boards if b.get_group(coord) is not None]
            if not found_groups:
                pen = self.weights["liberty_eye_penalty"]
                issues.append(
                    VerificationIssue(
                        code="liberty_on_empty_point",
                        severity="error",
                        message=f"Claimed {coord} has {claimed_libs} liberties, but no stone exists at {coord}.",
                        penalty=pen,
                    )
                )
                rewards["liberty_eye"] = pen
                break
            if not any(len(g.liberties) == claimed_libs for g in found_groups if g is not None):
                actual_libs = len(found_groups[0].liberties) if found_groups[0] else None
                pen = self.weights["liberty_eye_penalty"]
                issues.append(
                    VerificationIssue(
                        code="liberty_count_mismatch",
                        severity="error",
                        message=f"Claimed {coord} has {claimed_libs} liberties, actual root liberties={actual_libs}.",
                        penalty=pen,
                    )
                )
                rewards["liberty_eye"] = pen
                break

        # Check false "완생/두 집 확정" claims against check_group_vitality & board
        for rec in tool_trace:
            if rec.tool_name == "check_group_vitality" and "group" in rec.result:
                anchor = rec.result["group"]["anchor"]
                verdict = rec.result.get("verdict")
                true_eyes = len(rec.result["group"].get("true_eyes", []))
                if verdict in ("unsettled_weak", "critical_in_danger", "likely_dead") and true_eyes < 2:
                    # Check if response falsely claims this anchor is already unconditionally alive / 두 집 완생
                    false_life_re = re.compile(
                        rf"(?<![A-Za-z0-9_]){re.escape(anchor)}(?![A-Za-z0-9_])[^.\n]{{0,45}}(?:이미\s*완생|두\s*집\s*(?:이\s*)?확정|완생\s*상태)"
                    )
                    if false_life_re.search(response_text):
                        pen = self.weights["liberty_eye_penalty"]
                        issues.append(
                            VerificationIssue(
                                code="false_life_claim",
                                severity="error",
                                message=f"Claimed {anchor} is already alive with 2 eyes, but vitality verdict is {verdict} (true_eyes={true_eyes}).",
                                penalty=pen,
                            )
                        )
                        rewards["liberty_eye"] = pen
                        break

        # 5. Evaluation direction & numeric consistency
        wr_pattern = re.compile(r"(흑|백)\s*승률\s*(?:약\s*)?([0-9]+(?:\.[0-9]+)?)\s*%")
        score_pattern = re.compile(r"(흑|백)\s*(?:이|가)?\s*\+?([0-9]+(?:\.[0-9]+)?)\s*집\s*(?:우세|유리|앞섬|리드)")

        has_numeric_eval_claim = bool(wr_pattern.search(response_text) or score_pattern.search(response_text))
        if has_numeric_eval_claim and not eval_snaps:
            pen = self.weights["ungrounded_penalty"]
            issues.append(
                VerificationIssue(
                    code="ungrounded_eval_numbers",
                    severity="error",
                    message="Response states numeric winrate/score lead without any evaluation tool call.",
                    penalty=pen,
                )
            )
            rewards["ungrounded"] = pen

        if eval_snaps:
            for m in wr_pattern.finditer(response_text):
                side = "B" if m.group(1) == "흑" else "W"
                claimed_pct = float(m.group(2))
                matched = any(
                    abs(((s["wr_b"] if side == "B" else 1.0 - s["wr_b"]) * 100.0) - claimed_pct) <= 3.5
                    for s in eval_snaps
                )
                if not matched:
                    pen = self.weights["eval_direction_penalty"]
                    issues.append(
                        VerificationIssue(
                            code="winrate_mismatch",
                            severity="error",
                            message=f"Claimed {m.group(1)} winrate {claimed_pct}% does not match tool outputs.",
                            penalty=pen,
                        )
                    )
                    rewards["eval_direction"] = pen
                    break

            for m in score_pattern.finditer(response_text):
                side = "B" if m.group(1) == "흑" else "W"
                claimed_pts = float(m.group(2))
                matched = any(
                    abs((s["score_b"] if side == "B" else -s["score_b"]) - claimed_pts) <= 1.8
                    for s in eval_snaps
                )
                if not matched:
                    pen = self.weights["eval_direction_penalty"]
                    issues.append(
                        VerificationIssue(
                            code="score_lead_mismatch",
                            severity="error",
                            message=f"Claimed {m.group(1)} +{claimed_pts} pts contradicts tool score outputs.",
                            penalty=pen,
                        )
                    )
                    rewards["eval_direction"] = pen
                    break

        # 6. Tool grounding requirement if user got technical facts without any tool call
        if not tool_trace:
            pen = self.weights["ungrounded_penalty"]
            issues.append(
                VerificationIssue(
                    code="no_tools_called",
                    severity="error",
                    message="Zero verification tools were called before answering.",
                    penalty=pen,
                )
            )
            rewards["ungrounded"] = pen

        # 7. Raw tag leakage check (<tool_call>, <tool_response>, <|im_start|>, <|im_end|>)
        if re.search(r"</?(?:tool_call|tool_response)\b|<\|im_(?:start|end)\|>", response_text, re.IGNORECASE):
            pen = self.weights["raw_tag_leak_penalty"]
            issues.append(
                VerificationIssue(
                    code="raw_tag_leakage",
                    severity="error",
                    message="Response leaked internal tool/chat template tags.",
                    penalty=pen,
                )
            )
            rewards["raw_tag_leak"] = pen

        # 8. Foreign language leakage check (Simplified/unexpected Chinese sentences outside short Korean Hanja parens)
        text_no_parens = re.sub(r"\([\u4e00-\u9fff]{1,4}\)", "", response_text)
        has_long_cjk = bool(re.search(r"[\u4e00-\u9fff]{4,}", text_no_parens))
        has_simplified_leak = bool(
            re.search(r"[这那吗呢吧个为对会说时来后们国学问选择应该结果局面没里着过给让把被]", text_no_parens)
        )
        if has_long_cjk or has_simplified_leak:
            pen = self.weights["language_leak_penalty"]
            issues.append(
                VerificationIssue(
                    code="foreign_language_leak",
                    severity="error",
                    message="Response contains non-Korean Chinese text leakage.",
                    penalty=pen,
                )
            )
            rewards["language_leak"] = pen

        # 9. Textbook diagram number consistency (<1도>..<N도>)
        dia_recs = [
            r
            for r in tool_trace
            if r.tool_name == "build_textbook_diagrams"
            and isinstance(r.result, dict)
            and r.result.get("diagrams")
        ]
        if dia_recs:
            n_dia = len(dia_recs[-1].result["diagrams"])
            cited_nums = [int(m.group(1)) for m in re.finditer(r"<\s*(\d+)\s*도\s*>", response_text)]
            out_of_range = [n for n in cited_nums if n < 1 or n > n_dia]
            if out_of_range:
                pen = self.weights["diagram_penalty"]
                issues.append(
                    VerificationIssue(
                        code="invalid_diagram_number",
                        severity="error",
                        message=f"Cited out-of-range textbook diagram(s) {out_of_range}; only 1..{n_dia} exist.",
                        penalty=pen,
                    )
                )
                rewards["diagram"] = pen
            elif self.strict_textbook_format:
                required_nums = set(range(1, min(3, n_dia) + 1))
                missing_nums = sorted(required_nums - set(cited_nums))
                if missing_nums:
                    pen = self.weights["diagram_penalty"]
                    issues.append(
                        VerificationIssue(
                            code="missing_textbook_diagrams",
                            severity="error",
                            message=f"Textbook format requires citations for diagrams {missing_nums}.",
                            penalty=pen,
                        )
                    )
                    rewards["diagram"] = pen

        errors = [i for i in issues if i.severity == "error"]
        if not errors:
            score = self.weights["pass_bonus"]
            rewards["pass_bonus"] = score
        else:
            score = max(-1.0, sum(i.penalty for i in errors))

        return VerificationResult(
            passed=(len(errors) == 0),
            total_score=score,
            issues=issues,
            reward_components=rewards,
        )

    def compute_reward(
        self, response_text: str, board: GoBoard, tool_trace: list[ToolInvocationRecord]
    ) -> float:
        """Scalar reward in [-1.0, 1.0] for DPO/GRPO training."""
        return self.verify(response_text, board, tool_trace).total_score
