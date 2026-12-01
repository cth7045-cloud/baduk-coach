"""Objective Stage 1 (30급 → 20급) Promotion Exam grader and scorecard evaluator."""

from __future__ import annotations

import re
from typing import Any

from baduk_coach.coords import is_valid_gtp
from baduk_coach.curriculum.stage1_generator import STAGE1_SKILLS

STAGE1_PASS_OVERALL = 0.90
STAGE1_PASS_PER_SKILL = 0.85

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_COORD_RE = re.compile(r"(?<![A-Za-z0-9_])([A-HJ-Ta-hj-t](?:1[0-9]|[1-9]))(?![A-Za-z0-9_])")


def _extract_valid_moves(text: str, size: int) -> list[str]:
    out: list[str] = []
    for m in _COORD_RE.finditer(text or ""):
        tok = m.group(1).upper()
        if is_valid_gtp(tok, size) and tok not in out:
            out.append(tok)
    return out


def extract_answer_payload(prediction_text: str) -> str:
    """Extract content inside <answer>...</answer>, or fall back to the final non-empty line."""
    txt = (prediction_text or "").strip()
    matches = _ANSWER_TAG_RE.findall(txt)
    if matches:
        return matches[-1].strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_stage1_answer(item: dict[str, Any], prediction_text: str) -> dict[str, Any]:
    """Grade one Stage 1 curriculum prediction against ground_truth + valid_alternatives."""
    skill_id = item["skill_id"]
    gt = item["ground_truth"]
    alts = {str(a).upper() for a in (item.get("valid_alternatives") or [])}
    size = int(item.get("board_size", 19))

    ans_raw = extract_answer_payload(prediction_text)
    ans_up = ans_raw.upper()

    correct = False
    reason = "mismatch"

    if skill_id == "S1_LIBERTY":
        m = re.search(r"\b(\d+)\b", ans_raw)
        if m and int(m.group(1)) == int(gt["liberty_count"]):
            correct = True
            reason = "exact_liberty_count"

    elif skill_id in ("S1_CAPTURE_ESCAPE", "S1_CONNECT_CUT", "S1_DOUBLE_ATARI"):
        coords = _extract_valid_moves(ans_raw, size)
        expected_set = alts or {str(gt["move"]).upper()}
        if coords and coords[0].upper() in expected_set:
            correct = True
            reason = "exact_move"

    elif skill_id == "S1_SHAPE_CHOICE":
        m = re.search(r"\b([AB])\b", ans_up)
        if m and m.group(1) == str(gt["choice"]).upper():
            correct = True
            reason = "exact_choice"

    elif skill_id == "S1_LEGALITY_KO":
        cat = gt["category"]
        if cat == "ko":
            if "불가능" in ans_raw and "패" in ans_raw:
                correct = True
                reason = "ko_illegal_match"
        elif cat == "suicide":
            if "불가능" in ans_raw and ("자충" in ans_raw or "금지" in ans_raw):
                correct = True
                reason = "suicide_illegal_match"
        elif cat == "capture":
            if ("가능" in ans_raw and "불가능" not in ans_raw) and ("따냄" in ans_raw or "가능" in ans_raw):
                correct = True
                reason = "capture_legal_match"

    elif skill_id == "S1_LADDER":
        can_cap = bool(gt["can_capture"])
        if can_cap:
            if "성립" in ans_raw and "불성립" not in ans_raw:
                coords = _extract_valid_moves(ans_raw, size)
                expected_set = alts or {str(gt.get("first_move", "")).upper()}
                if coords and coords[0].upper() in expected_set:
                    correct = True
                    reason = "working_ladder_and_move"
        else:
            if "불성립" in ans_raw:
                correct = True
                reason = "broken_ladder_match"

    elif skill_id == "S1_EYES_SNAPBACK":
        status = gt["status"]
        if status == "완생":
            if "완생" in ans_raw and "미완생" not in ans_raw and "옥집" not in ans_raw:
                correct = True
                reason = "two_eyes_alive_match"
        elif status == "옥집":
            if "옥집" in ans_raw:
                correct = True
                reason = "false_eye_match"
        elif status == "환격":
            coords = _extract_valid_moves(ans_raw, size)
            expected_set = alts or {str(gt["move"]).upper()}
            if coords and coords[0].upper() in expected_set:
                correct = True
                reason = "snapback_move_match"

    return {
        "id": item.get("id"),
        "skill_id": skill_id,
        "correct": correct,
        "extracted_answer": ans_raw,
        "reason": reason,
    }


def evaluate_stage1_predictions(
    exam_items: list[dict[str, Any]],
    predictions: list[str],
    pass_overall: float = STAGE1_PASS_OVERALL,
    pass_per_skill: float = STAGE1_PASS_PER_SKILL,
) -> dict[str, Any]:
    """Evaluate all predictions and decide whether Stage 1 (30급→20급) promotion gate passes."""
    if len(exam_items) != len(predictions):
        raise ValueError(f"Mismatched counts: {len(exam_items)} exam items vs {len(predictions)} predictions")

    per_skill_stats: dict[str, dict[str, Any]] = {
        sid: {"rank": rank, "label_ko": label, "total": 0, "correct": 0, "accuracy": 0.0}
        for sid, rank, label in STAGE1_SKILLS
    }

    details: list[dict[str, Any]] = []
    total_correct = 0
    for item, pred in zip(exam_items, predictions):
        res = grade_stage1_answer(item, pred)
        details.append(res)
        sid = item["skill_id"]
        if sid not in per_skill_stats:
            per_skill_stats[sid] = {"rank": item.get("rank", ""), "label_ko": sid, "total": 0, "correct": 0, "accuracy": 0.0}
        per_skill_stats[sid]["total"] += 1
        if res["correct"]:
            per_skill_stats[sid]["correct"] += 1
            total_correct += 1

    failed_skills: list[str] = []
    for sid, st in per_skill_stats.items():
        if st["total"] > 0:
            st["accuracy"] = round(st["correct"] / st["total"], 4)
            if st["accuracy"] < pass_per_skill:
                failed_skills.append(sid)

    overall_acc = round(total_correct / len(exam_items), 4) if exam_items else 0.0
    promoted = bool(exam_items) and overall_acc >= pass_overall and len(failed_skills) == 0

    return {
        "total": len(exam_items),
        "correct": total_correct,
        "overall_accuracy": overall_acc,
        "pass_threshold_overall": pass_overall,
        "pass_threshold_per_skill": pass_per_skill,
        "promoted_to_stage2": promoted,
        "failed_skills": failed_skills,
        "per_skill": per_skill_stats,
        "sample_failures": [d for d in details if not d["correct"]][:10],
    }
