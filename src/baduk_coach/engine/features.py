"""Neuro-symbolic Go feature extraction combining Layer 1 exact board state and Layer 2 KataGo outputs."""

from __future__ import annotations

from typing import Any

from baduk_coach.coords import REGION_LABELS_KO, get_region_name
from baduk_coach.core.board import GoBoard, StoneGroup
from baduk_coach.engine.base import EngineAnalysis


def compute_9_region_ownership(ownership: list[float], size: int = 19) -> dict[str, dict[str, Any]]:
    """Aggregate KataGo ownership (+1 Black, -1 White) across the 9 board regions."""
    buckets: dict[str, list[float]] = {k: [] for k in REGION_LABELS_KO}
    for r in range(size):
        for c in range(size):
            reg = get_region_name(r, c, size)
            buckets[reg].append(float(ownership[r * size + c]))

    summary: dict[str, dict[str, Any]] = {}
    for reg, vals in buckets.items():
        net_black = sum(vals)
        black_pts = sum(max(0.0, v) for v in vals)
        white_pts = sum(max(0.0, -v) for v in vals)
        summary[reg] = {
            "label_ko": REGION_LABELS_KO[reg],
            "net_black": round(net_black, 2),
            "black_expected_points": round(black_pts, 2),
            "white_expected_points": round(white_pts, 2),
            "dominant": "B" if net_black > 1.0 else ("W" if net_black < -1.0 else "even"),
        }
    return summary


def diff_9_region_ownership(
    own_a: list[float], own_b: list[float], size: int = 19, perspective: str = "B"
) -> dict[str, dict[str, Any]]:
    """Compute per-region ownership shift (move A minus move B) from `perspective`'s point of view."""
    reg_a = compute_9_region_ownership(own_a, size)
    reg_b = compute_9_region_ownership(own_b, size)
    sign = 1.0 if perspective.upper().startswith("B") else -1.0
    deltas: dict[str, dict[str, Any]] = {}
    for reg in REGION_LABELS_KO:
        delta_black = reg_a[reg]["net_black"] - reg_b[reg]["net_black"]
        deltas[reg] = {
            "label_ko": REGION_LABELS_KO[reg],
            "delta_for_player": round(sign * delta_black, 2),
            "a_net_black": reg_a[reg]["net_black"],
            "b_net_black": reg_b[reg]["net_black"],
        }
    return deltas


def group_ownership_stats(
    group: StoneGroup, ownership: list[float], ownership_stdev: list[float] | None, size: int
) -> dict[str, float]:
    """Compute signed ownership (from the group's own color perspective) and stdev."""
    sign = 1.0 if group.color == "B" else -1.0
    vals = [sign * float(ownership[r * size + c]) for r, c in group.stones]
    mean_own = sum(vals) / len(vals)
    min_own = min(vals)
    mean_std = 0.0
    if ownership_stdev:
        stds = [float(ownership_stdev[r * size + c]) for r, c in group.stones]
        mean_std = sum(stds) / len(stds)
    return {
        "mean_ownership": round(mean_own, 3),
        "min_ownership": round(min_own, 3),
        "mean_stdev": round(mean_std, 3),
    }


def assess_weak_groups(board: GoBoard, analysis: EngineAnalysis) -> list[dict[str, Any]]:
    """Fuse Layer 1 eyes/liberties with Layer 2 KataGo ownership to identify weak/unsettled groups."""
    groups = board.get_all_groups()
    ownership = analysis.ownership or [0.0] * (board.size * board.size)
    stdev = analysis.ownership_stdev
    assessed: list[dict[str, Any]] = []

    for g in groups:
        stats = group_ownership_stats(g, ownership, stdev, board.size)
        nlibs = len(g.liberties)
        neyes = len(g.true_eyes)
        mean_own = stats["mean_ownership"]
        mean_std = stats["mean_stdev"]

        if g.unconditionally_alive or (neyes >= 2 and mean_own >= 0.75):
            status = "alive_settled"
            is_weak = False
        elif mean_own < -0.55 and neyes < 2:
            status = "likely_dead"
            is_weak = True
        elif nlibs == 1 or (nlibs == 2 and mean_own < 0.45):
            status = "critical"
            is_weak = True
        elif neyes < 2 and (mean_own < 0.72 or mean_std >= 0.28 or (nlibs <= 2 and mean_own < 0.85)):
            status = "unsettled"
            is_weak = True
        elif neyes == 1 and mean_own < 0.85:
            status = "thin"
            is_weak = True
        else:
            status = "settled"
            is_weak = False

        if is_weak:
            # Classify sector for quick location grounding
            r0, c0 = g.stones[0]
            reg = get_region_name(r0, c0, board.size)
            assessed.append(
                {
                    "color": g.color,
                    "anchor": g.gtp_stones[0],
                    "region": reg,
                    "region_ko": REGION_LABELS_KO[reg],
                    "stone_count": len(g.stones),
                    "stones": g.gtp_stones,
                    "liberties": nlibs,
                    "gtp_liberties": g.gtp_liberties,
                    "true_eyes": g.true_eyes,
                    "false_eyes": g.false_eyes,
                    "mean_ownership": mean_own,
                    "mean_stdev": mean_std,
                    "status": status,
                }
            )

    # Sort most urgent / unsettled first
    priority = {"critical": 0, "unsettled": 1, "thin": 2, "likely_dead": 3}
    assessed.sort(key=lambda x: (priority.get(x["status"], 9), x["liberties"], x["mean_ownership"]))
    return assessed


def summarize_position_facts(board: GoBoard, analysis: EngineAnalysis) -> dict[str, Any]:
    """Produce a complete neuro-symbolic summary of the board state and evaluation."""
    player = board.to_play
    weak_groups = assess_weak_groups(board, analysis)
    tactical = board.get_tactical_alerts()
    regions = compute_9_region_ownership(analysis.ownership, board.size) if analysis.ownership else {}
    top_moves = [m.to_dict(perspective=player) for m in analysis.move_infos[:5]]
    return {
        "board_size": board.size,
        "move_number": len(board.move_history),
        "to_play": player,
        "komi": board.komi,
        "rules": board.rules,
        "last_move": board.move_history[-1] if board.move_history else None,
        "engine_source": analysis.raw_response.get("engine", "katago"),
        "visits": analysis.visits,
        "winrate_black": round(analysis.winrate_black, 4),
        "score_lead_black": round(analysis.score_lead_black, 2),
        "winrate_to_play": round(analysis.winrate_for(player), 4),
        "score_lead_to_play": round(analysis.score_lead_for(player), 2),
        "leading_side": "B" if analysis.score_lead_black > 0.3 else ("W" if analysis.score_lead_black < -0.3 else "even"),
        "top_moves": top_moves,
        "weak_groups": weak_groups,
        "tactical_alerts": tactical,
        "region_ownership": regions,
    }
