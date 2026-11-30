"""Collect verifier-filtered multi-turn Tool-Calling trajectories and DPO/GRPO datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend, LLMBackend
from baduk_coach.core.board import GoBoard
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.engine.base import AnalysisEngine
from baduk_coach.engine.features import assess_weak_groups
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.verifier.checker import HallucinationVerifier
from baduk_coach.vision.renderer import BoardRenderer


def generate_question_suite(board: GoBoard, engine: AnalysisEngine, visits: int = 60) -> list[list[str]]:
    """Build multi-turn free-form Go question episodes tailored to the actual board state."""
    ana = engine.analyze(board, max_visits=visits, include_ownership=True, include_ownership_stdev=True)
    tops = ana.move_infos
    weak_groups = assess_weak_groups(board, ana)
    episodes: list[list[str]] = []

    if len(tops) >= 2:
        ma, mb = tops[0].move, tops[1].move
        pv_follow = tops[1].pv[:2] if len(tops[1].pv) >= 2 else [mb]
        ep1 = [
            f"여기서 {ma} 대신 {mb}로 두면 형세와 실리/세력 균형이 어떻게 달라져?",
            f"그럼 { ' 두고 '.join(pv_follow) }로 진행되면 손익이 어때?",
        ]
        episodes.append(ep1)

    if weak_groups:
        wg = weak_groups[0]
        anchor = wg["anchor"]
        color_ko = "흑" if wg["color"] == "B" else "백"
        episodes.append(
            [
                f"{anchor} 쪽 {color_ko} 돌 그룹 지금 미생이야? 근거를 만들어야 해, 중앙으로 뛰어야 해?",
                "만약 여기서 손을 빼면 상대가 어떻게 응징하고 몇 집 손해 봐?",
            ]
        )
    else:
        episodes.append(
            [
                "지금 국면에서 손을 빼면(테누키) 상대의 가장 아픈 응징 수순은 뭐고, 선수 자리인가요?",
                "우하귀 부분 수읽기만 놓고 보면 최선의 진행이 어떻게 돼?",
            ]
        )

    return episodes


def _make_corrupted_hallucination(good_answer: str, board: GoBoard) -> str:
    """Create a synthetic negative (hallucinated) example for DPO preference pairs."""
    # Flip Black/White or inject invalid coordinate I10 for verifier-rejected contrast
    neg = good_answer.replace("흑 승률", "백 승률").replace("흑 +", "백 +")
    if neg == good_answer:
        neg = f"I10 자리가 급소이며 활로 99개로 이미 완생입니다.\n{good_answer}"
    return neg


def collect_trajectories_from_sgf(
    sgf_paths: list[str | Path],
    engine: AnalysisEngine,
    output_dir: str | Path = "data/generated",
    backend: LLMBackend | None = None,
    move_numbers: list[int] | None = None,
    visits: int = 60,
) -> dict[str, Any]:
    """Run BadukCoachAgent across SGF positions, filter with HallucinationVerifier, and export SFT/DPO/GRPO files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = out_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)

    renderer = BoardRenderer()
    verifier = HallucinationVerifier()
    active_backend = backend or DeterministicToolPlannerBackend()

    sft_path = out_dir / "sft_trajectories.jsonl"
    dpo_path = out_dir / "dpo_pairs.jsonl"
    grpo_path = out_dir / "grpo_prompts.jsonl"

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    total_episodes = 0
    passed_episodes = 0

    for sgf_file in sgf_paths:
        game = load_sgf(sgf_file)
        total_moves = max(1, len(game.mainline()) - 1)
        targets = move_numbers or sorted(
            {
                min(total_moves, max(6, total_moves // 3)),
                min(total_moves, max(10, (2 * total_moves) // 3)),
                total_moves,
            }
        )

        for mv in targets:
            board, _ = board_at_move(game, mv)
            episodes = generate_question_suite(board, engine, visits=visits)
            for ep_idx, questions in enumerate(episodes):
                total_episodes += 1
                tk = BadukToolkit(
                    board=board,
                    engine=engine,
                    renderer=renderer,
                    output_dir=render_dir / f"m{mv}_ep{ep_idx}",
                    default_visits=visits,
                )
                agent = BadukCoachAgent(
                    board=board,
                    toolkit=tk,
                    backend=active_backend,
                    verifier=verifier,
                )
                last_turn = None
                for q in questions:
                    last_turn = agent.ask(q)
                    grpo_rows.append(
                        {
                            "prompt": q,
                            "board": board.to_katago_query_base(),
                            "sgf_file": str(sgf_file),
                            "move_number": mv,
                        }
                    )

                traj = agent.export_trajectory()
                if traj.all_passed:
                    passed_episodes += 1
                    sft_rows.append(
                        {
                            "source": "tool_trajectory",
                            "sgf_file": str(sgf_file),
                            "move_number": mv,
                            **traj.to_sharegpt_dict(),
                        }
                    )
                    if last_turn is not None:
                        rejected = _make_corrupted_hallucination(last_turn.answer, board)
                        if not verifier.verify(rejected, board, tk.trace).passed:
                            dpo_rows.append(
                                {
                                    "prompt": questions[-1],
                                    "chosen": last_turn.answer,
                                    "rejected": rejected,
                                    "board": board.to_katago_query_base(),
                                }
                            )

    for path, rows in ((sft_path, sft_rows), (dpo_path, dpo_rows), (grpo_path, grpo_rows)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "total_episodes": total_episodes,
        "passed_episodes": passed_episodes,
        "sft_jsonl": str(sft_path),
        "sft_count": len(sft_rows),
        "dpo_jsonl": str(dpo_path),
        "dpo_count": len(dpo_rows),
        "grpo_jsonl": str(grpo_path),
        "grpo_count": len(grpo_rows),
    }
