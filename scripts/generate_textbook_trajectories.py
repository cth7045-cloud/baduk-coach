"""Generate verified textbook-style multi-turn Tool-Calling trajectories using an open-source Qwen Teacher + KataGo.

Important: In production (non-dry-run) mode, this script strictly requires a real LLM/VLM Teacher endpoint
(e.g., vLLM serving Qwen/Qwen2.5-14B-Instruct or Qwen/Qwen2.5-32B-Instruct) and NEVER uses deterministic
rule-template text for SFT training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _engine_loader import load_engine
from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend, OpenAICompatibleBackend
from baduk_coach.core.board import GoBoard
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.engine.features import assess_weak_groups
from baduk_coach.knowledge.textbook_kb import SKILL_LEVELS, TextbookKnowledgeBase
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.verifier.checker import HallucinationVerifier
from baduk_coach.vision.renderer import BoardRenderer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def build_diverse_question_episodes(
    board: GoBoard, engine: Any, visits: int = 80
) -> list[list[str]]:
    """Create textbook-aligned multi-turn question episodes tailored to position features."""
    ana = engine.analyze(board, max_visits=visits, include_ownership=True, include_ownership_stdev=True)
    tops = ana.move_infos
    weak_groups = assess_weak_groups(board, ana)
    episodes: list[list[str]] = []

    if len(tops) >= 2:
        ma, mb = tops[0].move, tops[1].move
        pv_follow = tops[1].pv[:2] if len(tops[1].pv) >= 2 else [mb]
        episodes.append(
            [
                f"여기서 {ma} 대신 {mb}로 두면 어떤 수순이 예상되며, 바둑 원리상 무엇이 달라지나요? (<1도>~<4도>로 설명해 주세요)",
                f"그럼 {' 두고 '.join(pv_follow)} 진행 후 손을 빼면 어디가 가장 큰가요?",
            ]
        )

    if weak_groups:
        wg = weak_groups[0]
        anchor = wg["anchor"]
        color_ko = "흑" if wg["color"] == "B" else "백"
        episodes.append(
            [
                f"{wg['region_ko']} {anchor} {color_ko}돌 그룹이 지금 미생인가요? 근거를 먼저 확보해야 하는지 탈출해야 하는지 교과서처럼 알려주세요.",
                "만약 상대가 먼저 공격해 올 때와 아군이 보강할 때의 차이도 비교 도면으로 설명해 주세요.",
            ]
        )
    else:
        episodes.append(
            [
                "지금 국면에서 손을 빼면(테누키) 상대의 가장 아픈 응징 수순은 무엇이고 왜 급소인가요?",
                "우상귀(M12:T19) 국지전만 따로 떼어 보면 최선의 수순과 실패 수순이 어떻게 나뉘나요?",
            ]
        )

    return episodes


def synthesize_textbook_negatives(good_answer: str, tool_trace: list[Any]) -> list[str]:
    """Generate realistic DPO rejected candidates caught by the hardened HallucinationVerifier."""
    negatives: list[str] = []
    # 1. Internal tag leakage (<tool_response>)
    negatives.append(f"<tool_response>\n{good_answer}")
    # 2. Chinese language leakage
    negatives.append(f"这里应该选择直接跳出，不能让对手封锁。\n{good_answer}")
    # 3. Flipped winrate / score
    flipped = good_answer.replace("흑 승률", "백 승률").replace("흑 +", "백 +")
    if flipped != good_answer:
        negatives.append(flipped)
    # 4. Out-of-range textbook diagram citation + invalid coord I10
    negatives.append(f"<9도>에서 I10 자리가 급소이며 활로 99개로 이미 완생입니다.\n{good_answer}")
    return negatives


def run_generation(
    sgf_paths: list[Path],
    output_dir: Path,
    engine_mode: str,
    visits: int,
    moves_per_game: int,
    levels: list[str],
    kb_path: Path | None,
    base_url: str,
    model: str,
    api_key: str,
    dry_run: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    render_dir = output_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)

    engine = load_engine(engine_mode)
    kb = TextbookKnowledgeBase(kb_jsonl_path=kb_path)
    renderer = BoardRenderer()
    verifier = HallucinationVerifier(strict_textbook_format=True)

    if dry_run:
        backend: Any = DeterministicToolPlannerBackend()
    else:
        backend = OpenAICompatibleBackend(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.25,
            timeout_sec=120.0,
        )

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    total_episodes = 0
    passed_episodes = 0

    try:
        for game_idx, sgf_p in enumerate(sgf_paths):
            game = load_sgf(sgf_p)
            total_moves = max(1, len(game.mainline()) - 1)
            step = max(1, total_moves // max(1, moves_per_game))
            targets = sorted({min(total_moves, max(6, i * step)) for i in range(1, moves_per_game + 1)})
            if dry_run:
                targets = targets[:1]

            for mv in targets:
                board, _ = board_at_move(game, mv)
                episodes = build_diverse_question_episodes(board, engine, visits=visits)
                if dry_run:
                    episodes = episodes[:1]

                for ep_idx, questions in enumerate(episodes):
                    lvl = levels[(game_idx + mv + ep_idx) % len(levels)]
                    total_episodes += 1
                    tk = BadukToolkit(
                        board=board,
                        engine=engine,
                        renderer=renderer,
                        output_dir=render_dir / f"g{game_idx}_m{mv}_ep{ep_idx}",
                        default_visits=visits,
                        kb=kb,
                    )
                    agent = BadukCoachAgent(
                        board=board,
                        toolkit=tk,
                        backend=backend,
                        verifier=verifier,
                        skill_level=lvl,
                    )
                    last_turn = None
                    for q in questions[: (1 if dry_run else len(questions))]:
                        last_turn = agent.ask(q)
                        grpo_rows.append(
                            {
                                "prompt": q,
                                "skill_level": lvl,
                                "board": board.to_katago_query_base(),
                                "sgf_file": str(sgf_p),
                                "move_number": mv,
                            }
                        )

                    traj = agent.export_trajectory()
                    if traj.all_passed:
                        passed_episodes += 1
                        sft_rows.append(
                            {
                                "source": "textbook_v2_dryrun" if dry_run else f"teacher:{model}",
                                "skill_level": lvl,
                                "sgf_file": str(sgf_p),
                                "move_number": mv,
                                **traj.to_sharegpt_dict(),
                            }
                        )
                        if last_turn is not None:
                            for neg in synthesize_textbook_negatives(last_turn.answer, tk.trace):
                                ver_neg = verifier.verify(neg, board, tk.trace)
                                if not ver_neg.passed:
                                    dpo_rows.append(
                                        {
                                            "prompt": questions[-1],
                                            "skill_level": lvl,
                                            "chosen": last_turn.answer,
                                            "rejected": neg,
                                            "rejected_issues": [i.code for i in ver_neg.issues],
                                            "board": board.to_katago_query_base(),
                                        }
                                    )
                                    break
    finally:
        engine.close()

    sft_path = output_dir / "sft_textbook_trajectories.jsonl"
    dpo_path = output_dir / "dpo_textbook_pairs.jsonl"
    grpo_path = output_dir / "grpo_textbook_prompts.jsonl"

    if not dry_run:
        for path, rows in ((sft_path, sft_rows), (dpo_path, dpo_rows), (grpo_path, grpo_rows)):
            with path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "dry_run": dry_run,
        "teacher_model": "dry_run_planner" if dry_run else model,
        "kb_entries": len(kb.entries),
        "total_episodes": total_episodes,
        "passed_episodes": passed_episodes,
        "sft_count": len(sft_rows),
        "dpo_count": len(dpo_rows),
        "grpo_count": len(grpo_rows),
        "sft_jsonl": str(sft_path),
        "dpo_jsonl": str(dpo_path),
        "grpo_jsonl": str(grpo_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate textbook-style SFT/DPO/GRPO trajectories via open-source Qwen Teacher + KataGo"
    )
    parser.add_argument("--sgf", action="append", default=[], help="SGF file path (repeatable)")
    parser.add_argument("--sgf-dir", default="", help="Optional directory containing .sgf files")
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "generated" / "textbook"))
    parser.add_argument("--engine", choices=["auto", "katago", "mock"], default="auto")
    parser.add_argument("--visits", type=int, default=100)
    parser.add_argument("--moves-per-game", type=int, default=4)
    parser.add_argument("--kb", default="", help="Optional extracted textbook_principles.jsonl path")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vLLM OpenAI-compatible Teacher URL")
    parser.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct", help="Open-source Teacher model name")
    parser.add_argument("--api-key", default="")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pipeline end-to-end without calling external LLM or writing production SFT files",
    )
    args = parser.parse_args()

    sgf_files: list[Path] = [Path(p) for p in args.sgf]
    if args.sgf_dir:
        sgf_files.extend(sorted(Path(args.sgf_dir).glob("*.sgf")))
    if not sgf_files:
        sgf_files = [ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"]

    if not args.dry_run and not args.base_url:
        raise ValueError("--base-url pointing to a real Teacher LLM (e.g. vLLM Qwen) is required when not in --dry-run.")

    res = run_generation(
        sgf_paths=sgf_files,
        output_dir=Path(args.output_dir),
        engine_mode=args.engine,
        visits=args.visits,
        moves_per_game=args.moves_per_game,
        levels=list(SKILL_LEVELS),
        kb_path=Path(args.kb) if args.kb else None,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
