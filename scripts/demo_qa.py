"""End-to-end QA demo exercising all 7 verification tools + follow-ups on a real SGF game."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _engine_loader import load_engine
from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.tools.toolkit import BadukToolkit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end 7-tool QA demo on sample SGF")
    parser.add_argument("--sgf", default=str(ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"))
    parser.add_argument("--move", type=int, default=34)
    parser.add_argument("--engine", choices=["auto", "katago", "mock"], default="auto")
    parser.add_argument("--visits", type=int, default=60)
    args = parser.parse_args()

    game = load_sgf(args.sgf)
    board, meta = board_at_move(game, args.move)
    engine = load_engine(args.engine)
    render_dir = ROOT / "renders" / "demo_qa"
    toolkit = BadukToolkit(board=board, engine=engine, output_dir=render_dir, default_visits=args.visits)
    agent = BadukCoachAgent(board=board, toolkit=toolkit, backend=DeterministicToolPlannerBackend())

    questions = [
        "지금 국면 전체 형세와 우변 R11 백 돌 그룹이 미생인지, 근거를 만들어야 하는지 밖으로 뛰어야 하는지 알려줘.",
        "그럼 여기서 흑이 Q12 대신 N14로 두면 실리와 세력 균형이 어떻게 달라져?",
        "만약 흑이 Q12 두고 백이 O13으로 받으면 형세와 단수/활로 변화가 어떻게 돼?",
        "여기서 흑이 손 빼고 다른 곳(테누키)에 두면 백이 어디로 응징하고 몇 집 손해인가요?",
        "우상귀(M12:T19) 부분 수읽기만 국지적으로 보면 흑의 최선 수순이 어떻게 되나요?",
    ]

    all_tools_seen: set[str] = set()
    try:
        print(f"Loaded SGF move #{meta['move_number']} | to_play={board.to_play} | SGF comment: {meta['comment']}\n")
        for idx, q in enumerate(questions, start=1):
            res = agent.ask(q)
            tools_used = [tc["name"] for tc in res.tool_calls]
            all_tools_seen.update(tools_used)
            print(f"=== Q{idx}: {q}")
            print(f"Tools ({len(tools_used)}): {tools_used}")
            print(f"Verifier: passed={res.verification.passed}, score={res.verification.total_score}, issues={res.verification.issues}")
            if res.rendered_images:
                print(f"Images: {res.rendered_images}")
            print(res.answer)
            print()

        print(f"ALL TOOLS EXERCISED ({len(all_tools_seen)}/7): {sorted(all_tools_seen)}")
        traj = agent.export_trajectory()
        print(f"Trajectory all_passed={traj.all_passed}, total_images={len(traj.rendered_images)}")
        assert len(all_tools_seen) == 7, f"Expected all 7 tools exercised, got {all_tools_seen}"
        assert traj.all_passed, "One or more answers failed HallucinationVerifier!"
    finally:
        engine.close()


if __name__ == "__main__":
    main()
