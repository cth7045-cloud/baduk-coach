"""Interactive multi-turn Go QA REPL using BadukCoachAgent."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from rich.console import Console
from rich.panel import Panel

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _engine_loader import load_engine
from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import (
    DeterministicToolPlannerBackend,
    LocalHFQwenBackend,
    OpenAICompatibleBackend,
)
from baduk_coach.core.board import GoBoard
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.tools.toolkit import BadukToolkit


def build_backend(backend_choice: str, model_name: str | None, adapter_path: str | None):
    if backend_choice == "planner":
        return DeterministicToolPlannerBackend()
    if backend_choice == "openai" or (backend_choice == "auto" and os.environ.get("OPENAI_API_KEY")):
        return OpenAICompatibleBackend(
            model=model_name or os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    if backend_choice == "hf":
        return LocalHFQwenBackend(
            model_name_or_path=model_name or "Qwen/Qwen2.5-7B-Instruct",
            adapter_path=adapter_path,
        )
    return DeterministicToolPlannerBackend()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive baduk-coach QA CLI")
    parser.add_argument("--sgf", default=str(ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"))
    parser.add_argument("--move", type=int, default=34, help="Move number to inspect")
    parser.add_argument("--engine", choices=["auto", "katago", "mock"], default="auto")
    parser.add_argument("--backend", choices=["auto", "planner", "openai", "hf"], default="auto")
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--visits", type=int, default=80)
    args = parser.parse_args()

    console = Console()
    sgf_path = Path(args.sgf)
    if sgf_path.exists():
        game = load_sgf(sgf_path)
        board, meta = board_at_move(game, args.move)
    else:
        board = GoBoard(19)
        meta = {"move_number": 0, "comment": ""}

    engine = load_engine(args.engine)
    backend = build_backend(args.backend, args.model, args.adapter)
    toolkit = BadukToolkit(board=board, engine=engine, output_dir=ROOT / "renders" / "cli", default_visits=args.visits)
    agent = BadukCoachAgent(board=board, toolkit=toolkit, backend=backend)

    console.print(
        Panel.fit(
            f"baduk-coach interactive QA | move={meta['move_number']} | to_play={board.to_play}\n"
            "Commands: /board, /move N, /save_traj <path>, /quit",
            title="baduk-coach",
        )
    )

    try:
        while True:
            try:
                user_in = input("\n질문 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in:
                continue
            if user_in == "/quit":
                break
            if user_in == "/board":
                print(board.to_ascii())
                continue
            if user_in.startswith("/move ") and sgf_path.exists():
                n = int(user_in.split()[1])
                board, meta = board_at_move(game, n)
                toolkit = BadukToolkit(
                    board=board, engine=engine, output_dir=ROOT / "renders" / "cli", default_visits=args.visits
                )
                agent = BadukCoachAgent(board=board, toolkit=toolkit, backend=backend)
                print(f"[moved to ply {meta['move_number']}, to_play={board.to_play}]")
                continue
            if user_in.startswith("/save_traj "):
                out_p = Path(user_in.split(maxsplit=1)[1])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(agent.export_trajectory().to_sharegpt_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[saved] {out_p}")
                continue

            res = agent.ask(user_in)
            console.print(f"[dim]Tools called: {[t['name'] for t in res.tool_calls]}[/dim]")
            if res.rendered_images:
                console.print(f"[dim]Rendered PNGs: {res.rendered_images}[/dim]")
            console.print(Panel(res.answer, title=f"Coach (Verified={res.verification.passed}, score={res.verification.total_score:.2f})"))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
