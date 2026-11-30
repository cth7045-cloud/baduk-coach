"""Build real SGF commentary corpus + verifier-filtered multi-turn tool-calling datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _engine_loader import load_engine
from baduk_coach.data.sgf_corpus import build_sgf_commentary_corpus
from baduk_coach.data.trajectory_collector import collect_trajectories_from_sgf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build baduk-coach SFT/DPO/GRPO datasets from SGFs")
    parser.add_argument("--sgf-dir", default=str(ROOT / "data" / "sample_games"))
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "generated"))
    parser.add_argument("--engine", choices=["auto", "katago", "mock"], default="auto")
    parser.add_argument("--visits", type=int, default=60)
    args = parser.parse_args()

    sgf_files = sorted(Path(args.sgf_dir).rglob("*.sgf"))
    if not sgf_files:
        raise FileNotFoundError(f"No .sgf files found in {args.sgf_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = load_engine(args.engine)
    try:
        corpus_res = build_sgf_commentary_corpus(
            sgf_paths=sgf_files,
            engine=engine,
            output_jsonl=out_dir / "sgf_corpus.jsonl",
            render_dir=out_dir / "renders" / "sgf_corpus",
            visits=args.visits,
        )
        traj_res = collect_trajectories_from_sgf(
            sgf_paths=sgf_files,
            engine=engine,
            output_dir=out_dir,
            visits=args.visits,
        )
        print(json.dumps({"sgf_corpus": corpus_res, "trajectories": traj_res}, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
