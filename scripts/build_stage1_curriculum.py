"""Build Stage 1 (30급 → 20급) zero-leakage train & held-out Promotion Exam JSONL datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baduk_coach.curriculum import evaluate_stage1_predictions, generate_stage1_dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 1 (30급→20급) Go curriculum train & exam sets")
    parser.add_argument("--train-count", type=int, default=20000)
    parser.add_argument("--exam-count", type=int, default=400)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--exam-seed", type=int, default=999999)
    parser.add_argument("--sizes", default="9,19", help="Comma-separated board sizes e.g. '9,19'")
    parser.add_argument("--output-dir", default=str(ROOT / "data" / "curriculum"))
    args = parser.parse_args()

    sizes = tuple(int(s.strip()) for s in args.sizes.split(",") if s.strip())
    out_dir = Path(args.output_dir)

    train_rows = generate_stage1_dataset(count=args.train_count, seed=args.train_seed, board_sizes=sizes)
    exam_rows = generate_stage1_dataset(count=args.exam_count, seed=args.exam_seed, board_sizes=sizes)

    # Ensure zero board overlap / ID overlap and verify oracle 100% pass on exam
    oracle_check = evaluate_stage1_predictions(exam_rows, [r["answer_text"] for r in exam_rows])
    if oracle_check["overall_accuracy"] < 1.0:
        raise RuntimeError(f"Oracle self-check failed: {oracle_check['sample_failures']}")

    train_path = out_dir / "stage1_train.jsonl"
    exam_path = out_dir / "stage1_exam.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(exam_path, exam_rows)

    summary = {
        "train_jsonl": str(train_path),
        "train_count": len(train_rows),
        "train_skill_counts": dict(Counter(r["skill_id"] for r in train_rows)),
        "exam_jsonl": str(exam_path),
        "exam_count": len(exam_rows),
        "exam_skill_counts": dict(Counter(r["skill_id"] for r in exam_rows)),
        "oracle_exam_accuracy": oracle_check["overall_accuracy"],
        "oracle_promoted": oracle_check["promoted_to_stage2"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
