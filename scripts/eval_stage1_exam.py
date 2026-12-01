"""Run Stage 1 (30급 → 20급) Promotion Exam across Oracle, Blind Text LLM, or Board-LM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baduk_coach.board_lm.features import board_from_dict
from baduk_coach.board_lm.model import HAS_TORCH
from baduk_coach.curriculum.exam import evaluate_stage1_predictions

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if limit and len(rows) >= limit:
                break
    return rows


def _predict_text_llm(
    items: list[dict[str, Any]], base_url: str, model: str, api_key: str = ""
) -> list[str]:
    preds: list[str] = []
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    for it in items:
        board = board_from_dict(it["board"])
        markers_info = []
        if it.get("marker_a"):
            markers_info.append(f"A={it['marker_a']}")
        if it.get("marker_b"):
            markers_info.append(f"B={it['marker_b']}")
        m_str = f"\n표시된 지점: {', '.join(markers_info)}" if markers_info else ""
        prompt = (
            f"바둑판 ({board.size}x{board.size}, 다음 차례: {'흑' if board.to_play == 'B' else '백'}, "
            f"X=흑, O=백, .=빈칸):\n{board.to_ascii()}{m_str}\n\n"
            f"질문: {it['question']}\n"
            "설명 후 마지막 줄에 `<answer>...</answer>`로 핵심 답만 적으세요."
        )
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 256,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = requests.post(
            f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload, timeout=60.0
        )
        resp.raise_for_status()
        preds.append(resp.json()["choices"][0]["message"]["content"])
    return preds


def _predict_board_lm(
    items: list[dict[str, Any]], checkpoint_dir: Path, base_model: str
) -> list[str]:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for --mode board_lm inference.")
    from baduk_coach.board_lm.model import BadukBoardLM

    model = BadukBoardLM.load_pretrained(checkpoint_dir, base_model_name=base_model)
    preds: list[str] = []
    for it in items:
        board = board_from_dict(it["board"])
        ans = model.generate_answer(
            board=board,
            question_ko=it["question"],
            marker_a=it.get("marker_a"),
            marker_b=it.get("marker_b"),
        )
        preds.append(ans)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Stage 1 (30급→20급) Promotion Exam")
    parser.add_argument("--exam", default=str(ROOT / "data" / "curriculum" / "stage1_exam.jsonl"))
    parser.add_argument("--mode", choices=["oracle", "text_llm", "board_lm"], default="oracle")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "stage1_board_lm" / "board_lm_checkpoint"))
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    items = _load_jsonl(Path(args.exam), limit=args.limit)
    if not items:
        raise RuntimeError(f"No exam items found at {args.exam}")

    if args.mode == "oracle":
        preds = [it["answer_text"] for it in items]
    elif args.mode == "text_llm":
        preds = _predict_text_llm(items, base_url=args.base_url, model=args.model, api_key=args.api_key)
    else:
        preds = _predict_board_lm(items, checkpoint_dir=Path(args.checkpoint), base_model=args.base_model)

    report = evaluate_stage1_predictions(items, preds)
    report["mode"] = args.mode

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
