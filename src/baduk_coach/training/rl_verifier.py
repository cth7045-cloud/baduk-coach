"""Stage 2 Vast.ai RL alignment (DPO & GRPO) wired to HallucinationVerifier rewards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from baduk_coach.core.board import GoBoard
from baduk_coach.engine.mock import HeuristicFallbackEngine
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.verifier.checker import HallucinationVerifier


def reconstruct_board_from_dict(board_dict: dict[str, Any]) -> GoBoard:
    b = GoBoard(
        size=int(board_dict.get("boardXSize", 19)),
        komi=float(board_dict.get("komi", 6.5)),
        rules=str(board_dict.get("rules", "korean")),
        to_play=str(board_dict.get("initialPlayer", "B")),
    )
    for color, gtp in board_dict.get("initialStones", []):
        b.add_initial_stone(color, gtp)
    for color, gtp in board_dict.get("moves", []):
        b.play(color, gtp, allow_out_of_turn=True)
    return b


def score_completions_with_verifier(
    prompts: list[str],
    completions: list[str],
    boards: list[dict[str, Any]],
    weights: dict[str, float] | None = None,
) -> list[float]:
    """GRPO reward function scoring each completion via Layer 1+2 HallucinationVerifier."""
    verifier = HallucinationVerifier(weights=weights)
    engine = HeuristicFallbackEngine()
    rewards: list[float] = []
    for completion, b_dict in zip(completions, boards):
        board = reconstruct_board_from_dict(b_dict)
        tk = BadukToolkit(board=board, engine=engine)
        tk.analyze_position(visits=40, top_k=3)
        rewards.append(verifier.compute_reward(completion, board, tk.trace))
    return rewards


def run_dpo_or_grpo(
    config_path: str | Path,
    mode: str = "dpo",
    sft_adapter: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    rl_cfg = cfg["rl"][mode]
    data_cfg = cfg["data"]
    jsonl_path = Path(data_cfg["dpo_jsonl"] if mode == "dpo" else data_cfg["grpo_jsonl"])

    rows: list[dict[str, Any]] = []
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

    summary = {
        "mode": mode,
        "jsonl_path": str(jsonl_path),
        "rows": len(rows),
        "output_dir": rl_cfg["output_dir"],
        "sft_adapter": sft_adapter,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    if not rows:
        raise RuntimeError(f"No RL dataset rows at {jsonl_path}. Run scripts/build_dataset.py first.")

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    active_profile = cfg["presets"][cfg.get("active_profile", "rtx4090_24gb")]
    base_model_name = active_profile["model"]["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if sft_adapter:
        model = PeftModel.from_pretrained(model, sft_adapter, is_trainable=True)

    if mode == "dpo":
        from trl import DPOConfig, DPOTrainer

        ds = Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]
        )
        dpo_args = DPOConfig(
            output_dir=rl_cfg["output_dir"],
            beta=float(rl_cfg.get("beta", 0.1)),
            learning_rate=float(rl_cfg.get("learning_rate", 5e-6)),
            num_train_epochs=float(rl_cfg.get("num_train_epochs", 1)),
            bf16=True,
            report_to="none",
        )
        trainer = DPOTrainer(model=model, args=dpo_args, train_dataset=ds, processing_class=tokenizer)
        trainer.train()
    else:
        from trl import GRPOConfig, GRPOTrainer

        weights = rl_cfg.get("verifier_reward_weights")
        ds = Dataset.from_list([{"prompt": r["prompt"], "board": r["board"]} for r in rows])

        def reward_fn(prompts: list[str], completions: list[str], board: list[dict[str, Any]], **kwargs: Any) -> list[float]:
            return score_completions_with_verifier(prompts, completions, board, weights=weights)

        grpo_args = GRPOConfig(
            output_dir=rl_cfg["output_dir"],
            learning_rate=float(rl_cfg.get("learning_rate", 2e-6)),
            num_generations=int(rl_cfg.get("num_generations", 4)),
            max_completion_length=int(rl_cfg.get("max_completion_length", 1024)),
            bf16=True,
            report_to="none",
        )
        trainer = GRPOTrainer(
            model=model, reward_funcs=reward_fn, args=grpo_args, train_dataset=ds, processing_class=tokenizer
        )
        trainer.train()

    model.save_pretrained(rl_cfg["output_dir"])
    summary["trained"] = True
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Verifier-based DPO/GRPO trainer")
    parser.add_argument("--config", default="configs/train_vast_4090_a100.yaml")
    parser.add_argument("--mode", choices=["dpo", "grpo"], default="dpo")
    parser.add_argument("--sft-adapter", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_dpo_or_grpo(args.config, args.mode, args.sft_adapter, args.dry_run), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
