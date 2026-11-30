"""Stage 2 Vast.ai RL alignment (DPO & GRPO) wired to HallucinationVerifier rewards."""

from __future__ import annotations

import argparse
import inspect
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
    model_override: str | None = None,
    load_in_4bit: bool = False,
    max_steps_override: int | None = None,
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

    active_profile = cfg["presets"][cfg.get("active_profile", "rtx4090_24gb")]
    base_model_name = model_override or active_profile["model"]["name_or_path"]

    summary = {
        "mode": mode,
        "model": base_model_name,
        "load_in_4bit": load_in_4bit,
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
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if not bnb_config else None,
        device_map="auto",
    )
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    peft_cfg_for_trainer = None
    if sft_adapter:
        model = PeftModel.from_pretrained(model, sft_adapter, is_trainable=True)
    elif load_in_4bit:
        peft_cfg_for_trainer = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
        )

    out_dir = Path(rl_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "dpo":
        from trl import DPOConfig, DPOTrainer

        ds = Dataset.from_list(
            [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]
        )
        dpo_params = set(inspect.signature(DPOConfig.__init__).parameters.keys())
        dpo_kw: dict[str, Any] = {
            "output_dir": str(out_dir),
            "beta": float(rl_cfg.get("beta", 0.1)),
            "learning_rate": float(rl_cfg.get("learning_rate", 5e-6)),
            "num_train_epochs": float(rl_cfg.get("num_train_epochs", 1)),
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "gradient_checkpointing": True,
            "optim": "paged_adamw_8bit",
            "bf16": True,
            "logging_steps": 1,
            "report_to": "none",
        }
        if max_steps_override is not None:
            dpo_kw["max_steps"] = int(max_steps_override)
        if "max_length" in dpo_params:
            dpo_kw["max_length"] = 2048
        dpo_args = DPOConfig(**dpo_kw)

        trn_params = set(inspect.signature(DPOTrainer.__init__).parameters.keys())
        trn_kw: dict[str, Any] = {"model": model, "args": dpo_args, "train_dataset": ds}
        if "processing_class" in trn_params:
            trn_kw["processing_class"] = tokenizer
        elif "tokenizer" in trn_params:
            trn_kw["tokenizer"] = tokenizer
        if peft_cfg_for_trainer is not None and "peft_config" in trn_params:
            trn_kw["peft_config"] = peft_cfg_for_trainer
        trainer = DPOTrainer(**trn_kw)
        train_result = trainer.train()
    else:
        from trl import GRPOConfig, GRPOTrainer

        weights = rl_cfg.get("verifier_reward_weights")
        ds = Dataset.from_list([{"prompt": r["prompt"], "board": r["board"]} for r in rows])

        def reward_fn(prompts: list[str], completions: list[str], board: list[dict[str, Any]], **kwargs: Any) -> list[float]:
            return score_completions_with_verifier(prompts, completions, board, weights=weights)

        grpo_kw: dict[str, Any] = {
            "output_dir": str(out_dir),
            "learning_rate": float(rl_cfg.get("learning_rate", 2e-6)),
            "num_generations": int(rl_cfg.get("num_generations", 4)),
            "max_completion_length": int(rl_cfg.get("max_completion_length", 1024)),
            "bf16": True,
            "report_to": "none",
        }
        if max_steps_override is not None:
            grpo_kw["max_steps"] = int(max_steps_override)
        grpo_args = GRPOConfig(**grpo_kw)
        trainer = GRPOTrainer(
            model=model, reward_funcs=reward_fn, args=grpo_args, train_dataset=ds, processing_class=tokenizer
        )
        train_result = trainer.train()

    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    summary["trained"] = True
    summary["global_step"] = int(getattr(train_result, "global_step", 0))
    summary["train_loss"] = round(float(getattr(train_result, "training_loss", 0.0)), 6)
    (out_dir / "rl_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Verifier-based DPO/GRPO trainer")
    parser.add_argument("--config", default="configs/train_vast_4090_a100.yaml")
    parser.add_argument("--mode", choices=["dpo", "grpo"], default="dpo")
    parser.add_argument("--sft-adapter", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_dpo_or_grpo(
                args.config,
                args.mode,
                args.sft_adapter,
                model_override=args.model,
                load_in_4bit=args.load_in_4bit,
                max_steps_override=args.max_steps,
                dry_run=args.dry_run,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
