"""QLoRA SFT script supporting Stage 1 (Colab T4 NF4 fp16) and Stage 2 (Vast.ai 4090/A100 bf16)."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml


def load_training_config(config_path: str | Path, profile: str | None = None) -> dict[str, Any]:
    """Load YAML training preset and resolve active hardware profile."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if "presets" in cfg:
        chosen = profile or cfg.get("active_profile") or next(iter(cfg["presets"]))
        if chosen not in cfg["presets"]:
            raise ValueError(f"Profile {chosen!r} not in {list(cfg['presets'].keys())}")
        merged = {**cfg["presets"][chosen], "data": cfg.get("data", {}), "stage": cfg.get("stage"), "profile": chosen}
    else:
        merged = cfg

    # Enforce T4 hardware guard: T4 (sm_75) does not support bf16
    if merged.get("hardware", {}).get("supports_bf16") is False:
        merged["training"]["bf16"] = False
        merged["training"]["fp16"] = True
        if "quantization" in merged:
            merged["quantization"]["bnb_4bit_compute_dtype"] = "float16"
    return merged


def load_jsonl_dataset(jsonl_paths: list[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in jsonl_paths:
        path = Path(p)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def format_messages_for_sft(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize ShareGPT/tool-calling messages for Qwen2.5 / Qwen2.5-VL chat template."""
    normalized: list[dict[str, Any]] = []
    for msg in row.get("messages", []):
        role = msg["role"]
        if role == "tool":
            normalized.append(
                {
                    "role": "tool",
                    "name": msg.get("name", ""),
                    "content": str(msg.get("content", "")),
                }
            )
        elif role == "assistant" and msg.get("tool_calls"):
            # Render tool_calls cleanly in Qwen <tool_call> format for SFT supervision
            tc_blocks = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args_obj = json.loads(args)
                    except json.JSONDecodeError:
                        args_obj = {}
                else:
                    args_obj = args
                tc_blocks.append(
                    "<tool_call>\n"
                    + json.dumps({"name": fn.get("name"), "arguments": args_obj}, ensure_ascii=False)
                    + "\n</tool_call>"
                )
            prefix = (msg.get("content") or "").strip()
            body = (prefix + "\n" if prefix else "") + "\n".join(tc_blocks)
            normalized.append({"role": "assistant", "content": body})
        else:
            normalized.append({"role": role, "content": str(msg.get("content", ""))})
    return normalized


def build_sft_config_and_trainer_kwargs(
    train_cfg: dict[str, Any],
    is_vlm: bool,
    out_dir: Path,
    sft_config_cls: Any,
    trainer_cls: Any,
    tokenizer: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build signature-safe kwargs for SFTConfig/TrainingArguments and SFTTrainer across TRL versions."""
    cfg_params = set(inspect.signature(sft_config_cls.__init__).parameters.keys())
    trn_params = set(inspect.signature(trainer_cls.__init__).parameters.keys())
    max_seq = int(train_cfg.get("max_seq_length", 2048))

    config_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 1)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 1)),
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "fp16": bool(train_cfg.get("fp16", True)),
        "bf16": bool(train_cfg.get("bf16", False)),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "optim": str(train_cfg.get("optim", "paged_adamw_8bit")),
        "logging_steps": int(train_cfg.get("logging_steps", 5)),
        "save_steps": int(train_cfg.get("save_steps", 25)),
        "report_to": str(train_cfg.get("report_to", "none")),
        "remove_unused_columns": False if is_vlm else True,
    }
    if "warmup_ratio" in cfg_params:
        config_kwargs["warmup_ratio"] = float(train_cfg.get("warmup_ratio", 0.05))
    elif "warmup_steps" in cfg_params:
        config_kwargs["warmup_steps"] = 2

    trainer_kwargs: dict[str, Any] = {}
    if "processing_class" in trn_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trn_params:
        trainer_kwargs["tokenizer"] = tokenizer

    if "dataset_text_field" in cfg_params:
        config_kwargs["dataset_text_field"] = "text"
    elif "dataset_text_field" in trn_params:
        trainer_kwargs["dataset_text_field"] = "text"

    if "max_length" in cfg_params:
        config_kwargs["max_length"] = max_seq
    elif "max_seq_length" in cfg_params:
        config_kwargs["max_seq_length"] = max_seq
    elif "max_seq_length" in trn_params:
        trainer_kwargs["max_seq_length"] = max_seq

    return config_kwargs, trainer_kwargs


def run_sft(
    config_path: str | Path,
    profile: str | None = None,
    model_override: str | None = None,
    dataset_override: str | None = None,
    max_steps_override: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    cfg = load_training_config(config_path, profile=profile)
    model_cfg = dict(cfg["model"])
    train_cfg = dict(cfg["training"])
    quant_cfg = dict(cfg.get("quantization", {}))
    lora_cfg = dict(cfg["lora"])
    data_cfg = dict(cfg.get("data", {}))

    if model_override:
        model_cfg["name_or_path"] = model_override
        model_cfg["is_vlm"] = "VL" in model_override.upper()
    if max_steps_override is not None:
        train_cfg["max_steps"] = int(max_steps_override)

    data_files = [dataset_override] if dataset_override else [
        data_cfg.get("train_jsonl", "data/generated/sft_trajectories.jsonl"),
        data_cfg.get("sgf_corpus_jsonl", "data/generated/sgf_corpus.jsonl"),
    ]
    rows = load_jsonl_dataset([p for p in data_files if p])

    summary = {
        "stage": cfg.get("stage"),
        "profile": cfg.get("profile", "colab_t4"),
        "model": model_cfg["name_or_path"],
        "is_vlm": bool(model_cfg.get("is_vlm", False)),
        "fp16": bool(train_cfg.get("fp16", False)),
        "bf16": bool(train_cfg.get("bf16", False)),
        "load_in_4bit": bool(quant_cfg.get("load_in_4bit", False)),
        "compute_dtype": quant_cfg.get("bnb_4bit_compute_dtype"),
        "dataset_rows": len(rows),
        "output_dir": train_cfg["output_dir"],
    }

    if dry_run:
        sample_formatted = format_messages_for_sft(rows[0]) if rows else []
        summary["dry_run"] = True
        summary["sample_turns"] = len(sample_formatted)
        return summary

    if not rows:
        raise RuntimeError(
            f"No training rows found in {data_files}. Run scripts/build_dataset.py first."
        )

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    import trl
    from trl import SFTTrainer

    sft_config_cls = getattr(trl, "SFTConfig", TrainingArguments)

    compute_dtype = torch.bfloat16 if train_cfg.get("bf16") else torch.float16
    bnb_config = None
    if quant_cfg.get("load_in_4bit"):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(quant_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_name = model_cfg["name_or_path"]
    is_vlm = bool(model_cfg.get("is_vlm", False))

    if is_vlm:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=int(model_cfg.get("min_pixels", 200704)),
            max_pixels=int(model_cfg.get("max_pixels", 401408)),
        )
        tokenizer = processor.tokenizer
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype if not bnb_config else None,
            device_map="auto",
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=compute_dtype if not bnb_config else None,
            device_map="auto",
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)
    if train_cfg.get("gradient_checkpointing", True):
        model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["lora_alpha"]),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg["target_modules"]),
    )
    model = get_peft_model(model, peft_config)

    rendered_texts: list[str] = []
    for r in rows:
        msgs = format_messages_for_sft(r)
        text = tokenizer.apply_chat_template(
            msgs,
            tools=r.get("tools") or None,
            tokenize=False,
            add_generation_prompt=False,
        )
        rendered_texts.append(text)

    ds = Dataset.from_dict({"text": rendered_texts})

    out_dir = Path(train_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    config_kwargs, trainer_kwargs = build_sft_config_and_trainer_kwargs(
        train_cfg=train_cfg,
        is_vlm=is_vlm,
        out_dir=out_dir,
        sft_config_cls=sft_config_cls,
        trainer_cls=SFTTrainer,
        tokenizer=tokenizer,
    )
    t_args = sft_config_cls(**config_kwargs)

    trainer = SFTTrainer(
        model=model,
        args=t_args,
        train_dataset=ds,
        **trainer_kwargs,
    )
    train_result = trainer.train()
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    summary["trained"] = True
    summary["global_step"] = int(getattr(train_result, "global_step", 0))
    summary["train_loss"] = round(float(getattr(train_result, "training_loss", 0.0)), 6)
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="baduk-coach QLoRA SFT trainer")
    parser.add_argument("--config", required=True, help="Path to YAML training config")
    parser.add_argument("--profile", default=None, help="Preset profile inside YAML (e.g. rtx4090_24gb, a100_80gb)")
    parser.add_argument("--model", default=None, help="Optional model override")
    parser.add_argument("--dataset", default=None, help="Optional single JSONL override")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps")
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset without loading GPU weights")
    args = parser.parse_args()

    res = run_sft(
        config_path=args.config,
        profile=args.profile,
        model_override=args.model,
        dataset_override=args.dataset,
        max_steps_override=args.max_steps,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
