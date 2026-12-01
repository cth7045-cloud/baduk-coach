"""Train Stage 1 Board-Encoder (Phase 1A spatial pretraining) & Board-LLM Alignment (Phase 1B)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from baduk_coach.board_lm.features import (
    board_from_dict,
    board_to_spatial_targets,
    board_to_tensor,
)
from baduk_coach.board_lm.model import (
    HAS_TORCH,
    BoardEncoderConfig,
    format_board_lm_prompt,
)
from baduk_coach.curriculum.stage1_generator import generate_stage1_dataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load_yaml_preset(config_path: Path, profile: str | None) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    chosen = profile or cfg.get("active_profile") or next(iter(cfg["presets"]))
    return {
        **cfg["presets"][chosen],
        "profile": chosen,
        "data": cfg.get("data", {}),
    }


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            rows.append(json.loads(s))
            if limit and len(rows) >= limit:
                break
    return rows


def run_dry_run(cfg: dict[str, Any], dataset_path: Path, output_dir: Path) -> dict[str, Any]:
    rows = _load_jsonl(dataset_path, limit=32)
    generated_inline = False
    if not rows:
        rows = generate_stage1_dataset(count=16, seed=101, board_sizes=(9, 19))
        generated_inline = True

    tensors: list[np.ndarray] = []
    lib_shapes = []
    for r in rows[:16]:
        b = board_from_dict(r["board"])
        x = board_to_tensor(b, marker_a=r.get("marker_a"), marker_b=r.get("marker_b"), pad_to=19)
        t = board_to_spatial_targets(b, target_move=r.get("target_move"), pad_to=19)
        assert x.shape == (14, 19, 19)
        tensors.append(x)
        lib_shapes.append(tuple(t["liberty_class"].shape))

    stacked = np.stack(tensors, axis=0)
    return {
        "dry_run": True,
        "has_torch": HAS_TORCH,
        "profile": cfg["profile"],
        "encoder_cfg": cfg["encoder"],
        "align_cfg": cfg["align"],
        "dataset_source": "generated_inline_16" if generated_inline else str(dataset_path),
        "checked_samples": len(tensors),
        "tensor_batch_shape": list(stacked.shape),
        "liberty_target_shape": list(lib_shapes[0]),
        "output_dir": str(output_dir),
    }


def train_phase1a_encoder(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    exam_rows: list[dict[str, Any]],
    output_dir: Path,
    max_steps: int | None = None,
) -> Path:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from baduk_coach.board_lm.model import GoBoardResNetEncoder

    enc_c = cfg["encoder"]
    model_cfg = BoardEncoderConfig(
        in_channels=int(enc_c.get("in_channels", 14)),
        hidden_dim=int(enc_c.get("hidden_dim", 192)),
        num_blocks=int(enc_c.get("num_blocks", 8)),
        max_board_size=int(enc_c.get("max_board_size", 19)),
        llm_hidden_size=int(cfg["align"].get("llm_hidden_size", 3584)),
    )

    def _pack(rows: list[dict[str, Any]]) -> TensorDataset:
        xs, libs, ataris, eyes, tris, legals, pols = [], [], [], [], [], [], []
        for r in rows:
            b = board_from_dict(r["board"])
            xs.append(board_to_tensor(b, marker_a=r.get("marker_a"), marker_b=r.get("marker_b"), pad_to=19))
            tgt = board_to_spatial_targets(b, target_move=r.get("target_move"), pad_to=19)
            libs.append(tgt["liberty_class"])
            ataris.append(tgt["atari_mask"])
            eyes.append(tgt["eye_class"])
            tris.append(tgt["empty_triangle_mask"])
            legals.append(tgt["legal_mask"])
            pols.append(tgt["policy_target"])
        return TensorDataset(
            torch.from_numpy(np.stack(xs)),
            torch.from_numpy(np.stack(libs)),
            torch.from_numpy(np.stack(ataris)),
            torch.from_numpy(np.stack(eyes)),
            torch.from_numpy(np.stack(tris)),
            torch.from_numpy(np.stack(legals)),
            torch.from_numpy(np.stack(pols)),
        )

    train_ds = _pack(train_rows)
    exam_ds = _pack(exam_rows) if exam_rows else None
    loader = DataLoader(train_ds, batch_size=int(enc_c.get("batch_size", 64)), shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = GoBoardResNetEncoder(model_cfg).to(device)
    opt = torch.optim.AdamW(
        encoder.parameters(),
        lr=float(enc_c.get("lr", 1.5e-3)),
        weight_decay=float(enc_c.get("weight_decay", 1e-4)),
    )
    epochs = int(enc_c.get("epochs", 8))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))

    step = 0
    history: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        encoder.train()
        total_loss = 0.0
        n_batches = 0
        for x, lib, atari, eye, tri, legal, pol in loader:
            x = x.to(device)
            targets = {
                "liberty_class": lib.to(device),
                "atari_mask": atari.to(device),
                "eye_class": eye.to(device),
                "empty_triangle_mask": tri.to(device),
                "legal_mask": legal.to(device),
                "policy_target": pol.to(device),
            }
            out = encoder(x)
            loss, _ = GoBoardResNetEncoder.compute_spatial_loss(out["aux_logits"], targets, out["on_board_mask"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n_batches += 1
            step += 1
            if max_steps and step >= max_steps:
                break

        ep_log: dict[str, Any] = {"epoch": ep, "train_loss": round(total_loss / max(1, n_batches), 4)}
        if exam_ds is not None:
            encoder.eval()
            ev_loader = DataLoader(exam_ds, batch_size=128)
            lib_ok, lib_tot = 0, 0
            pol_ok, pol_tot = 0, 0
            with torch.no_grad():
                for x, lib, atari, eye, tri, legal, pol in ev_loader:
                    x, lib, pol = x.to(device), lib.to(device), pol.to(device)
                    out = encoder(x)
                    pred_lib = out["aux_logits"]["liberty"].argmax(dim=1)
                    valid = lib >= 0
                    lib_ok += int(((pred_lib == lib) & valid).sum().item())
                    lib_tot += int(valid.sum().item())
                    vp = pol >= 0
                    if vp.any():
                        pred_pol = out["aux_logits"]["policy"][vp].argmax(dim=-1)
                        pol_ok += int((pred_pol == pol[vp]).sum().item())
                        pol_tot += int(vp.sum().item())
            ep_log["eval_liberty_acc"] = round(lib_ok / max(1, lib_tot), 4)
            ep_log["eval_policy_top1"] = round(pol_ok / max(1, pol_tot), 4) if pol_tot else None
        history.append(ep_log)
        print(f"[Phase 1A] {json.dumps(ep_log)}", flush=True)
        if max_steps and step >= max_steps:
            break

    output_dir.mkdir(parents=True, exist_ok=True)
    enc_ckpt = output_dir / "board_encoder_phase1a.pt"
    torch.save(encoder.state_dict(), enc_ckpt)
    (output_dir / "encoder_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return enc_ckpt


def train_phase1b_align(
    cfg: dict[str, Any],
    train_rows: list[dict[str, Any]],
    output_dir: Path,
    enc_ckpt: Path | None,
    max_steps: int | None = None,
) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from baduk_coach.board_lm.model import (
        BadukBoardLM,
        BoardToLLMProjector,
        GoBoardResNetEncoder,
    )

    al = cfg["align"]
    enc_c = cfg["encoder"]
    model_name = str(al["base_model"])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|board|>"]})
    board_token_id = tokenizer.convert_tokens_to_ids("<|board|>")

    compute_dtype = torch.bfloat16 if al.get("bf16", True) else torch.float16
    quant_cfg = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        if al.get("load_in_4bit", True)
        else None
    )
    llm = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_cfg,
        torch_dtype=compute_dtype if quant_cfg is None else None,
        device_map="auto",
    )
    llm.resize_token_embeddings(len(tokenizer))
    if quant_cfg is not None:
        llm = prepare_model_for_kbit_training(llm)
    llm = get_peft_model(
        llm,
        LoraConfig(
            r=int(al.get("lora_r", 32)),
            lora_alpha=int(al.get("lora_alpha", 64)),
            lora_dropout=float(al.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(al["target_modules"]),
        ),
    )

    llm_dim = llm.get_input_embeddings().weight.shape[1]
    model_cfg = BoardEncoderConfig(
        in_channels=int(enc_c.get("in_channels", 14)),
        hidden_dim=int(enc_c.get("hidden_dim", 192)),
        num_blocks=int(enc_c.get("num_blocks", 8)),
        max_board_size=int(enc_c.get("max_board_size", 19)),
        llm_hidden_size=llm_dim,
        aux_loss_weight=float(al.get("aux_loss_weight", 0.25)),
    )
    device = next(llm.parameters()).device
    encoder = GoBoardResNetEncoder(model_cfg).to(device)
    if enc_ckpt and enc_ckpt.exists():
        encoder.load_state_dict(torch.load(enc_ckpt, map_location=device))
    projector = BoardToLLMProjector(model_cfg.hidden_dim, llm_dim).to(device)

    model = BadukBoardLM(model_cfg, encoder, projector, llm, tokenizer, board_token_id)

    bs = int(al.get("batch_size", 4))
    grad_accum = int(al.get("grad_accum", 4))
    epochs = int(al.get("epochs", 2))
    warmup_proj = int(al.get("warmup_projector_steps", 200))

    opt = torch.optim.AdamW(
        [
            {"params": projector.parameters(), "lr": float(al.get("projector_lr", 5e-4))},
            {"params": encoder.parameters(), "lr": float(al.get("lr", 1.5e-4)) * 0.5},
            {"params": [p for p in llm.parameters() if p.requires_grad], "lr": float(al.get("lr", 1.5e-4))},
        ]
    )

    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        for start in range(0, len(train_rows), bs):
            batch = train_rows[start : start + bs]
            b_tensors, b_sizes, texts, prompt_lens = [], [], [], []
            libs, ataris, eyes, tris, legals, pols = [], [], [], [], [], []
            for r in batch:
                board = board_from_dict(r["board"])
                b_sizes.append(board.size)
                b_tensors.append(
                    board_to_tensor(board, marker_a=r.get("marker_a"), marker_b=r.get("marker_b"), pad_to=19)
                )
                sp = board_to_spatial_targets(board, target_move=r.get("target_move"), pad_to=19)
                libs.append(sp["liberty_class"])
                ataris.append(sp["atari_mask"])
                eyes.append(sp["eye_class"])
                tris.append(sp["empty_triangle_mask"])
                legals.append(sp["legal_mask"])
                pols.append(sp["policy_target"])

                u_txt = format_board_lm_prompt(r["question"], board.size)
                sys_m = {"role": "system", "content": "당신은 바둑의 원리를 2D 판면으로부터 직접 이해하고 정확히 푸는 바둑 AI입니다."}
                prompt_only = tokenizer.apply_chat_template(
                    [sys_m, {"role": "user", "content": u_txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                full = tokenizer.apply_chat_template(
                    [sys_m, {"role": "user", "content": u_txt}, {"role": "assistant", "content": r["answer_text"]}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                p_ids = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
                prompt_lens.append(len(p_ids))
                texts.append(full)

            tok = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=int(al.get("max_seq_length", 1024)),
                add_special_tokens=False,
                return_tensors="pt",
            ).to(device)
            labels = tok["input_ids"].clone()
            for bi, p_len in enumerate(prompt_lens):
                labels[bi, :p_len] = -100
                labels[bi, tok["attention_mask"][bi] == 0] = -100

            bt = torch.from_numpy(np.stack(b_tensors)).to(device)
            sp_tgt = {
                "liberty_class": torch.from_numpy(np.stack(libs)).to(device),
                "atari_mask": torch.from_numpy(np.stack(ataris)).to(device),
                "eye_class": torch.from_numpy(np.stack(eyes)).to(device),
                "empty_triangle_mask": torch.from_numpy(np.stack(tris)).to(device),
                "legal_mask": torch.from_numpy(np.stack(legals)).to(device),
                "policy_target": torch.from_numpy(np.stack(pols)).to(device),
            }

            # Warm up projector first before updating LLM LoRA
            freeze_lora = step < warmup_proj
            for n, p in llm.named_parameters():
                if "lora_" in n:
                    p.requires_grad = not freeze_lora

            out = model(bt, b_sizes, tok["input_ids"], tok["attention_mask"], labels, sp_tgt)
            loss = out["loss"] / grad_accum
            loss.backward()
            if ((start // bs) + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"[Phase 1B] ep={ep} step={step} lm_loss={out['lm_loss']:.4f}", flush=True)
                if max_steps and step >= max_steps:
                    break
        if max_steps and step >= max_steps:
            break

    save_dir = output_dir / "board_lm_checkpoint"
    model.save_pretrained(save_dir)
    return save_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Go Board Encoder + LLM Multimodal Fusion")
    parser.add_argument("--config", default=str(ROOT / "configs" / "train_stage1_board_lm.yaml"))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--phase", choices=["encoder", "align", "all"], default="all")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--exam", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = _load_yaml_preset(Path(args.config), args.profile)
    data_cfg = cfg.get("data", {})
    train_path = Path(args.dataset or data_cfg.get("train_jsonl", "data/curriculum/stage1_train.jsonl"))
    exam_path = Path(args.exam or data_cfg.get("exam_jsonl", "data/curriculum/stage1_exam.jsonl"))
    out_dir = Path(args.output_dir or data_cfg.get("output_dir", "checkpoints/stage1_board_lm"))

    if args.dry_run:
        print(json.dumps(run_dry_run(cfg, train_path, out_dir), ensure_ascii=False, indent=2))
        return

    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for GPU training (not installed in current environment).")

    train_rows = _load_jsonl(train_path)
    exam_rows = _load_jsonl(exam_path)
    if not train_rows:
        raise RuntimeError(f"Empty training dataset at {train_path}. Run scripts/build_stage1_curriculum.py first.")

    enc_ckpt = out_dir / "board_encoder_phase1a.pt"
    if args.phase in ("encoder", "all"):
        enc_ckpt = train_phase1a_encoder(cfg, train_rows, exam_rows, out_dir, max_steps=args.max_steps)
    if args.phase in ("align", "all"):
        ckpt = train_phase1b_align(cfg, train_rows, out_dir, enc_ckpt=enc_ckpt, max_steps=args.max_steps)
        print(json.dumps({"saved_checkpoint": str(ckpt)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
