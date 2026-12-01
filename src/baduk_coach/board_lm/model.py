"""KataGo-inspired 2D Go Board Encoder + Projector + Qwen2.5 Multimodal Fusion Architecture.

Imports PyTorch lazily under `HAS_TORCH` so pure-CPU environments without torch
can still run feature encoding, curriculum generation, exam grading, and dry-run checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from baduk_coach.board_lm.features import BOARD_FEATURE_CHANNELS, board_to_tensor
from baduk_coach.core.board import GoBoard

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass
class BoardEncoderConfig:
    """Configuration for GoBoardResNetEncoder and LLM multimodal projection."""

    in_channels: int = BOARD_FEATURE_CHANNELS
    hidden_dim: int = 192
    num_blocks: int = 8
    max_board_size: int = 19
    llm_hidden_size: int = 3584  # Qwen2.5-7B=3584, Qwen2.5-14B=5120
    board_placeholder_token: str = "<|board|>"
    aux_loss_weight: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoardEncoderConfig:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def format_board_lm_prompt(question: str, board_size: int, placeholder_token: str = "<|board|>") -> str:
    """Format a user prompt embedding the `<|board|>` token placeholder for multimodal injection."""
    return (
        f"[바둑판 상태 ({board_size}x{board_size})]\n"
        f"{placeholder_token}\n"
        f"질문: {question.strip()}\n"
        "정확한 수읽기 근거를 설명하고 마지막 줄에 `<answer>...</answer>` 형식으로 핵심 답을 적으세요."
    )


if HAS_TORCH:

    class GlobalPoolResBlock(nn.Module):
        """KataGo-style 2D residual conv block with masked global mean+max pooling bias."""

        def __init__(self, channels: int, groups: int = 16) -> None:
            super().__init__()
            gn_groups = min(groups, channels)
            while channels % gn_groups != 0 and gn_groups > 1:
                gn_groups -= 1
            self.norm1 = nn.GroupNorm(gn_groups, channels)
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            self.pool_proj = nn.Linear(channels * 2, channels)
            self.norm2 = nn.GroupNorm(gn_groups, channels)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

        def forward(self, x: torch.Tensor, on_board_mask: torch.Tensor) -> torch.Tensor:
            h = F.gelu(self.norm1(x))
            h = self.conv1(h)

            # Masked global mean and max pooling over active intersections
            denom = on_board_mask.sum(dim=(2, 3)).clamp(min=1.0)
            g_mean = (h * on_board_mask).sum(dim=(2, 3)) / denom
            masked_for_max = h.masked_fill(on_board_mask < 0.5, -1e4)
            g_max = masked_for_max.amax(dim=(2, 3))
            g_bias = self.pool_proj(torch.cat([g_mean, g_max], dim=-1)).unsqueeze(-1).unsqueeze(-1)

            h = F.gelu(self.norm2(h + g_bias))
            h = self.conv2(h)
            return (x + h) * on_board_mask


    class GoBoardResNetEncoder(nn.Module):
        """2D spatial ResNet + Global Pooling Go encoder with multi-task foundational spatial heads."""

        def __init__(self, config: BoardEncoderConfig) -> None:
            super().__init__()
            self.config = config
            c = config.hidden_dim
            s = config.max_board_size

            self.stem = nn.Conv2d(config.in_channels, c, kernel_size=3, padding=1, bias=False)
            self.row_embed = nn.Parameter(torch.zeros(1, c, s, 1))
            self.col_embed = nn.Parameter(torch.zeros(1, c, 1, s))
            nn.init.normal_(self.row_embed, std=0.02)
            nn.init.normal_(self.col_embed, std=0.02)

            self.blocks = nn.ModuleList([GlobalPoolResBlock(c) for _ in range(config.num_blocks)])
            self.final_norm = nn.GroupNorm(min(16, c), c)

            # Phase 1A multi-task spatial heads (zero leakage supervision)
            self.head_liberty = nn.Conv2d(c, 5, kernel_size=1)  # 0=empty, 1=1L, 2=2L, 3=3L, 4=4+L
            self.head_atari = nn.Conv2d(c, 1, kernel_size=1)
            self.head_eye = nn.Conv2d(c, 3, kernel_size=1)  # 0=none, 1=true_eye, 2=false_eye
            self.head_empty_tri = nn.Conv2d(c, 1, kernel_size=1)
            self.head_legal = nn.Conv2d(c, 1, kernel_size=1)
            self.head_policy = nn.Conv2d(c, 1, kernel_size=1)

        def forward(self, board_tensors: torch.Tensor) -> dict[str, Any]:
            on_board_mask = board_tensors[:, 0:1, :, :]
            h = self.stem(board_tensors) + self.row_embed + self.col_embed
            h = h * on_board_mask
            for blk in self.blocks:
                h = blk(h, on_board_mask)
            spatial_feats = F.gelu(self.final_norm(h)) * on_board_mask

            denom = on_board_mask.sum(dim=(2, 3)).clamp(min=1.0)
            global_feat = (spatial_feats * on_board_mask).sum(dim=(2, 3)) / denom

            policy_map = self.head_policy(spatial_feats).squeeze(1)
            policy_map = policy_map.masked_fill(on_board_mask.squeeze(1) < 0.5, -1e4)

            aux_logits = {
                "liberty": self.head_liberty(spatial_feats),
                "atari": self.head_atari(spatial_feats).squeeze(1),
                "eye": self.head_eye(spatial_feats),
                "empty_triangle": self.head_empty_tri(spatial_feats).squeeze(1),
                "legal": self.head_legal(spatial_feats).squeeze(1),
                "policy": policy_map.flatten(1),
            }
            return {
                "spatial_feats": spatial_feats,
                "global_feat": global_feat,
                "on_board_mask": on_board_mask.squeeze(1),
                "aux_logits": aux_logits,
            }

        @staticmethod
        def compute_spatial_loss(
            aux_logits: dict[str, torch.Tensor],
            targets: dict[str, torch.Tensor],
            on_board_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, dict[str, float]]:
            """Compute masked multi-task spatial loss (liberties, atari, eyes, empty triangles, legal, policy)."""
            loss_lib = F.cross_entropy(aux_logits["liberty"], targets["liberty_class"], ignore_index=-100)
            loss_eye = F.cross_entropy(aux_logits["eye"], targets["eye_class"], ignore_index=-100)

            mask_f = on_board_mask.float()
            denom = mask_f.sum().clamp(min=1.0)

            def _masked_bce(logits: torch.Tensor, tgt: torch.Tensor, pos_weight: float = 1.0) -> torch.Tensor:
                pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
                raw = F.binary_cross_entropy_with_logits(logits, tgt.float(), reduction="none", pos_weight=pw)
                return (raw * mask_f).sum() / denom

            loss_atari = _masked_bce(aux_logits["atari"], targets["atari_mask"], pos_weight=4.0)
            loss_tri = _masked_bce(aux_logits["empty_triangle"], targets["empty_triangle_mask"], pos_weight=4.0)
            loss_legal = _masked_bce(aux_logits["legal"], targets["legal_mask"], pos_weight=1.0)

            pol_tgt = targets["policy_target"]
            valid_pol = pol_tgt >= 0
            if valid_pol.any():
                loss_pol = F.cross_entropy(aux_logits["policy"][valid_pol], pol_tgt[valid_pol])
            else:
                loss_pol = torch.zeros((), device=loss_lib.device, dtype=loss_lib.dtype)

            total = loss_lib + loss_eye + loss_atari + loss_tri + loss_legal + 0.5 * loss_pol
            metrics = {
                "loss_liberty": float(loss_lib.detach().item()),
                "loss_eye": float(loss_eye.detach().item()),
                "loss_atari": float(loss_atari.detach().item()),
                "loss_empty_tri": float(loss_tri.detach().item()),
                "loss_legal": float(loss_legal.detach().item()),
                "loss_policy": float(loss_pol.detach().item()),
            }
            return total, metrics


    class BoardToLLMProjector(nn.Module):
        """2-layer GELU MLP projecting GoBoardResNetEncoder embeddings into LLM hidden space."""

        def __init__(self, in_dim: int, llm_dim: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, llm_dim),
                nn.GELU(),
                nn.Linear(llm_dim, llm_dim),
                nn.LayerNorm(llm_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


    class BadukBoardLM(nn.Module):
        """End-to-end 2D Go Board Encoder + Projector + Qwen2.5 LLM multimodal fusion model."""

        def __init__(
            self,
            config: BoardEncoderConfig,
            encoder: GoBoardResNetEncoder,
            projector: BoardToLLMProjector,
            llm: Any,
            tokenizer: Any,
            board_token_id: int,
        ) -> None:
            super().__init__()
            self.config = config
            self.encoder = encoder
            self.projector = projector
            self.llm = llm
            self.tokenizer = tokenizer
            self.board_token_id = int(board_token_id)

        def _extract_board_token_sequence(
            self, spatial_feat_i: torch.Tensor, global_feat_i: torch.Tensor, size_i: int
        ) -> torch.Tensor:
            # Global token + flattened active (size_i * size_i) grid tokens
            local_tokens = spatial_feat_i[:, :size_i, :size_i].flatten(1).transpose(0, 1)  # (S*S, D)
            seq = torch.cat([global_feat_i.unsqueeze(0), local_tokens], dim=0)  # (1 + S*S, D)
            return self.projector(seq)

        def build_multimodal_inputs(
            self,
            board_tensors: torch.Tensor,
            board_sizes: list[int],
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: torch.Tensor | None = None,
        ) -> dict[str, Any]:
            enc_out = self.encoder(board_tensors)
            spatial_feats = enc_out["spatial_feats"]
            global_feat = enc_out["global_feat"]

            embed_layer = self.llm.get_input_embeddings()
            text_embeds = embed_layer(input_ids)
            llm_dtype = text_embeds.dtype
            device = input_ids.device

            merged_embeds: list[torch.Tensor] = []
            merged_masks: list[torch.Tensor] = []
            merged_labels: list[torch.Tensor] = []

            bsz = input_ids.shape[0]
            for i in range(bsz):
                ids_i = input_ids[i]
                mask_i = attention_mask[i]
                valid_len = int(mask_i.sum().item())
                ids_v = ids_i[:valid_len]
                emb_v = text_embeds[i, :valid_len]
                lbl_v = labels[i, :valid_len] if labels is not None else None

                board_emb_i = self._extract_board_token_sequence(
                    spatial_feats[i], global_feat[i], int(board_sizes[i])
                ).to(dtype=llm_dtype, device=device)

                positions = (ids_v == self.board_token_id).nonzero(as_tuple=True)[0]
                if len(positions) == 0:
                    new_emb = torch.cat([board_emb_i, emb_v], dim=0)
                    new_mask = torch.ones(new_emb.shape[0], dtype=attention_mask.dtype, device=device)
                    if lbl_v is not None:
                        b_lbl = torch.full((board_emb_i.shape[0],), -100, dtype=lbl_v.dtype, device=device)
                        new_lbl = torch.cat([b_lbl, lbl_v], dim=0)
                else:
                    pos = int(positions[0].item())
                    new_emb = torch.cat([emb_v[:pos], board_emb_i, emb_v[pos + 1 :]], dim=0)
                    new_mask = torch.ones(new_emb.shape[0], dtype=attention_mask.dtype, device=device)
                    if lbl_v is not None:
                        b_lbl = torch.full((board_emb_i.shape[0],), -100, dtype=lbl_v.dtype, device=device)
                        new_lbl = torch.cat([lbl_v[:pos], b_lbl, lbl_v[pos + 1 :]], dim=0)

                merged_embeds.append(new_emb)
                merged_masks.append(new_mask)
                if labels is not None:
                    merged_labels.append(new_lbl)

            max_len = max(e.shape[0] for e in merged_embeds)
            hidden_dim = merged_embeds[0].shape[-1]
            padded_embeds = torch.zeros((bsz, max_len, hidden_dim), dtype=llm_dtype, device=device)
            padded_masks = torch.zeros((bsz, max_len), dtype=attention_mask.dtype, device=device)
            padded_labels = (
                torch.full((bsz, max_len), -100, dtype=labels.dtype, device=device) if labels is not None else None
            )

            for i in range(bsz):
                L = merged_embeds[i].shape[0]
                padded_embeds[i, :L] = merged_embeds[i]
                padded_masks[i, :L] = merged_masks[i]
                if padded_labels is not None:
                    padded_labels[i, :L] = merged_labels[i]

            return {
                "inputs_embeds": padded_embeds,
                "attention_mask": padded_masks,
                "labels": padded_labels,
                "encoder_out": enc_out,
            }

        def forward(
            self,
            board_tensors: torch.Tensor,
            board_sizes: list[int],
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: torch.Tensor | None = None,
            spatial_targets: dict[str, torch.Tensor] | None = None,
        ) -> dict[str, Any]:
            mm = self.build_multimodal_inputs(board_tensors, board_sizes, input_ids, attention_mask, labels)
            llm_out = self.llm(
                inputs_embeds=mm["inputs_embeds"],
                attention_mask=mm["attention_mask"],
                labels=mm["labels"],
            )
            total_loss = llm_out.loss
            aux_metrics: dict[str, float] = {}
            if spatial_targets is not None and total_loss is not None:
                aux_loss, aux_metrics = GoBoardResNetEncoder.compute_spatial_loss(
                    mm["encoder_out"]["aux_logits"],
                    spatial_targets,
                    mm["encoder_out"]["on_board_mask"],
                )
                total_loss = total_loss + self.config.aux_loss_weight * aux_loss.to(total_loss.dtype)

            return {
                "loss": total_loss,
                "lm_loss": float(llm_out.loss.detach().item()) if llm_out.loss is not None else None,
                "aux_metrics": aux_metrics,
                "logits": llm_out.logits,
            }

        @torch.no_grad()
        def generate_answer(
            self,
            board: GoBoard,
            question_ko: str,
            marker_a: str | None = None,
            marker_b: str | None = None,
            max_new_tokens: int = 256,
        ) -> str:
            """Run zero-tool direct board understanding inference on a single GoBoard + question."""
            self.eval()
            device = next(self.encoder.parameters()).device
            arr = board_to_tensor(board, marker_a=marker_a, marker_b=marker_b, pad_to=self.config.max_board_size)
            bt = torch.from_numpy(arr).unsqueeze(0).to(device)

            prompt_txt = format_board_lm_prompt(
                question_ko, board.size, placeholder_token=self.config.board_placeholder_token
            )
            messages = [
                {"role": "system", "content": "당신은 바둑의 원리를 2D 판면으로부터 직접 이해하고 정확히 푸는 바둑 AI입니다."},
                {"role": "user", "content": prompt_txt},
            ]
            chat_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            tok = self.tokenizer(chat_str, add_special_tokens=False, return_tensors="pt").to(device)

            mm = self.build_multimodal_inputs(
                board_tensors=bt,
                board_sizes=[board.size],
                input_ids=tok["input_ids"],
                attention_mask=tok["attention_mask"],
                labels=None,
            )
            gen_ids = self.llm.generate(
                inputs_embeds=mm["inputs_embeds"],
                attention_mask=mm["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            return self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()

        def save_pretrained(self, output_dir: str | Path) -> None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "board_lm_config.json").write_text(
                json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            torch.save(self.encoder.state_dict(), out / "board_encoder.pt")
            torch.save(self.projector.state_dict(), out / "projector.pt")
            self.llm.save_pretrained(str(out / "llm_adapter"))
            self.tokenizer.save_pretrained(str(out / "tokenizer"))

        @classmethod
        def load_pretrained(
            cls,
            checkpoint_dir: str | Path,
            base_model_name: str,
            load_in_4bit: bool = True,
        ) -> BadukBoardLM:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            ckpt = Path(checkpoint_dir)
            cfg_dict = json.loads((ckpt / "board_lm_config.json").read_text(encoding="utf-8"))
            cfg = BoardEncoderConfig.from_dict(cfg_dict)

            tokenizer = AutoTokenizer.from_pretrained(str(ckpt / "tokenizer"))
            if cfg.board_placeholder_token not in tokenizer.get_vocab():
                tokenizer.add_special_tokens({"additional_special_tokens": [cfg.board_placeholder_token]})
            board_token_id = tokenizer.convert_tokens_to_ids(cfg.board_placeholder_token)

            use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
            quant_cfg = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                if (load_in_4bit and torch.cuda.is_available())
                else None
            )
            base_llm = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                quantization_config=quant_cfg,
                torch_dtype=compute_dtype if quant_cfg is None else None,
                device_map="auto",
            )
            if len(tokenizer) > base_llm.get_input_embeddings().num_embeddings:
                base_llm.resize_token_embeddings(len(tokenizer))
            llm = PeftModel.from_pretrained(base_llm, str(ckpt / "llm_adapter"))

            device = next(llm.parameters()).device
            encoder = GoBoardResNetEncoder(cfg).to(device)
            encoder.load_state_dict(torch.load(ckpt / "board_encoder.pt", map_location=device))
            projector = BoardToLLMProjector(cfg.hidden_dim, cfg.llm_hidden_size).to(device)
            projector.load_state_dict(torch.load(ckpt / "projector.pt", map_location=device))
            return cls(cfg, encoder, projector, llm, tokenizer, board_token_id)
