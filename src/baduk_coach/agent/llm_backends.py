"""LLM & Neuro-Symbolic Tool-Calling backends (OpenAI-compatible, Local Qwen/Qwen2.5-VL, and Deterministic Planner)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

import requests

from baduk_coach.coords import REGION_ALIASES, REGION_LABELS_KO, extract_gtp_coords
from baduk_coach.core.board import GoBoard


@dataclass
class BackendTurnResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class LLMBackend(ABC):
    """Unified interface for generating either tool calls or a final response."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        board: GoBoard,
        turn_context: dict[str, Any],
    ) -> BackendTurnResponse:
        """Produce next assistant action (tool_calls or final text)."""


def _encode_image_b64(image_path: str | Path) -> str:
    data = Path(image_path).read_bytes()
    return base64.b64encode(data).decode("ascii")


class OpenAICompatibleBackend(LLMBackend):
    """Calls any OpenAI-compatible Chat Completions endpoint (OpenAI, vLLM, Ollama, Gemini)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.2,
        timeout_sec: float = 90.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or ""
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def _format_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            image_paths = msg.get("image_paths") or []
            if role == "user" and image_paths:
                parts: list[dict[str, Any]] = [{"type": "text", "text": str(msg.get("content", ""))}]
                for p in image_paths:
                    if Path(p).exists():
                        b64 = _encode_image_b64(p)
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            }
                        )
                formatted.append({"role": role, "content": parts})
            elif role == "assistant" and msg.get("tool_calls"):
                formatted.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": msg["tool_calls"],
                    }
                )
            elif role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id", "call_0"),
                        "name": msg.get("name", ""),
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                formatted.append({"role": role, "content": str(msg.get("content", ""))})
        return formatted

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        board: GoBoard,
        turn_context: dict[str, Any],
    ) -> BackendTurnResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": self._format_messages(messages),
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        return BackendTurnResponse(
            content=choice.get("content") or "",
            tool_calls=choice.get("tool_calls") or [],
        )


_QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract <tool_call>{...}</tool_call> blocks emitted by Qwen2.5 / Qwen2.5-VL."""
    calls: list[dict[str, Any]] = []
    for idx, m in enumerate(_QWEN_TOOL_CALL_RE.finditer(text or "")):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        name = obj.get("name")
        args = obj.get("arguments", {})
        if name:
            calls.append(
                {
                    "id": f"call_{idx}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    },
                }
            )
    cleaned = _QWEN_TOOL_CALL_RE.sub("", text or "").strip()
    return cleaned, calls


class LocalHFQwenBackend(LLMBackend):
    """Local HuggingFace Qwen2.5 / Qwen2.5-VL inference backend with optional 4-bit NF4 + LoRA."""

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-7B-Instruct",
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
        is_vlm: bool | None = None,
        max_new_tokens: int = 768,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.is_vlm = is_vlm if is_vlm is not None else ("VL" in model_name_or_path.upper())
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._tokenizer: Any = None
        self._processor: Any = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

        quant_cfg = None
        if self.load_in_4bit and torch.cuda.is_available():
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        if self.is_vlm:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

            self._processor = AutoProcessor.from_pretrained(self.model_name_or_path)
            self._tokenizer = self._processor.tokenizer
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name_or_path,
                quantization_config=quant_cfg,
                torch_dtype=compute_dtype if not quant_cfg else None,
                device_map="auto",
            )
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                quantization_config=quant_cfg,
                torch_dtype=compute_dtype if not quant_cfg else None,
                device_map="auto",
            )

        if self.adapter_path:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
        self._model.eval()

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        board: GoBoard,
        turn_context: dict[str, Any],
    ) -> BackendTurnResponse:
        import torch

        self._lazy_load()
        hf_msgs: list[dict[str, Any]] = []
        pil_images: list[Any] = []

        for msg in messages:
            role = msg["role"]
            if role == "tool":
                hf_msgs.append(
                    {"role": "tool", "name": msg.get("name", ""), "content": str(msg.get("content", ""))}
                )
            elif self.is_vlm and msg.get("image_paths"):
                from PIL import Image

                content_blocks: list[dict[str, Any]] = []
                for p in msg["image_paths"]:
                    if Path(p).exists():
                        pil_images.append(Image.open(p).convert("RGB"))
                        content_blocks.append({"type": "image"})
                content_blocks.append({"type": "text", "text": str(msg.get("content", ""))})
                hf_msgs.append({"role": role, "content": content_blocks})
            else:
                entry: dict[str, Any] = {"role": role, "content": msg.get("content") or ""}
                if role == "assistant" and msg.get("tool_calls"):
                    entry["tool_calls"] = msg["tool_calls"]
                hf_msgs.append(entry)

        prompt_text = self._tokenizer.apply_chat_template(
            hf_msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )

        if self.is_vlm:
            inputs = self._processor(
                text=[prompt_text],
                images=pil_images if pil_images else None,
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)
        else:
            inputs = self._tokenizer([prompt_text], return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
        raw_out = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        cleaned, calls = parse_qwen_tool_calls(raw_out)
        return BackendTurnResponse(content=cleaned, tool_calls=calls)


class DeterministicToolPlannerBackend(LLMBackend):
    """Zero-API-key neuro-symbolic multi-step planner that actively runs 2-4 tools per turn."""

    def _detect_intents(
        self, user_text: str, coords: list[str], board: GoBoard, state: dict[str, Any]
    ) -> dict[str, Any]:
        txt = user_text.strip()
        txt_l = txt.lower()
        bounds_match = re.search(
            r"([A-HJ-Ta-hj-t](?:1[0-9]|[1-9])\s*[:\-~]\s*[A-HJ-Ta-hj-t](?:1[0-9]|[1-9]))", txt
        )
        is_compare = any(k in txt_l for k in ("대신", "비교", "vs", "어느 쪽", "둘 중", "better"))
        is_local = (
            bounds_match is not None
            or any(k in txt_l for k in ("부분", "국지", "국한"))
        )
        is_seq_kw = any(
            k in txt_l
            for k in (
                "뻗으면",
                "젖히",
                "이어",
                "막으면",
                "받으면",
                "치중",
                "놓고",
                "두고",
                "두면",
                "변화도",
                "되받아",
                "수순",
            )
        )
        compare_wins = is_compare and len(coords) == 2 and not any(
            k in txt_l for k in ("뻗으면", "젖히", "막으면", "받으면", "변화도", "수순")
        )
        is_sequence = is_seq_kw and len(coords) >= 1 and not is_local and not compare_wins
        is_vitality = any(
            k in txt_l
            for k in ("미생", "완생", "살아", "죽어", "근거", "탈출", "뛰어야", "두 집", "활로", "수상전", "사활", "타개")
        )
        is_tenuki = any(k in txt_l for k in ("손 빼", "손빼", "테누키", "tenuki", "선수", "후수", "급한"))

        # Check named region in text
        named_region = None
        for alias, canonical in REGION_ALIASES.items():
            if alias in txt_l or alias in txt:
                named_region = canonical
                break

        return {
            "compare": compare_wins or (is_compare and len(coords) >= 2 and not is_sequence),
            "local": is_local and (bounds_match is not None or named_region is not None or len(coords) >= 2),
            "bounds_str": bounds_match.group(1) if bounds_match else None,
            "sequence": is_sequence,
            "vitality": is_vitality and not is_sequence,
            "tenuki": is_tenuki,
            "named_region": named_region,
        }

    def _plan_tool_calls(
        self, user_text: str, board: GoBoard, turn_context: dict[str, Any]
    ) -> list[dict[str, Any]]:
        valid_coords, _ = extract_gtp_coords(user_text, board.size)
        intents = self._detect_intents(user_text, valid_coords, board, turn_context)
        calls: list[dict[str, Any]] = []

        def _add(name: str, args: dict[str, Any]) -> None:
            calls.append(
                {
                    "id": f"plan_{len(calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            )

        # Follow-up coordinate inheritance if user didn't repeat a stone coordinate
        last_weak = turn_context.get("last_weak_anchor")
        last_coords = turn_context.get("last_coords") or []
        skill_level = str(turn_context.get("skill_level") or "중급")

        _add("retrieve_textbook_principles", {"query": user_text, "level": skill_level, "top_k": 3})

        if intents["local"]:
            bounds = intents["bounds_str"] or intents["named_region"] or f"{valid_coords[0]}:{valid_coords[1]}"
            _add("solve_local_region", {"bounds": bounds, "until_depth": 6})
            _add("analyze_position", {"top_k": 5})
            _add("build_textbook_diagrams", {"region": bounds, "max_pv_len": 6})
            _add("render_board_image", {"overlay": "ownership", "region": bounds})
            return calls

        if intents["compare"]:
            ma, mb = valid_coords[0], valid_coords[1]
            _add("analyze_position", {"top_k": 5})
            _add("compare_moves", {"move_a": ma, "move_b": mb})
            _add("build_textbook_diagrams", {"focus_move": mb, "compare_move": ma, "region": "auto", "max_pv_len": 6})
            _add("render_board_image", {"overlay": "ownership", "region": "auto", "markers": {"A": ma, "B": mb}})
            return calls

        if intents["sequence"]:
            # If user asked "A 대신 B 두고 C 하면", compare or simulate B, C...
            seq_moves = valid_coords[:]
            if "대신" in user_text and len(seq_moves) >= 3:
                seq_moves = seq_moves[1:]
            _add("analyze_position", {"top_k": 5})
            _add("simulate_sequence", {"moves": seq_moves, "analyze_end": True})
            focus_mv = seq_moves[0] if seq_moves else None
            _add("build_textbook_diagrams", {"focus_move": focus_mv, "region": "auto", "max_pv_len": 6})
            _add("render_board_image", {"overlay": "ownership+variation", "region": "auto", "variation": seq_moves})
            return calls

        if intents["vitality"]:
            target_stone = None
            for c in valid_coords:
                if board.stone_at(c) is not None:
                    target_stone = c
                    break
            if target_stone is None and last_weak:
                target_stone = last_weak
            if target_stone is None:
                # Pick smallest-liberty non-settled group on board
                groups = sorted(board.get_all_groups(), key=lambda g: (len(g.true_eyes), len(g.liberties)))
                if groups:
                    target_stone = groups[0].gtp_stones[0]
            _add("analyze_position", {"top_k": 5})
            if target_stone:
                _add("check_group_vitality", {"stone": target_stone})
            if intents["tenuki"] or "어디" in user_text or "손" in user_text:
                _add("probe_tenuki", {})
            _add("build_textbook_diagrams", {"region": intents["named_region"] or "auto", "max_pv_len": 6})
            _add("render_board_image", {"overlay": "weak_groups", "region": "auto"})
            return calls

        if intents["tenuki"]:
            _add("analyze_position", {"top_k": 5})
            _add("probe_tenuki", {})
            _add("build_textbook_diagrams", {"region": intents["named_region"] or "auto", "max_pv_len": 6})
            _add("render_board_image", {"overlay": "ownership", "region": "auto"})
            return calls

        # General / follow-up question: analyze + probe_tenuki + optional vitality + textbook diagrams + render
        _add("analyze_position", {"top_k": 5})
        if valid_coords and board.stone_at(valid_coords[0]) is not None:
            _add("check_group_vitality", {"stone": valid_coords[0]})
        elif last_weak and any(k in user_text for k in ("그 돌", "이 돌", "그럼", "근거", "타개", "공격", "어떻게")):
            _add("check_group_vitality", {"stone": last_weak})
        elif last_coords and any(k in user_text for k in ("그 수", "대신", "그럼")):
            _add("simulate_sequence", {"moves": last_coords[:2], "analyze_end": True})
        _add("probe_tenuki", {})
        focus_legal = (
            valid_coords[0]
            if (valid_coords and board.is_legal(board.to_play, valid_coords[0])[0])
            else None
        )
        _add("build_textbook_diagrams", {"focus_move": focus_legal, "region": intents["named_region"] or "auto", "max_pv_len": 6})
        _add("render_board_image", {"overlay": "all", "region": intents["named_region"] or "auto"})
        return calls

    def _synthesize_answer(
        self,
        user_text: str,
        board: GoBoard,
        tool_results: list[tuple[str, dict[str, Any]]],
    ) -> str:
        by_name: dict[str, dict[str, Any]] = {}
        for name, res in tool_results:
            by_name[name] = res

        lines: list[str] = []
        player_ko = "흑" if board.to_play == "B" else "백"

        kb_res = by_name.get("retrieve_textbook_principles") or {}
        principles = kb_res.get("principles") or []
        ana = by_name.get("analyze_position")
        dia_res = by_name.get("build_textbook_diagrams") or {}
        diagrams = dia_res.get("diagrams") or []
        cmp_res = by_name.get("compare_moves")
        sim_res = by_name.get("simulate_sequence")
        vit = by_name.get("check_group_vitality")
        ten = by_name.get("probe_tenuki")
        loc = by_name.get("solve_local_region")

        # 1. 핵심 원리
        if principles:
            p0 = principles[0]
            lines.append(
                f"### 📘 핵심 원리 — {p0['title']} ({p0['domain']} · {p0['level']})\n"
                f"{p0['core_principle']}"
            )
        else:
            lines.append("### 📘 핵심 원리\n부분의 수읽기와 판 전체의 실리·세력·선수 관계를 함께 비교해 최적의 응수를 선택해야 합니다.")

        # 2. <1도> 현재 장면 진단
        d1 = next((d for d in diagrams if d.get("diagram_number") == 1), None)
        d2 = next((d for d in diagrams if d.get("diagram_number") == 2), None)
        d3 = next((d for d in diagrams if d.get("diagram_number") == 3), None)
        d4 = next((d for d in diagrams if d.get("diagram_number") == 4), None)

        if d1:
            tri_txt = f"직전 수 △({', '.join(d1['triangle'])}) 이후 " if d1.get("triangle") else ""
            mk = d1.get("markers") or {}
            ab_txt = ", ".join(f"{k}={v}" for k, v in mk.items())
            eval_txt = ""
            if ana:
                wr_b = ana["winrate_black"] * 100.0
                sc_b = ana["score_lead_black"]
                lead_str = f"흑 +{abs(sc_b):.1f}집 우세" if sc_b >= 0 else f"백 +{abs(sc_b):.1f}집 우세"
                eval_txt = f" 현재 **{player_ko} 차례**이며, KataGo 분석 기준 흑 승률 {wr_b:.1f}% ({lead_str})입니다."
            vit_short = ""
            if vit and "group" in vit:
                g = vit["group"]
                g_ko = "흑" if g["color"] == "B" else "백"
                vit_short = (
                    f" 특히 `{g['anchor']}` {g_ko}돌 그룹(활로 {g['liberty_count']}개, 확정 눈 {g['true_eye_count']}개)은 "
                    f"**{vit['advice_summary_ko']}** 상태입니다."
                )
            lines.append(
                f"\n**<1도>** {tri_txt}{player_ko}이 선택할 주요 후보({ab_txt})를 비교한 장면입니다.{eval_txt}{vit_short}"
            )
        elif ana:
            wr_b = ana["winrate_black"] * 100.0
            sc_b = ana["score_lead_black"]
            lead_str = f"흑 +{abs(sc_b):.1f}집 우세" if sc_b >= 0 else f"백 +{abs(sc_b):.1f}집 우세"
            lines.append(
                f"\n현재 국면은 **{player_ko} 차례**이며, KataGo 분석 기준 **흑 승률 {wr_b:.1f}% ({lead_str})**입니다."
            )

        # 3. <2도> 실패 / 대안 변화도
        if d2:
            seq2 = " → ".join(d2.get("sequence") or [])
            sc2_b = d2["score_lead_black"]
            wr2_b = d2["winrate_black"] * 100.0
            side2 = "흑" if sc2_b >= 0 else "백"
            diff2 = d2.get("score_vs_best", 0.0)
            loss_txt = (
                f"최선 대비 **{abs(diff2):.1f}집 손해**입니다."
                if diff2 < -0.2
                else f"최선과 **{abs(diff2):.1f}집 차이**로 비교해 볼 수 있습니다."
            )
            trade2 = d2.get("region_tradeoff_alt_minus_best") or {}
            reg_notes = [
                f"{v['label_ko']}({v['delta_for_player']:+.1f}집)"
                for v in list(trade2.values())[:2]
                if abs(v.get("delta_for_player", 0.0)) >= 0.3
            ]
            trade_txt = f" 구역별로는 {', '.join(reg_notes)} 변화가 생깁니다." if reg_notes else ""
            lines.append(
                f"\n**<2도>** 대안인 `{d2.get('focus_move')}`로 진행하면 `{seq2}` 수순이 예상되며, "
                f"흑 승률 {wr2_b:.1f}%({side2} +{abs(sc2_b):.1f}집 우세)로 {loss_txt}{trade_txt}"
            )

        # 4. <3도> 정답 / 최선 변화도
        if d3:
            seq3 = " → ".join(d3.get("sequence") or [])
            sc3_b = d3["score_lead_black"]
            wr3_b = d3["winrate_black"] * 100.0
            side3 = "흑" if sc3_b >= 0 else "백"
            lines.append(
                f"\n**<3도>** 여기서는 추천수: `{d3.get('best_move')}`로 두는 것이 정수입니다. "
                f"`{seq3}`의 수순으로 진행되면 흑 승률 {wr3_b:.1f}%({side3} +{abs(sc3_b):.1f}집 우세)로 균형을 가장 잘 잡을 수 있습니다."
            )

        # 5. <4도> 상대 다른 응수 분기
        if d4:
            seq4 = " → ".join(d4.get("sequence") or [])
            lines.append(
                f"\n**<4도>** 만약 상대가 다른 수로 응수하더라도 `{seq4}`로 받아 두터움과 실리를 함께 확보할 수 있습니다."
            )

        # 6. 질문별 정밀 도구 근거 보강
        detail_lines: list[str] = []
        if cmp_res:
            if "error" in cmp_res:
                detail_lines.append(
                    f"- **착수 검증 오류**: 요청하신 수 중 합법이 아닌 수가 있습니다 "
                    f"({cmp_res['move_a']['move']}: {cmp_res['move_a']['reason']}, "
                    f"{cmp_res['move_b']['move']}: {cmp_res['move_b']['reason']})."
                )
            else:
                ma = cmp_res["move_a"]
                mb = cmp_res["move_b"]
                diff = cmp_res["score_diff_a_minus_b"]
                better = cmp_res["better_move"]
                detail_lines.append(
                    f"- **두 수 정밀 비교 (`{ma['move']}` vs `{mb['move']}`)**: `{better}` 쪽이 **{abs(diff):.1f}집** 더 유리합니다."
                )
                detail_lines.append(
                    f"  - `{ma['move']}`: 흑 승률 {ma['winrate_black']*100:.1f}%, "
                    f"{'흑' if ma['score_lead_black'] >= 0 else '백'} +{abs(ma['score_lead_black']):.1f}집 우세 | "
                    f"상대 최선 응수 `{ma['best_opponent_reply']}` (`{' → '.join(ma['opponent_continuation_pv'][:4])}`)"
                )
                detail_lines.append(
                    f"  - `{mb['move']}`: 흑 승률 {mb['winrate_black']*100:.1f}%, "
                    f"{'흑' if mb['score_lead_black'] >= 0 else '백'} +{abs(mb['score_lead_black']):.1f}집 우세 | "
                    f"상대 최선 응수 `{mb['best_opponent_reply']}` (`{' → '.join(mb['opponent_continuation_pv'][:4])}`)"
                )

        if sim_res:
            if not sim_res["sequence_valid"]:
                detail_lines.append(f"- **가상 수순 규칙 오류**: `{sim_res['abort_reason']}` 단계에서 둘 수 없는 수입니다.")
            else:
                ev = sim_res.get("evaluation") or {}
                caps = sim_res.get("total_captured_during_sim", {})
                steps_txt = []
                for s in sim_res["steps"]:
                    extra = []
                    if s.get("captured"):
                        extra.append(f"따냄 {len(s['captured'])}점")
                    if s.get("enemy_groups_in_atari"):
                        extra.append(f"단수({','.join(s['enemy_groups_in_atari'])})")
                    if s.get("self_atari"):
                        extra.append("자충/단수")
                    steps_txt.append(f"{s['color']} {s['move']}" + (f"({', '.join(extra)})" if extra else ""))
                detail_lines.append(f"- **가상 수순 검증**: {' → '.join(steps_txt)}")
                if ev:
                    end_sc = ev["end_score_lead_black"]
                    end_wr_b = ev["end_winrate_black"] * 100.0
                    end_side = "흑" if end_sc >= 0 else "백"
                    detail_lines.append(
                        f"  - 종료 후 변화: {ev['score_delta_for_root_player']:+.1f}집 "
                        f"(종료 시점 흑 승률 {end_wr_b:.1f}%, {end_side} +{abs(end_sc):.1f}집 우세)"
                    )
                if caps.get("B", 0) or caps.get("W", 0):
                    detail_lines.append(f"  - 수순 중 포획: 흑 {caps.get('B', 0)}점 / 백 {caps.get('W', 0)}점")

        if vit and "group" in vit:
            g = vit["group"]
            f_def = vit["if_friendly_defends_first"]
            o_atk = vit["if_opponent_attacks_first"]
            detail_lines.append(
                f"- **사활·활로 검증 (`{g['anchor']}`)**: {g['anchor']} 활로 {g['liberty_count']}개, 확정 눈 {g['true_eye_count']}개, "
                f"아군 방어 `{f_def['best_move']}`(생존도 `{f_def['resulting_group_ownership']:+.2f}`) vs "
                f"상대 공격 `{o_atk['best_move']}`(생존도 `{o_atk['resulting_group_ownership']:+.2f}`)"
            )
            if vit.get("ladder_check") and vit["ladder_check"].get("can_capture"):
                detail_lines.append(f"  - **축 주의**: `{vit['ladder_check']['attacker_first_move']}`로 몰면 축에 걸립니다.")
        elif vit and "error" in vit:
            detail_lines.append(f"- **돌 그룹 확인**: `{vit['stone']}` 위치에는 돌이 없습니다.")

        if ten:
            urg_map = {
                "urgent_sente": "절대 선수(손을 빼면 큰 손실)",
                "clear_sente": "선수성 급소(손을 빼면 불리해짐)",
                "small_or_gote": "후수 또는 손빼기 가능한 자리",
            }
            reg = ten.get("largest_impacted_region") or {}
            reg_txt = f", 주요 타격 구역: {reg.get('label_ko', '')}" if reg else ""
            detail_lines.append(
                f"- **손빼기(테누키) 검증**: 손 뺐을 때 기대 손실 **{ten['tenuki_point_loss']:.1f}집** "
                f"(승률 {ten['tenuki_winrate_drop']*100:.1f}%p 하락) → **{urg_map.get(ten['urgency'], ten['urgency'])}**"
            )
            if ten.get("opponent_punishment_move"):
                detail_lines.append(
                    f"  - 상대 응징 급소: `{ten['opponent_punishment_move']}` "
                    f"(`{' → '.join(ten.get('opponent_punishment_pv', [])[:4])}`{reg_txt})"
                )

        if loc:
            tops = loc.get("local_top_moves") or []
            top_txt = ", ".join(f"{m['move']}({'→'.join(m.get('pv', [])[:3])})" for m in tops[:3])
            detail_lines.append(
                f"- **국지 수읽기 (`{loc['bounds_gtp']}`, `allowMoves` 깊이 {loc['until_depth']}수)**: {top_txt}"
            )

        if detail_lines:
            lines.append("\n**🔍 KataGo·규칙 교차 검증 근거**")
            lines.extend(detail_lines)

        if principles:
            lines.append(f"\n> **정리:** {principles[0]['core_principle']}")

        return "\n".join(lines)

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        board: GoBoard,
        turn_context: dict[str, Any],
    ) -> BackendTurnResponse:
        # Find the original user question of this turn (ignoring tool-loop image reminder user messages)
        last_user = ""
        last_user_idx = -1
        for i, m in enumerate(messages):
            if m["role"] == "user" and not m.get("image_paths"):
                last_user = str(m.get("content", ""))
                last_user_idx = i

        tool_results_this_turn: list[tuple[str, dict[str, Any]]] = []
        for m in messages[last_user_idx + 1 :]:
            if m["role"] == "tool":
                try:
                    parsed = json.loads(str(m.get("content", "{}")))
                except json.JSONDecodeError:
                    parsed = {"raw": m.get("content")}
                tool_results_this_turn.append((m.get("name", ""), parsed))

        if not tool_results_this_turn:
            calls = self._plan_tool_calls(last_user, board, turn_context)
            return BackendTurnResponse(content="", tool_calls=calls)

        answer = self._synthesize_answer(last_user, board, tool_results_this_turn)
        return BackendTurnResponse(content=answer, tool_calls=[])
