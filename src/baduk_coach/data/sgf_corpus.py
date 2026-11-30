"""Extract real SGF commentary (C[...]) paired with KataGo analysis and board images for SFT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from baduk_coach.agent.prompts import SYSTEM_PROMPT_KO
from baduk_coach.core.sgf import extract_commented_positions, load_sgf
from baduk_coach.engine.base import AnalysisEngine
from baduk_coach.tools.schemas import TOOLS_SCHEMA
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.vision.renderer import BoardRenderer


def build_sgf_commentary_corpus(
    sgf_paths: list[str | Path],
    engine: AnalysisEngine,
    output_jsonl: str | Path,
    render_dir: str | Path = "renders/sgf_corpus",
    visits: int = 80,
    min_comment_chars: int = 10,
) -> dict[str, Any]:
    """Convert real commented SGF positions into ShareGPT/Qwen tool-grounded training examples."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_base = Path(render_dir)
    render_base.mkdir(parents=True, exist_ok=True)
    renderer = BoardRenderer()

    records: list[dict[str, Any]] = []
    for sgf_file in sgf_paths:
        sgf_p = Path(sgf_file)
        game = load_sgf(sgf_p)
        positions = extract_commented_positions(game, min_comment_chars=min_comment_chars)

        for item in positions:
            mv_num = item["move_number"]
            board = item["board"]
            comment = item["comment"]
            tk = BadukToolkit(
                board=board,
                engine=engine,
                renderer=renderer,
                output_dir=render_base / sgf_p.stem,
                default_visits=visits,
            )
            ana_res = tk.analyze_position(visits=visits, top_k=3)
            img_res = tk.render_board_image(overlay="ownership", region="auto")

            player_ko = "흑" if board.to_play == "B" else "백"
            last_mv = item["played_move"]
            last_str = f"직전 착수 `{last_mv[0]} {last_mv[1]}` 이후, " if last_mv else ""
            user_prompt = (
                f"{last_str}현재 제{mv_num}수({player_ko} 차례) 국면의 바둑 원리와 핵심 포인트를 분석해 주세요."
            )

            # Combine authentic human/pro commentary C[...] with grounded KataGo tool metrics
            wr_b = ana_res["winrate_black"] * 100.0
            sc_b = ana_res["score_lead_black"]
            lead_side = "흑" if sc_b >= 0 else "백"
            tops = ana_res.get("top_moves") or []
            top_line = f" (KataGo 검증: 흑 승률 {wr_b:.1f}%, {lead_side} +{abs(sc_b):.1f}집 우세"
            if tops:
                top_line += f", 추천 후보 `{tops[0]['move']}`"
            top_line += ")"

            assistant_text = f"{comment}\n\n{top_line}"

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_KO},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "analyze_position", "arguments": json.dumps({"top_k": 3})},
                        },
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "render_board_image",
                                "arguments": json.dumps({"overlay": "ownership", "region": "auto"}),
                            },
                        },
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_0",
                    "name": "analyze_position",
                    "content": json.dumps(ana_res, ensure_ascii=False),
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "render_board_image",
                    "content": json.dumps(img_res, ensure_ascii=False),
                },
                {
                    "role": "user",
                    "content": "생성된 바둑판과 Ownership 히트맵을 바탕으로 해설을 정리해 주세요.",
                    "image_paths": [img_res["image_path"]],
                },
                {"role": "assistant", "content": assistant_text},
            ]

            records.append(
                {
                    "source": "sgf_commentary",
                    "sgf_file": str(sgf_p),
                    "move_number": mv_num,
                    "board": board.to_katago_query_base(),
                    "tools": TOOLS_SCHEMA,
                    "images": [img_res["image_path"]],
                    "messages": messages,
                }
            )

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"output_jsonl": str(out_path), "count": len(records)}
