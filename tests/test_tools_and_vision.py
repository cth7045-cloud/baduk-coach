"""Tests for all 9 BadukToolkit verification & textbook tools and Pillow board+heatmap rendering."""

from pathlib import Path

from PIL import Image

from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.engine.mock import HeuristicFallbackEngine
from baduk_coach.tools.schemas import TOOLS_SCHEMA
from baduk_coach.tools.toolkit import BadukToolkit


def test_all_9_tools_and_vision_outputs(tmp_path: Path):
    sgf_path = Path(__file__).resolve().parent.parent / "data" / "sample_games" / "pro_commented_sample.sgf"
    game = load_sgf(sgf_path)
    board, _ = board_at_move(game, 34)

    engine = HeuristicFallbackEngine()
    tk = BadukToolkit(board=board, engine=engine, output_dir=tmp_path, default_visits=30)

    assert len(TOOLS_SCHEMA) == 9

    # 1. analyze_position
    r1 = tk.dispatch("analyze_position", {"top_k": 4})
    assert "winrate_black" in r1 and "score_lead_black" in r1 and len(r1["top_moves"]) >= 1

    # 2. compare_moves
    r2 = tk.dispatch("compare_moves", {"move_a": "Q12", "move_b": "N14"})
    assert "score_diff_a_minus_b" in r2 and "region_tradeoff_a_minus_b" in r2

    # 3. simulate_sequence
    r3 = tk.dispatch("simulate_sequence", {"moves": ["Q12", "O13"], "analyze_end": True})
    assert r3["sequence_valid"] is True and "evaluation" in r3

    # 4. check_group_vitality
    r4 = tk.dispatch("check_group_vitality", {"stone": "R11"})
    assert r4["group"]["color"] == "W" and "vitality_swing" in r4

    # 5. probe_tenuki
    r5 = tk.dispatch("probe_tenuki", {})
    assert "tenuki_point_loss" in r5 and r5["urgency"] in {"urgent_sente", "clear_sente", "small_or_gote"}

    # 6. solve_local_region
    r6 = tk.dispatch("solve_local_region", {"bounds": "M12:T19", "until_depth": 4})
    assert r6["bounds_gtp"] == "M12:T19" and len(r6["local_top_moves"]) >= 1

    # 7. render_board_image
    r7 = tk.dispatch(
        "render_board_image",
        {"overlay": "all", "region": "M12:T19", "variation": ["Q12", "O13"], "markers": {"A": "Q12", "B": "N14"}},
    )
    img_path = Path(r7["image_path"])
    assert img_path.exists() and img_path.stat().st_size > 2000
    with Image.open(img_path) as im:
        assert im.size == (r7["width"], r7["height"])
        assert im.width > 200 and im.height > 200

    # 8. retrieve_textbook_principles
    r8 = tk.dispatch("retrieve_textbook_principles", {"query": "미생마 근거 확보와 탈출", "level": "중급", "top_k": 3})
    assert len(r8["principles"]) == 3
    assert any("미생" in p["title"] or "미생" in p["core_principle"] for p in r8["principles"])

    # 9. build_textbook_diagrams
    r9 = tk.dispatch("build_textbook_diagrams", {"focus_move": "N14", "compare_move": "Q12", "region": "auto"})
    assert 3 <= r9["diagram_count"] <= 4
    assert Path(r9["sheet_image_path"]).exists()
    for d in r9["diagrams"]:
        assert Path(d["image_path"]).exists()

    assert len(tk.trace) == 9
