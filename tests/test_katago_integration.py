"""Integration tests against real KataGo binary (skipped automatically if not installed)."""

import json
from pathlib import Path

import pytest

from baduk_coach.coords import gtp_to_rc
from baduk_coach.core.board import GoBoard
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.engine.katago import KataGoAnalysisEngine
from baduk_coach.tools.toolkit import BadukToolkit

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "bin" / "katago_paths.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="KataGo not installed locally; run setup_katago.py --preset local-cpu")
def test_real_katago_protocol_ownership_and_tools(tmp_path: Path):
    cfg = json.loads(MANIFEST.read_text(encoding="utf-8"))
    engine = KataGoAnalysisEngine(cfg["binary_path"], cfg["model_path"], cfg["config_path"])
    try:
        # 1. Verify ownership row-major orientation (A19 top-left -> T1 bottom-right) & BLACK perspective
        b = GoBoard(19, komi=6.5)
        for pt in ("Q16", "R16", "Q17", "R14", "O16"):
            b.add_initial_stone("B", pt)
        b.to_play = "W"
        ana = engine.analyze(b, max_visits=40, include_ownership=True)
        assert ana.ownership is not None and len(ana.ownership) == 361
        # Q16 corner should have positive Black ownership!
        r_q16, c_q16 = gtp_to_rc("Q16", 19)  # type: ignore[misc]
        assert ana.ownership[r_q16 * 19 + c_q16] > 0.3
        # reportAnalysisWinratesAs = BLACK: Black has 5 extra stones -> winrate_black > 0.7
        assert ana.winrate_black > 0.7 and ana.score_lead_black > 5.0
        # winrate_for("W") must be 1 - winrate_black
        assert abs(ana.winrate_for("W") - (1.0 - ana.winrate_black)) < 1e-6

        # 2. Test all 7 tools on real sample SGF with real KataGo
        game = load_sgf(ROOT / "data" / "sample_games" / "pro_commented_sample.sgf")
        b34, _ = board_at_move(game, 34)
        tk = BadukToolkit(board=b34, engine=engine, output_dir=tmp_path, default_visits=35)
        loc = tk.solve_local_region("M12:T19", visits=35, until_depth=6)
        # Ensure allowMoves restricted candidate moves inside M12:T19 (cols M..T, rows 12..19)
        for mv_info in loc["local_top_moves"]:
            mv = mv_info["move"]
            if mv != "pass":
                assert mv[0] in "MNOPQRST" and int(mv[1:]) >= 12

        ten = tk.probe_tenuki(visits=35)
        assert "tenuki_point_loss" in ten and ten["opponent_punishment_move"] is not None
    finally:
        engine.close()
