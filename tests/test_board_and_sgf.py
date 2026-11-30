"""Tests for Layer 1 Go coordinates, rules, eye detection, ladder reader, and SGF parser."""

from pathlib import Path

import pytest

from baduk_coach.coords import extract_gtp_coords, gtp_to_rc, rc_to_gtp, sgf_to_rc
from baduk_coach.core.board import GoBoard
from baduk_coach.core.sgf import board_at_move, extract_commented_positions, load_sgf


def test_coordinate_conversions_and_orientation():
    # A19 must be top-left (0, 0) and T1 must be bottom-right (18, 18) to match KataGo ownership
    assert gtp_to_rc("A19", 19) == (0, 0)
    assert gtp_to_rc("T1", 19) == (18, 18)
    assert rc_to_gtp(0, 0, 19) == "A19"
    assert rc_to_gtp(18, 18, 19) == "T1"
    # 'I' is skipped in GTP: H is col 7, J is col 8
    assert gtp_to_rc("H10", 19) == (9, 7)
    assert gtp_to_rc("J10", 19) == (9, 8)
    assert sgf_to_rc("pd", 19) == gtp_to_rc("Q16", 19)
    with pytest.raises(ValueError):
        gtp_to_rc("I10", 19)

    valid, invalid = extract_gtp_coords("Q16과 I10, Q0, D20, T1을 보세요", 19)
    assert "Q16" in valid and "T1" in valid
    assert set(invalid) == {"I10", "Q0", "D20"}


def test_capture_suicide_and_ko():
    b = GoBoard(9)
    # Surround white stone at B2 (A2, C2, B3, B1)
    b.add_initial_stone("W", "B2")
    b.add_initial_stone("B", "A2")
    b.add_initial_stone("B", "C2")
    b.add_initial_stone("B", "B3")
    res = b.play("B", "B1")
    assert res.legal
    assert res.captured == ["B2"]
    assert b.stone_at("B2") is None

    # Suicide check at A1 when surrounded by B at A2 and B1
    b2 = GoBoard(9)
    b2.add_initial_stone("B", "A2")
    b2.add_initial_stone("B", "B1")
    b2.to_play = "W"
    ok, reason = b2.is_legal("W", "A1")
    assert not ok and reason == "suicide_illegal"

    # Ko check
    ko = GoBoard(9)
    for pt in ("D5", "E6", "E4", "F5"):
        ko.add_initial_stone("B" if pt in ("D5", "E6", "E4") else "W", pt)
    ko.add_initial_stone("W", "D6")
    ko.add_initial_stone("W", "D4")
    ko.add_initial_stone("B", "F6")
    ko.add_initial_stone("B", "F4")
    # Actually simplest classic ko:
    k = GoBoard(9)
    k.add_initial_stone("B", "D5")
    k.add_initial_stone("B", "E6")
    k.add_initial_stone("B", "E4")
    k.add_initial_stone("W", "E5")
    k.add_initial_stone("W", "F6")
    k.add_initial_stone("W", "F4")
    k.add_initial_stone("W", "G5")
    k.to_play = "B"
    r1 = k.play("B", "F5")
    assert r1.legal and r1.captured == ["E5"] and r1.ko_created == "E5"
    r2 = k.play("W", "E5")
    assert not r2.legal and r2.reason == "ko_violation"


def test_true_vs_false_eye_and_two_eye_life():
    # Corner two-eye group at A9/B9/C9/C8/C7/B7/A7 with eyes at A8 and B8?
    # Let's build two separated corner eyes: A9 (eye) surrounded by A8, B9 (and B8 diag);
    # and C9 (eye) surrounded by B9, D9, C8 (and B8, D8 diags).
    b = GoBoard(9)
    for pt in ("A8", "B9", "B8", "D9", "C8", "D8"):
        b.add_initial_stone("B", pt)
    # Connect A8-B8-C8-D8-D9 and B9 so it's one group with eyes at A9 and C9
    grp = b.get_group("B8")
    assert grp is not None
    assert set(grp.true_eyes) == {"A9", "C9"}
    assert grp.unconditionally_alive

    # False eye on edge: B1 surrounded by A1, C1, B2, with enemy W on diagonal A2 and C2
    bf = GoBoard(9)
    for pt in ("A1", "C1", "B2", "A2", "C2"):
        bf.add_initial_stone("B" if pt in ("A1", "C1", "B2") else "W", pt)
    gf = bf.get_group("B2")
    assert gf is not None
    assert "B1" in gf.false_eyes
    assert not gf.unconditionally_alive


def test_ladder_working_vs_broken():
    # Classic diagonal ladder: W(D6, D5) surrounded by B(C6, D7, E6, C5) -> W has 2 liberties (D4, E5)
    b = GoBoard(19)
    for pt in ("D6", "D5"):
        b.add_initial_stone("W", pt)
    for pt in ("C6", "D7", "E6", "C5"):
        b.add_initial_stone("B", pt)
    lad = b.detect_ladder("D6")
    assert lad["in_ladder"] and lad["can_capture"]

    # Add a White ladder breaker stone along the diagonal (H2)
    b_broken = b.clone()
    b_broken.add_initial_stone("W", "H2")
    lad2 = b_broken.detect_ladder("D6")
    assert not lad2["can_capture"]


def test_sample_sgf_parsing_and_commentary():
    sgf_path = Path(__file__).resolve().parent.parent / "data" / "sample_games" / "pro_commented_sample.sgf"
    game = load_sgf(sgf_path)
    assert game.board_size == 19
    assert len(game.mainline()) >= 35
    board, meta = board_at_move(game, 34)
    assert meta["move_number"] == 34
    assert board.stone_at("R11") == "W"
    comments = extract_commented_positions(game, min_comment_chars=10)
    assert len(comments) >= 15
