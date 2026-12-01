"""Tests for Stage 1 (30급 → 20급) Go concepts, 14-ch spatial encoding, generator, exam, and CLI dry-runs."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from baduk_coach.board_lm import (
    BOARD_FEATURE_CHANNELS,
    CHANNEL_NAMES,
    BoardEncoderConfig,
    board_from_dict,
    board_to_dict,
    board_to_spatial_targets,
    board_to_tensor,
    format_board_lm_prompt,
)
from baduk_coach.core.board import GoBoard
from baduk_coach.curriculum import (
    STAGE1_SKILLS,
    detect_empty_triangles,
    detect_tigers_mouths,
    evaluate_stage1_predictions,
    find_capture_and_escape_moves,
    find_connecting_and_cutting_moves,
    find_double_atari_moves,
    find_snapback_moves,
    generate_stage1_dataset,
    move_creates_empty_triangle,
    move_forms_tigers_mouth,
)

ROOT = Path(__file__).resolve().parent.parent


def test_symbolic_concept_detectors():
    # 1. Empty triangle vs Tiger's mouth
    b = GoBoard(size=9, to_play="B")
    for pt in ("C6", "C5", "E7", "F6"):
        b.add_initial_stone("B", pt)
    assert move_creates_empty_triangle(b, "B", "D5") is True
    assert move_creates_empty_triangle(b, "B", "E5") is False
    assert move_forms_tigers_mouth(b, "B", "E5") is True

    b_tri = b.clone()
    b_tri.play("B", "D5")
    assert len(detect_empty_triangles(b_tri, "B")) >= 1

    b_mouth = b.clone()
    b_mouth.play("B", "E5")
    assert len(detect_tigers_mouths(b_mouth, "B")) >= 1

    # 2. Connect & Cut
    b_cc = GoBoard(size=9, to_play="B")
    for pt in ("C7", "D7", "B6", "B5"):
        b_cc.add_initial_stone("B", pt)
    for pt in ("B7", "B8", "D5"):
        b_cc.add_initial_stone("W", pt)
    cc = find_connecting_and_cutting_moves(b_cc, "B")
    assert any(m["move"] == "C6" for m in cc["connect_moves"])
    assert any(m["move"] == "C6" for m in cc["cut_moves"])

    # 3. Double atari
    b_da = GoBoard(size=9, to_play="B")
    b_da.add_initial_stone("W", "C6")
    b_da.add_initial_stone("W", "D5")
    for pt in ("C7", "B6", "D4", "E5"):
        b_da.add_initial_stone("B", pt)
    das = find_double_atari_moves(b_da, "B")
    assert any(d["move"] in ("C5", "D6") for d in das)

    # 4. Snapback & Capture/Escape
    b_sb = GoBoard(size=9, to_play="B")
    for pt in ("B9", "B8", "B7", "C7", "D9", "D8"):
        b_sb.add_initial_stone("W", pt)
    for pt in ("A9", "A8", "A7", "B6", "C6", "D7", "E8", "E9"):
        b_sb.add_initial_stone("B", pt)
    snaps = find_snapback_moves(b_sb, "B")
    assert any(s["move"] == "C8" and s["recaptured_count"] >= 6 for s in snaps)

    b_cap = GoBoard(size=9, to_play="B")
    b_cap.add_initial_stone("W", "E5")
    for pt in ("E6", "D5", "F5"):
        b_cap.add_initial_stone("B", pt)
    ce = find_capture_and_escape_moves(b_cap, "B")
    assert any(m["move"] == "E4" for m in ce["capture_moves"])


def test_board_tensor_targets_and_roundtrip():
    assert BOARD_FEATURE_CHANNELS == 14 and len(CHANNEL_NAMES) == 14

    # Construct a board with a real ko capture
    b = GoBoard(size=9, to_play="W")
    for pt in ("B8", "B6", "A7", "C7"):
        b.add_initial_stone("B", pt)
    for pt in ("C8", "C6", "D7"):
        b.add_initial_stone("W", pt)
    b.play("W", "B7")
    assert b.ko_point is not None

    x = board_to_tensor(b, marker_a="C7", marker_b="D6", pad_to=19)
    assert x.shape == (14, 19, 19) and x.dtype == np.float32
    assert float(x[0, :9, :9].sum()) == 81.0
    assert float(x[0, 9:, :].sum()) == 0.0
    assert float(x[9].sum()) == 1.0  # ko_forbidden channel
    assert float(x[12].sum()) == 1.0 and float(x[13].sum()) == 1.0  # markers A & B

    tgts = board_to_spatial_targets(b, target_move="E5", pad_to=19)
    assert tgts["liberty_class"].shape == (19, 19)
    assert (tgts["liberty_class"][9:, :] == -100).all()
    assert int(tgts["policy_target"]) >= 0

    spec = board_to_dict(b)
    b2 = board_from_dict(spec)
    assert b2.size == 9 and b2.to_play == b.to_play and b2.ko_point == b.ko_point
    assert np.array_equal(board_to_tensor(b), board_to_tensor(b2))

    cfg = BoardEncoderConfig()
    assert cfg.in_channels == 14
    prompt = format_board_lm_prompt("활로가 몇 개인가요?", 9)
    assert "<|board|>" in prompt and "9x9" in prompt


def test_stage1_dataset_oracle_pass_and_dummy_fail():
    items = generate_stage1_dataset(count=160, seed=123, board_sizes=(9, 19))
    assert len(items) == 160
    assert len({it["skill_id"] for it in items}) == len(STAGE1_SKILLS)

    oracle_res = evaluate_stage1_predictions(items, [it["answer_text"] for it in items])
    assert oracle_res["overall_accuracy"] == 1.0
    assert oracle_res["promoted_to_stage2"] is True

    dummy_res = evaluate_stage1_predictions(items, ["<answer>Z99</answer>"] * len(items))
    assert dummy_res["overall_accuracy"] == 0.0
    assert dummy_res["promoted_to_stage2"] is False


def test_stage1_cli_scripts_end_to_end(tmp_path: Path):
    curr_dir = tmp_path / "curriculum"
    p_build = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_stage1_curriculum.py"),
            "--train-count",
            "32",
            "--exam-count",
            "16",
            "--output-dir",
            str(curr_dir),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    build_info = json.loads(p_build.stdout)
    assert build_info["train_count"] == 32 and build_info["exam_count"] == 16
    assert build_info["oracle_promoted"] is True

    p_eval = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_stage1_exam.py"),
            "--exam",
            str(curr_dir / "stage1_exam.jsonl"),
            "--mode",
            "oracle",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    eval_info = json.loads(p_eval.stdout)
    assert eval_info["overall_accuracy"] == 1.0 and eval_info["promoted_to_stage2"] is True

    p_train_dry = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_stage1_board_lm.py"),
            "--config",
            str(ROOT / "configs" / "train_stage1_board_lm.yaml"),
            "--dataset",
            str(curr_dir / "stage1_train.jsonl"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    dry_info = json.loads(p_train_dry.stdout)
    assert dry_info["dry_run"] is True and dry_info["tensor_batch_shape"] == [16, 14, 19, 19]
