"""Tests for BadukCoachAgent, HallucinationVerifier, data pipeline, and training dry-runs."""

from pathlib import Path

from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.data.sgf_corpus import build_sgf_commentary_corpus
from baduk_coach.data.trajectory_collector import collect_trajectories_from_sgf
from baduk_coach.engine.katago import build_katago_env
from baduk_coach.engine.mock import HeuristicFallbackEngine
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.training.rl_verifier import run_dpo_or_grpo
from baduk_coach.training.sft_qlora import build_sft_config_and_trainer_kwargs, run_sft
from baduk_coach.verifier.checker import HallucinationVerifier


def test_multiturn_agent_and_verifier_pass(tmp_path: Path):
    sgf_path = Path(__file__).resolve().parent.parent / "data" / "sample_games" / "pro_commented_sample.sgf"
    game = load_sgf(sgf_path)
    board, _ = board_at_move(game, 34)
    engine = HeuristicFallbackEngine()
    tk = BadukToolkit(board=board, engine=engine, output_dir=tmp_path / "renders", default_visits=30)
    agent = BadukCoachAgent(board=board, toolkit=tk, backend=DeterministicToolPlannerBackend())

    t1 = agent.ask("우변 R11 백 돌 그룹 지금 미생이야? 근거를 만들어야 해, 밖으로 뛰어야 해?")
    assert t1.verification.passed, f"Unexpected issues: {t1.verification.issues}"
    assert "check_group_vitality" in [c["name"] for c in t1.tool_calls]
    assert len(t1.tool_calls) >= 2

    # Follow-up turn without repeating R11
    t2 = agent.ask("그럼 이 돌을 두고 손을 빼면 몇 집 손해야?")
    assert t2.verification.passed, f"Unexpected issues: {t2.verification.issues}"
    assert "probe_tenuki" in [c["name"] for c in t2.tool_calls]

    t3 = agent.ask("Q12 대신 N14로 두면 어떻게 달라져?")
    assert t3.verification.passed
    assert "compare_moves" in [c["name"] for c in t3.tool_calls]

    traj = agent.export_trajectory()
    assert traj.all_passed
    assert len(traj.rendered_images) >= 2


def test_verifier_catches_hallucinations(tmp_path: Path):
    sgf_path = Path(__file__).resolve().parent.parent / "data" / "sample_games" / "pro_commented_sample.sgf"
    game = load_sgf(sgf_path)
    board, _ = board_at_move(game, 34)
    engine = HeuristicFallbackEngine()
    tk = BadukToolkit(board=board, engine=engine, output_dir=tmp_path, default_visits=25)
    ana = tk.analyze_position(top_k=3)
    vit = tk.check_group_vitality("R11")
    verifier = HallucinationVerifier()

    # 1. Invalid coordinate I10
    r_coord = verifier.verify("I10 자리가 좋은 맥점입니다.", board, tk.trace)
    assert not r_coord.passed and any(i.code == "invalid_coordinate" for i in r_coord.issues)

    # 2. Wrong stone color on occupied point (R11 is White, claim Black)
    r_occ = verifier.verify("R11에 있는 흑돌이 위험합니다.", board, tk.trace)
    assert not r_occ.passed and any(i.code == "stone_occupancy_mismatch" for i in r_occ.issues)

    # 3. Illegal recommended move (R11 is already occupied!)
    r_leg = verifier.verify("추천수: R11 로 두어야 합니다.", board, tk.trace)
    assert not r_leg.passed and any(i.code == "illegal_recommended_move" for i in r_leg.issues)

    # 4. Wrong liberty count
    actual_libs = vit["group"]["liberty_count"]
    wrong_libs = actual_libs + 9
    r_lib = verifier.verify(f"R11 그룹은 활로가 {wrong_libs}개입니다.", board, tk.trace)
    assert not r_lib.passed and any(i.code == "liberty_count_mismatch" for i in r_lib.issues)

    # 5. Flipped winrate / ungrounded winrate
    wrong_wr = 99.0 if ana["winrate_black"] < 0.8 else 1.0
    r_wr = verifier.verify(f"현재 흑 승률 {wrong_wr:.1f}% 입니다.", board, tk.trace)
    assert not r_wr.passed and any(i.code == "winrate_mismatch" for i in r_wr.issues)

    # 6. Numeric claim with empty tool trace
    r_notool = verifier.verify("현재 흑 승률 55.0% 입니다.", board, [])
    assert not r_notool.passed and r_notool.total_score < 0


def test_dataset_pipeline_and_training_dry_runs(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    sgf_path = root / "data" / "sample_games" / "pro_commented_sample.sgf"
    engine = HeuristicFallbackEngine()

    corpus_out = build_sgf_commentary_corpus(
        sgf_paths=[sgf_path],
        engine=engine,
        output_jsonl=tmp_path / "sgf_corpus.jsonl",
        render_dir=tmp_path / "renders_corpus",
        visits=20,
    )
    assert corpus_out["count"] >= 10

    traj_out = collect_trajectories_from_sgf(
        sgf_paths=[sgf_path],
        engine=engine,
        output_dir=tmp_path / "gen",
        move_numbers=[16, 34],
        visits=20,
    )
    assert traj_out["sft_count"] >= 2
    assert traj_out["dpo_count"] >= 1

    # Stage 1 Colab T4 dry-run (must enforce fp16=True, bf16=False)
    sft_t4 = run_sft(
        config_path=root / "configs" / "train_colab_t4.yaml",
        dataset_override=traj_out["sft_jsonl"],
        dry_run=True,
    )
    assert sft_t4["fp16"] is True and sft_t4["bf16"] is False and sft_t4["load_in_4bit"] is True
    assert sft_t4["dataset_rows"] >= 2

    # Stage 2 Vast.ai dry-run (must enforce bf16=True)
    sft_vast = run_sft(
        config_path=root / "configs" / "train_vast_4090_a100.yaml",
        profile="rtx4090_24gb",
        dataset_override=traj_out["sft_jsonl"],
        dry_run=True,
    )
    assert sft_vast["bf16"] is True and sft_vast["fp16"] is False

    dpo_dry = run_dpo_or_grpo(
        config_path=root / "configs" / "train_vast_4090_a100.yaml",
        mode="dpo",
        dry_run=True,
    )
    assert dpo_dry["dry_run"] is True


def test_colab_compat_helpers(tmp_path: Path):
    env = build_katago_env({"PATH": ""})
    assert isinstance(env, dict)

    class ModernSFTConfig:
        def __init__(self, output_dir, dataset_text_field=None, max_length=None, warmup_steps=0, **kwargs):
            pass

    class ModernSFTTrainer:
        def __init__(self, model=None, args=None, train_dataset=None, processing_class=None):
            pass

    cfg_kw, trn_kw = build_sft_config_and_trainer_kwargs(
        train_cfg={"max_seq_length": 2048, "fp16": True, "bf16": False},
        is_vlm=False,
        out_dir=tmp_path,
        sft_config_cls=ModernSFTConfig,
        trainer_cls=ModernSFTTrainer,
        tokenizer="tok",
    )
    assert cfg_kw["dataset_text_field"] == "text"
    assert cfg_kw["max_length"] == 2048
    assert "warmup_ratio" not in cfg_kw and cfg_kw["warmup_steps"] == 2
    assert trn_kw == {"processing_class": "tok"}

    class LegacyArgs:
        def __init__(self, output_dir, warmup_ratio=0.0, **kwargs):
            pass

    class LegacyTrainer:
        def __init__(self, model=None, args=None, train_dataset=None, tokenizer=None, dataset_text_field=None, max_seq_length=None):
            pass

    cfg_kw2, trn_kw2 = build_sft_config_and_trainer_kwargs(
        train_cfg={"max_seq_length": 1024, "warmup_ratio": 0.05},
        is_vlm=True,
        out_dir=tmp_path,
        sft_config_cls=LegacyArgs,
        trainer_cls=LegacyTrainer,
        tokenizer="tok2",
    )
    assert cfg_kw2["warmup_ratio"] == 0.05 and cfg_kw2["remove_unused_columns"] is False
    assert trn_kw2 == {"tokenizer": "tok2", "dataset_text_field": "text", "max_seq_length": 1024}
