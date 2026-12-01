"""Tests for v2 textbook-style renderer, KB/RAG, hardened verifier, Web AppState, and Vast.ai scripts."""

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.engine.mock import HeuristicFallbackEngine
from baduk_coach.knowledge.textbook_kb import TextbookKnowledgeBase
from baduk_coach.tools.toolkit import BadukToolkit
from baduk_coach.verifier.checker import HallucinationVerifier
from baduk_coach.vision.renderer import BoardRenderer

ROOT = Path(__file__).resolve().parent.parent


def test_textbook_renderer_styles_and_grid(tmp_path: Path):
    sgf_path = ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"
    game = load_sgf(sgf_path)
    board, _ = board_at_move(game, 34)
    renderer = BoardRenderer()

    bounds = renderer.compute_shared_window(board, coords=["Q12", "N14", "R11"], region="auto")
    m1 = renderer.render(
        board=board,
        output_path=tmp_path / "d1.png",
        markers={"A": "Q12", "B": "N14"},
        triangle_markers=["R11"],
        circle_markers=["Q16"],
        fixed_bounds=bounds,
        style="textbook",
        caption="1도",
    )
    m2 = renderer.render(
        board=board,
        output_path=tmp_path / "d2.png",
        overlay="variation",
        variation=["N14", "O14", "pass", "Q12"],
        fixed_bounds=bounds,
        style="textbook",
        caption="2도",
    )
    assert m1["style"] == "textbook" and m1["caption"] == "1도"
    assert m1["bounds_gtp"] == m2["bounds_gtp"]

    grid = renderer.render_diagram_grid([m1["image_path"], m2["image_path"]], tmp_path / "sheet.png", cols=2)
    sheet_p = Path(grid["sheet_image_path"])
    assert sheet_p.exists() and grid["diagram_count"] == 2
    with Image.open(sheet_p) as im:
        assert im.width > m1["width"] and im.height >= m1["height"]


def test_textbook_kb_retrieval_and_jsonl_loading(tmp_path: Path):
    custom_jsonl = tmp_path / "custom_kb.jsonl"
    custom_row = {
        "id": "custom_01",
        "volume": "하",
        "level": "유단",
        "domain": "끝내기",
        "title": "귀 끝내기의 안팎 계산",
        "core_principle": "선수와 역끝내기를 구분해 두 배 가치 차이까지 정확히 세어야 한다.",
        "key_terms": ["안팎 계산법", "역끝내기", "선수"],
        "tags": ["끝내기", "선수", "역끝내기"],
    }
    custom_jsonl.write_text(json.dumps(custom_row, ensure_ascii=False) + "\n", encoding="utf-8")

    kb = TextbookKnowledgeBase(kb_jsonl_path=custom_jsonl)
    res = kb.retrieve(query="끝내기 역끝내기와 선수 구분", domain="끝내기", level="유단", top_k=2)
    assert res[0]["id"] == "custom_01"

    sgf_path = ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"
    board, _ = board_at_move(load_sgf(sgf_path), 34)
    tags = kb.infer_position_tags(board)
    assert isinstance(tags, list) and len(tags) >= 1


def test_hardened_verifier_catches_leaks_and_diagram_errors(tmp_path: Path):
    sgf_path = ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"
    board, _ = board_at_move(load_sgf(sgf_path), 34)
    engine = HeuristicFallbackEngine()
    tk = BadukToolkit(board=board, engine=engine, output_dir=tmp_path, default_visits=25)
    dia = tk.build_textbook_diagrams(focus_move="N14", compare_move="Q12")
    n_dia = dia["diagram_count"]

    verifier = HallucinationVerifier(strict_textbook_format=True)

    # 1. Valid Korean response citing <1도>, <2도>, <3도> plus short Hanja term in parens
    good = (
        "### 핵심 원리\n기풍(棋風)과 모양에 맞게 균형을 잡아야 합니다.\n"
        "<1도> 현재 장면입니다.\n<2도> 대안 변화도입니다.\n<3도> 최선 변화도입니다."
    )
    r_good = verifier.verify(good, board, tk.trace)
    assert r_good.passed, f"Unexpected issues: {r_good.issues}"

    # 2. Raw tag leak
    r_tag = verifier.verify("<tool_response>\n" + good, board, tk.trace)
    assert not r_tag.passed and any(i.code == "raw_tag_leakage" for i in r_tag.issues)

    # 3. Chinese language leak
    r_zh = verifier.verify("这里应该选择直接跳出。\n" + good, board, tk.trace)
    assert not r_zh.passed and any(i.code == "foreign_language_leak" for i in r_zh.issues)

    # 4. Out-of-range diagram citation
    r_bad_num = verifier.verify(good + f"\n<{n_dia + 5}도> 참고.", board, tk.trace)
    assert not r_bad_num.passed and any(i.code == "invalid_diagram_number" for i in r_bad_num.issues)

    # 5. Missing <2도>/<3도> when strict_textbook_format=True
    r_miss = verifier.verify("<1도>만 설명하고 끝냅니다.", board, tk.trace)
    assert not r_miss.passed and any(i.code == "missing_textbook_diagrams" for i in r_miss.issues)


def test_planner_and_webapp_in_process_textbook_flow(tmp_path: Path):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import web_app

    state = web_app.AppState(
        sgf_path=ROOT / "data" / "sample_games" / "pro_commented_sample.sgf",
        move_number=34,
        engine_mode="mock",
        visits=25,
    )
    resp = state.ask(
        {
            "question": "여기서 Q12 대신 N14로 두면 어떻게 달라지나요?",
            "skill_level": "고급",
            "backend": "planner",
        }
    )
    assert resp["verification"]["passed"] is True
    assert resp["skill_level"] == "고급"
    assert len(resp["diagrams"]) >= 3
    assert len(resp["textbook_principles"]) >= 1
    assert "<1도>" in resp["answer"] and "<2도>" in resp["answer"] and "<3도>" in resp["answer"]

    # Also validate strict textbook verifier directly on planner output
    strict_v = HallucinationVerifier(strict_textbook_format=True)
    ver = strict_v.verify(resp["answer"], state.board, state.toolkit.trace)
    assert ver.passed, f"Strict textbook verify failed: {ver.issues}"


def test_vast_scripts_dry_runs_and_kb_dedup(tmp_path: Path):
    # 1. Test KB deduplication helper
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import extract_textbook_vlm

    raw_p = tmp_path / "raw.jsonl"
    kb_p = tmp_path / "kb.jsonl"
    raw_rows = [
        {
            "volume": "하",
            "page": 250,
            "level": "고급",
            "domain": "행마",
            "title": "되 단수로 모양 잡기",
            "core_principle": "빈삼각을 피하고 되단수로 좋은 모양을 만든다.",
            "key_terms": ["되단수", "빈삼각"],
            "diagrams": [{"label": "1도", "summary": "백△ 단수 장면"}],
            "is_exercise": False,
        },
        {
            "volume": "하",
            "page": 251,
            "level": "고급",
            "domain": "행마",
            "title": "되 단수로 모양 잡기",
            "core_principle": "빈삼각을 피하고 되단수로 좋은 모양을 만든다.",
            "key_terms": ["호구"],
            "diagrams": [],
            "is_exercise": False,
        },
    ]
    raw_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_rows), encoding="utf-8")
    n_dedup = extract_textbook_vlm.deduplicate_kb_jsonl(raw_p, kb_p)
    assert n_dedup == 1
    merged = json.loads(kb_p.read_text(encoding="utf-8").strip())
    assert set(merged["key_terms"]) == {"되단수", "빈삼각", "호구"}

    # 2. extract_textbook_vlm.py --dry-run
    proc1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "extract_textbook_vlm.py"),
            "--dry-run",
            "--output",
            str(tmp_path / "raw_dry.jsonl"),
            "--dry-run-render-dir",
            str(tmp_path / "dry_renders"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out1 = json.loads(proc1.stdout)
    assert out1["dry_run"] is True

    # 3. generate_textbook_trajectories.py --dry-run
    proc2 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "generate_textbook_trajectories.py"),
            "--dry-run",
            "--engine",
            "mock",
            "--visits",
            "20",
            "--output-dir",
            str(tmp_path / "gen_tb"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out2 = json.loads(proc2.stdout)
    assert out2["dry_run"] is True and out2["passed_episodes"] >= 1
