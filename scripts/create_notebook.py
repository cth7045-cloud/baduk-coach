"""Generate and validate notebooks/baduk_coach_colab_t4.ipynb."""

from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent


def build_notebook() -> Path:
    cells = [
        new_markdown_cell(
            """# baduk-coach: Colab T4 (16GB VRAM) Verification & QLoRA Pipeline

이 노트북은 **Google Colab T4 (16GB VRAM)** 환경에서 다음 1단계 파이프라인을 순서대로 검증합니다:
1. **GitHub 리포지토리 클론 & 의존성 설치** (`baduk-coach`)
2. **KataGo CUDA v1.18.2 + FP16 설정** (`Turing sm_75` 텐서코어 어텐션 가속, AppImage 환경 시 `--appimage-extract` 자동 대응)
3. **7개 능동 검증 도구 라이브 테스트 & 크롭 판면/Ownership 히트맵 시각화**
4. **멀티턴 Tool-Calling 바둑 QA 에이전트 + 환각 검증기(`HallucinationVerifier`) 검증** (`Qwen2.5-7B-Instruct` / `Qwen2.5-VL-7B-Instruct` 4-bit NF4 또는 Planner/API)
5. **실제 SGF 해설(`C[...]`) + Tool-Calling 추론 궤적 데이터셋 수집**
6. **KataGo VRAM 해제 후 T4 4-bit NF4 QLoRA (`fp16=True, bf16=False`) 소규모 파인튜닝 스모크 테스트 & LoRA 리로드**
7. **2단계 Vast.ai (RTX 4090 / A100 `bf16` + Verifier DPO/GRPO) 스케일업 핸드오프**
"""
        ),
        new_code_cell(
            """# [Cell 1] GPU 확인, GitHub 클론 및 패키지 설치
import os, subprocess, sys

!nvidia-smi

REPO_URL = "https://github.com/cth7045-cloud/baduk-coach.git"
# 비공개 리포 또는 토큰 사용 시: os.environ["GITHUB_TOKEN"] = "..."
token = os.environ.get("GITHUB_TOKEN", "").strip()
if token:
    REPO_URL = f"https://{token}@github.com/cth7045-cloud/baduk-coach.git"

if not os.path.exists("/content/baduk-coach"):
    !git clone {REPO_URL} /content/baduk-coach
%cd /content/baduk-coach
!git pull --ff-only || true

!pip install -q -r requirements.txt
!pip install -q -e . --no-deps
!pip install -q "transformers>=4.46.0" "peft>=0.13.0" "bitsandbytes>=0.44.0" "trl>=0.12.0" "accelerate>=0.34.0" "datasets>=3.0.0" "qwen-vl-utils>=0.0.8"
"""
        ),
        new_code_cell(
            """# [Cell 2] KataGo CUDA v1.18.2 + FP16 + b10c512 신경망 설치 (AppImage 시 --appimage-extract 자동 처리)
!apt-get -qq update && (apt-get -qq install -y libzip4 || apt-get -qq install -y libzip5 || true)
!python scripts/setup_katago.py --preset colab-t4
"""
        ),
        new_code_cell(
            """# [Cell 3] 7개 능동 검증 도구 라이브 테스트 + 크롭 바둑판/Ownership 히트맵 시각화
import json
from IPython.display import Image, display
from baduk_coach.core.sgf import board_at_move, load_sgf
from baduk_coach.tools.toolkit import BadukToolkit
from scripts._engine_loader import load_engine

game = load_sgf("data/sample_games/pro_commented_sample.sgf")
board, meta = board_at_move(game, 34)
engine = load_engine("katago")
tk = BadukToolkit(board=board, engine=engine, output_dir="renders/colab_test", default_visits=100)

print("1. analyze_position ->", json.dumps(tk.analyze_position(top_k=3)["top_moves"], ensure_ascii=False))
print("2. compare_moves(Q12, N14) ->", json.dumps(tk.compare_moves("Q12", "N14")["score_diff_a_minus_b"], ensure_ascii=False))
print("3. simulate_sequence([Q12, O13]) ->", json.dumps(tk.simulate_sequence(["Q12", "O13"])["evaluation"], ensure_ascii=False))
print("4. check_group_vitality(R11) ->", json.dumps(tk.check_group_vitality("R11")["verdict"], ensure_ascii=False))
print("5. probe_tenuki() ->", json.dumps(tk.probe_tenuki()["urgency"], ensure_ascii=False))
print("6. solve_local_region('M12:T19') ->", json.dumps(tk.solve_local_region("M12:T19")["local_top_moves"][:2], ensure_ascii=False))
img_meta = tk.render_board_image(overlay="all", region="auto", variation=["Q12", "O13"])
print("7. render_board_image ->", img_meta["image_path"])
display(Image(filename=img_meta["image_path"]))
"""
        ),
        new_code_cell(
            """# [Cell 4] 인터랙티브 멀티턴 Tool-Calling QA 에이전트 + 환각 검증기 테스트
# MODE 선택:
#   "planner" : API 키/모델 다운로드 없이 즉시 7도구 멀티턴 추론 검증
#   "hf_text" : Qwen/Qwen2.5-7B-Instruct (4-bit NF4)
#   "hf_vlm"  : Qwen/Qwen2.5-VL-7B-Instruct (4-bit NF4 + 크롭 이미지 입력)
MODE = "planner"

from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend, LocalHFQwenBackend

if MODE == "hf_text":
    backend = LocalHFQwenBackend("Qwen/Qwen2.5-7B-Instruct", load_in_4bit=True, is_vlm=False)
elif MODE == "hf_vlm":
    backend = LocalHFQwenBackend("Qwen/Qwen2.5-VL-7B-Instruct", load_in_4bit=True, is_vlm=True)
else:
    backend = DeterministicToolPlannerBackend()

agent = BadukCoachAgent(board=board, toolkit=tk, backend=backend)

for q in [
    "우변 R11 백 돌 그룹 지금 미생이야? 근거를 만들어야 해, 중앙으로 뛰어야 해?",
    "그럼 여기서 흑이 Q12 대신 N14로 두면 실리와 세력 차이가 어떻게 돼?",
]:
    turn = agent.ask(q)
    print(f"\\n[질문] {q}")
    print(f"[도구 호출] {[c['name'] for c in turn.tool_calls]}")
    print(f"[검증기] passed={turn.verification.passed}, score={turn.verification.total_score}")
    print(turn.answer)
"""
        ),
        new_code_cell(
            """# [Cell 5] 실제 SGF 해설(C[...]) + 검증 통과 멀티턴 추론 궤적 데이터셋 수집
# 주의: GPU QLoRA 학습을 위해 먼저 위에서 연 엔진 핸들을 닫고 다시 빌드 스크립트를 실행합니다.
try:
    engine.close()
except Exception:
    pass

!python scripts/build_dataset.py --sgf-dir data/sample_games --output-dir data/generated --engine katago --visits 80
!wc -l data/generated/*.jsonl
"""
        ),
        new_code_cell(
            """# [Cell 6] KataGo VRAM 완전 해제 후 T4 4-bit NF4 QLoRA (fp16=True, bf16=False) 파인튜닝 스모크 테스트
import gc, torch
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 1) 설정 및 데이터셋 드라이런 검증
!python -m baduk_coach.training.sft_qlora --config configs/train_colab_t4.yaml --dry-run

# 2) 실제 T4 4-bit NF4 QLoRA 소규모 스모크 테스트 (5 steps)
# Qwen2.5-VL-7B-Instruct 테스트 시: --model Qwen/Qwen2.5-VL-7B-Instruct 추가
!python -m baduk_coach.training.sft_qlora --config configs/train_colab_t4.yaml --max-steps 5
"""
        ),
        new_code_cell(
            """# [Cell 7] LoRA 어댑터 로드 확인 & 2단계 Vast.ai (RTX 4090 / A100) 스케일업 안내
import os
ckpt_dir = "checkpoints/baduk-coach-t4-qlora"
if os.path.exists(ckpt_dir):
    print("Saved checkpoint files:", os.listdir(ckpt_dir))

print(\"\"\"
=== Stage 2: Vast.ai (RTX 4090 / A100) 스케일업 명령어 ===
1. KataGo 고방문수 모델 설치:
   python scripts/setup_katago.py --preset vast-4090
2. 대량 SGF 기보로 추론 궤적 데이터셋 구축:
   python scripts/build_dataset.py --sgf-dir data/raw --output-dir data/generated --engine katago --visits 400
3. Qwen2.5-14B / Qwen2.5-VL bf16 SFT 학습:
   python -m baduk_coach.training.sft_qlora --config configs/train_vast_4090_a100.yaml --profile rtx4090_24gb
4. HallucinationVerifier 기반 RL (DPO / GRPO):
   python -m baduk_coach.training.rl_verifier --config configs/train_vast_4090_a100.yaml --mode dpo --sft-adapter checkpoints/baduk-coach-4090
\"\"\")
"""
        ),
    ]

    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
    )
    nbformat.validate(nb)
    out_path = ROOT / "notebooks" / "baduk_coach_colab_t4.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    return out_path


if __name__ == "__main__":
    p = build_notebook()
    print(f"Generated and validated: {p}")
