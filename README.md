# baduk-coach — 대화형 뉴로-심볼릭 바둑 이해 AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cth7045-cloud/baduk-coach/blob/main/notebooks/baduk_coach_colab_t4.ipynb)

바둑 국면(SGF 또는 현재 판면)에 대해 자유 질문·꼬리 질문을 던지면, **정확한 바둑 규칙/수읽기(Layer 1)** + **KataGo Analysis Engine(Layer 2)** + **7개 능동 검증 도구 & 부분 크롭 시각화(VLM)** 를 연쇄 호출하여 환각 없이 원리(미생, 근거, 타개, 공격하며 집 짓기, 맛/아지, 두터움, 방향, 사활, 선수/후수)를 설명하는 **대화형 뉴로-심볼릭 바둑 코치 AI**입니다.

---

## 1. 아키텍처 (고정 템플릿 ❌ → 능동 추론 + 시각 이해 + 검증기 ⭕)

1. **Layer 1 (`baduk_coach.core`) — 심볼릭 바둑 엔진 & SGF 파서**
   - 9×9 / 13×13 / 19×19 착수 합법성, 따냄, 패(Ko), 포지셔널 슈퍼패(Zobrist), 자충수 금지
   - 정확한 그룹·활로·진안(True Eye) vs 옥집(False Eye) 판정, 재귀 축(Shicho) 리더, 수상전 감지
   - SGF 기보 트리 및 프로/강사 해설(`C[...]`) 추출
2. **Layer 2 (`baduk_coach.engine`) — KataGo Analysis Engine & 뉴로-심볼릭 특징**
   - `reportAnalysisWinratesAs = BLACK` 일관성 보장 및 19×19 `ownership` 행렬 1:1 매핑
   - Linux AppImage FUSE 미지원(Colab/Docker) 환경 `--appimage-extract` 자동 대응
   - 9구역(귀·변·중앙) 실리/세력 집계 및 미생마 정밀 진단(`assess_weak_groups`)
3. **7개 능동 검증 도구 (`baduk_coach.tools`) & 멀티모달 비전 (`baduk_coach.vision`)**
   - `analyze_position()` : 승률·집 차이·추천 후보수·미생마 목록·전술 경보
   - `compare_moves(move_a, move_b)` : 반사실적 비교(집/승률 차, 9구역 Ownership 실리·세력 트레이드, 응징 변화도)
   - `simulate_sequence(moves)` : 임의 가상 수순의 규칙/활로/단수/축/형세 변화 검증
   - `check_group_vitality(stone)` : 특정 돌 그룹의 눈·활로·Ownership 및 아군 보강 vs 상대 선공 생존 변동 확인
   - `probe_tenuki()` : 손 빼기(테누키) 시 기대 손실 및 응징 수순, 선수/후수 판정
   - `solve_local_region(bounds)` : KataGo `allowMoves`로 빈 귀 손빼기를 막고 국지 수읽기 수행
   - `render_board_image(overlay, region, variation, markers)` : 부분 크롭 + Ownership 히트맵 + 미생 링 + 변화도 번호 PNG 생성 (`Qwen2.5-VL` 입력 연동)
4. **환각 검증기 (`baduk_coach.verifier.HallucinationVerifier`)**
   - 답변 속 좌표(`I`열/범위 외), 돌 유무/색상, 착수 합법성, 활로/완생 주장, 흑/백 승률·집 차이 부호를 Layer 1+2 도구 팩트와 대조 검증
   - SFT 통과 데이터 선별 및 DPO / GRPO 보상 함수(`compute_reward`)로 직결

---

## 2. 로컬 빠른 시작 (Windows / Linux CPU)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# 1) KataGo EigenAVX2 + 경량 신경망(36.5MB) 설치 (bin/, models/는 .gitignore 제외)
python scripts/setup_katago.py --preset local-cpu

# 2) 실제 KataGo 기반 7도구 통합 QA 데모 실행
python scripts/demo_qa.py --engine katago --visits 50

# 3) 인터랙티브 대화형 CLI 실행
python scripts/interactive_cli.py --engine katago --backend planner
```

---

## 3. 단계별 GPU 파이프라인

### 1단계: Google Colab T4 (16GB VRAM)
- 노트북 [`notebooks/baduk_coach_colab_t4.ipynb`](notebooks/baduk_coach_colab_t4.ipynb) 실행
- KataGo v1.18.2 CUDA (`sm_75` T4 텐서코어 가속 + `cudaUseFP16 = true`) 검증
- `configs/train_colab_t4.yaml`로 `Qwen2.5-7B-Instruct` 또는 `Qwen2.5-VL-7B-Instruct` 4-bit NF4 QLoRA (**`fp16=True, bf16=False`**) 검증

### 2단계: Vast.ai (RTX 4090 / A100) 스케일업
```bash
python scripts/setup_katago.py --preset vast-4090
python scripts/build_dataset.py --sgf-dir data/raw --output-dir data/generated --engine katago --visits 400
python -m baduk_coach.training.sft_qlora --config configs/train_vast_4090_a100.yaml --profile rtx4090_24gb
python -m baduk_coach.training.rl_verifier --config configs/train_vast_4090_a100.yaml --mode dpo --sft-adapter checkpoints/baduk-coach-4090
```
