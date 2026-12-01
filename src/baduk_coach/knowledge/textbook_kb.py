"""Structured Go Principle Knowledge Base & RAG retriever modeled after 표준기력체계교과서(상/하)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from baduk_coach.coords import gtp_to_rc
from baduk_coach.core.board import GoBoard

TEXTBOOK_DOMAINS = [
    "전반 지식",
    "포석",
    "귀의 접전",
    "행마",
    "중반전",
    "사활",
    "끝내기",
]

SKILL_LEVELS = ["입문", "초급", "중급", "고급", "유단"]

SEED_TEXTBOOK_PRINCIPLES: list[dict[str, Any]] = [
    {
        "id": "seed_01_attach_hane",
        "volume": "상",
        "level": "입문",
        "domain": "귀의 접전",
        "title": "붙임수의 대응법 (느는 나약한 수 vs 젖힘)",
        "core_principle": "상대가 내 돌에 붙여 왔을 때는 무조건 뒤로 늘어 주기보다, 먼저 젖혀서 강하게 응수해야 귀와 변의 이익을 빼앗기지 않는다.",
        "key_terms": ["붙임", "늘기", "젖히기", "강한 응수", "나약한 수", "귀의 실리"],
        "diagram_pattern": "<1도> 상대 붙임 장면 → <2도> 단순히 늘어 굴복해 귀·변을 내주는 실패도 → <3도> 젖혀서 버티고 연결하는 정답도",
        "tags": ["붙임", "젖힘", "늘기", "귀의 접전", "응수", "실리"],
    },
    {
        "id": "seed_02_vital_shape_one_space",
        "volume": "상",
        "level": "초급",
        "domain": "행마",
        "title": "서로 한 칸 되는 급소와 모양의 급소",
        "core_principle": "모양이 대칭이거나 두 세력이 마주 볼 때는 한쪽의 좋은 행마 자리가 상대에게도 좋은 자리이므로, 서로 한 칸 사이가 되는 모양의 급소를 먼저 차지해야 한다.",
        "key_terms": ["모양의 급소", "한 칸 뛰기", "앞서가기 행마", "탄력"],
        "diagram_pattern": "<1도> A와 B 선택 장면 → <2도> 한발 늦거나 뭉치는 나쁜 모양 → <3도> 모양의 급소를 선점해 탄력을 얻는 정답도",
        "tags": ["행마", "급소", "모양", "한 칸", "탄력", "A와 B"],
    },
    {
        "id": "seed_03_seki_principle",
        "volume": "상",
        "level": "중급",
        "domain": "사활",
        "title": "빅(Seki)의 원리와 공배 관계",
        "core_principle": "서로 단수할 수 없는 공배가 남아 양쪽 다 먼저 두면 자충으로 잡히는 형태를 빅이라 하며, 서로 살기 위해 건드리지 않는 것이 올바른 판단이다.",
        "key_terms": ["빅", "자충", "공배", "귀의 특수성"],
        "diagram_pattern": "<1도> 양쪽 미생 대치 → <2도> 한쪽이 먼저 메워 잡히는 실패도 → <3도> 빅으로 공존하는 정리도",
        "tags": ["사활", "빅", "공배", "자충", "눈"],
    },
    {
        "id": "seed_04_33_invasion_duplicate",
        "volume": "하",
        "level": "고급",
        "domain": "포석",
        "title": "화점 3-3 침입과 중복형 피하기",
        "core_principle": "화점은 3-3 침입이라는 약점이 있으므로, 화점 외곽에 아군 돌이 지나치게 가깝게 배치되어 3-3 침입 시 중복된 모양이 되지 않도록 벌림과 세력 간격을 조절해야 한다.",
        "key_terms": ["화점", "3-3 침입", "중복형", "세력", "눈목자 굳힘"],
        "diagram_pattern": "<1도> 화점 주변 배치 장면 → <2도> 3-3 침입 허용 후 중복형이 되는 실패도 → <3도> 균형 잡힌 방향/침입 타이밍",
        "tags": ["포석", "화점", "3-3", "침입", "중복", "세력", "실리"],
    },
    {
        "id": "seed_05_counter_atari_shape",
        "volume": "하",
        "level": "고급",
        "domain": "행마",
        "title": "되단수로 모양 잡기 (빈삼각 피하기)",
        "core_principle": "행마는 가볍고 좋은 모양을 만드는 것이 핵심이며, 단수를 당했을 때 무턱대고 이어 빈삼각·무거운 모양이 될 바에는 되단수나 돌을 버려 좋은 모양(호구 등)을 취해야 한다.",
        "key_terms": ["되단수", "빈삼각", "무거운 모양", "호구", "버림돌"],
        "diagram_pattern": "<1도> 백△ 단수 장면 → <2도> 이어서 빈삼각이 되는 실패도 → <3도> 되단수로 호구 좋은 모양을 만드는 정답도",
        "tags": ["단수", "되단수", "빈삼각", "모양", "행마", "호구", "버림돌"],
    },
    {
        "id": "seed_06_knight_corner_attack",
        "volume": "하",
        "level": "유단",
        "domain": "중반전",
        "title": "소목 날일자굳힘의 공격과 근거 위협",
        "core_principle": "견실해 보이는 소목 날일자굳힘이라도 양쪽에서 다가와 있을 때는 귀의 급소에 침투하여 흑의 실리를 도려내고 근거를 빼앗으며 선수로 공격할 수 있다.",
        "key_terms": ["소목 날일자굳힘", "침투의 급소", "근거 빼앗기", "선수로 살기"],
        "diagram_pattern": "<1도> 양쪽 다가선 형태(◎) → <2도> 평범한 3-3 붙임이 소득 없는 실패도 → <3도> 급소 침투 후 선수로 살고 공격하는 정답도 → <4도> 상대 다른 막음 분기",
        "tags": ["소목", "날일자굳힘", "침투", "근거", "공격", "중반전", "선수"],
    },
    {
        "id": "seed_07_ko_threats_retreat",
        "volume": "하",
        "level": "고급",
        "domain": "중반전",
        "title": "팻감을 센 후 패를 하라 (팻감 부족 시 정수)",
        "core_principle": "패를 걸기 전에 반드시 쌍방의 팻감을 먼저 세어 보아야 하며, 팻감이 부족하다고 판단되면 무리하게 패를 걸어 큰 피해를 입기보다 한발 물러서서 지켜두는 것이 정수다.",
        "key_terms": ["패", "팻감", "물러서는 정수", "손해 팻감"],
        "diagram_pattern": "<1도> 양쪽 팻감(A/B) 확인 → <2도> 팻감 부족으로 무너지는 실패도 → <3도> 패를 피하고 지켜두는 정수",
        "tags": ["패", "팻감", "수상전", "중반전", "정수"],
    },
    {
        "id": "seed_08_ladder_breaker_strategy",
        "volume": "하",
        "level": "고급",
        "domain": "중반전",
        "title": "축머리 이용 전법",
        "core_principle": "축으로 잡힌 돌이 있더라도 축머리를 이용해 상대 약점을 찌르거나 주변에 유리한 보강을 얻어내는 등, 어차피 죽은 돌의 여력을 최대한 활용해야 한다.",
        "key_terms": ["축", "축머리", "축몰이", "돌의 활용"],
        "diagram_pattern": "<1도> 축 관계 확인 → <2도> 축머리 무시 손실 → <3도> 축머리를 활용한 타개/이득도",
        "tags": ["축", "축머리", "단수", "중반전", "타개"],
    },
    {
        "id": "seed_09_weak_group_base_vs_escape",
        "volume": "상",
        "level": "중급",
        "domain": "중반전",
        "title": "미생마의 근거 확보와 중앙 탈출",
        "core_principle": "눈이 없는 미생마는 변에서 한 칸·날일자 등으로 두 집 근거를 마련할 수 있는지 먼저 살피고, 근거가 막혔을 때는 무겁게 뭉치지 말고 한 칸 뛰기나 눈목자로 가볍게 중앙으로 탈출해야 한다.",
        "key_terms": ["미생", "완생", "근거 확보", "중앙 탈출", "양곤마 회피"],
        "diagram_pattern": "<1도> 미생마 현황 → <2도> 상대가 먼저 급소를 찔러 근거가 사라지는 실패도 → <3도> 아군이 먼저 근거 확보/탈출하는 정답도",
        "tags": ["미생", "완생", "근거", "탈출", "타개", "활로", "사활"],
    },
    {
        "id": "seed_10_double_floating_groups",
        "volume": "상",
        "level": "중급",
        "domain": "중반전",
        "title": "양곤마(두 미생마)의 위험과 수습 우선순위",
        "core_principle": "내 돌 두 곳이 동시에 미생(양곤마)이 되면 한쪽을 살리는 사이 다른 쪽이 크게 공격당하므로, 싸움 전 두 그룹을 연결하거나 한쪽을 먼저 안정시켜 양곤마를 피해야 한다.",
        "key_terms": ["양곤마", "연결", "안정", "공격과 타개"],
        "diagram_pattern": "<1도> 두 미생마 대치 → <2도> 섣불리 갈라져 양곤마가 되는 실패도 → <3도> 연결·안정 우선 정답도",
        "tags": ["미생", "곤마", "연결", "타개", "공격", "중반전"],
    },
    {
        "id": "seed_11_territory_vs_influence",
        "volume": "상",
        "level": "중급",
        "domain": "포석",
        "title": "실리와 세력의 균형 및 방향 선택",
        "core_principle": "귀나 변의 확정 실리를 취할지 중앙을 향한 두터운 세력을 쌓을지는 주변 배석의 발전성과 상대 진영 견제 여부에 따라 결정하며, 세력을 얻었을 때는 삭감과 공격으로 활용해야 한다.",
        "key_terms": ["실리", "세력", "두터움", "방향", "대세점"],
        "diagram_pattern": "<1도> A(실리) vs B(세력) 비교 → <2도> 주변 배석과 어긋난 방향 선택 → <3도> 판 전체와 조화되는 균형도",
        "tags": ["포석", "실리", "세력", "두터움", "비교", "방향"],
    },
    {
        "id": "seed_12_endgame_sente_gote_value",
        "volume": "하",
        "level": "유단",
        "domain": "끝내기",
        "title": "끝내기의 선수·후수 구분과 안팎 계산법",
        "core_principle": "끝내기에서는 눈앞의 집 크기뿐 아니라 선수(방어가 필수인 곳)인지 역끝내기(상대 선수를 막는 곳)인지를 구분하여, 선수를 먼저 행사한 뒤 큰 후수 자리를 두어야 한다.",
        "key_terms": ["끝내기", "선수", "역끝내기", "후수", "안팎 계산법", "반반 권리"],
        "diagram_pattern": "<1도> 남은 큰 끝내기(A/B) → <2도> 후수부터 두어 선수를 뺏기는 실패도 → <3도> 선수 권리를 먼저 챙기는 정답도",
        "tags": ["끝내기", "선수", "후수", "테누키", "손 빼", "집 계산"],
    },
    {
        "id": "seed_13_thickness_no_overlap",
        "volume": "하",
        "level": "고급",
        "domain": "포석",
        "title": "두터움의 활용 (두터움 근처에 집 짓지 마라)",
        "core_principle": "내 두터운 세력 근처에 좁게 벌리거나 집을 지으면 가치가 반감된다. 두터움은 멀리 크게 벌리거나 상대 돌을 공격·압박하는 데 써야 제 힘을 발휘한다.",
        "key_terms": ["두터움", "멀리 벌리기", "공격하며 집 짓기", "중복 회피"],
        "diagram_pattern": "<1도> 두터움 존재 국면 → <2도> 좁은 벌림/중복 실패도 → <3도> 세력을 살린 큰 착점",
        "tags": ["두터움", "세력", "포석", "중복", "공격", "벌림"],
    },
    {
        "id": "seed_14_capturing_race_atari",
        "volume": "하",
        "level": "고급",
        "domain": "사활",
        "title": "수상전 맥과 유가무가 (먹여치기·자충 유도)",
        "core_principle": "수상전에서는 내 활로를 늘리고 상대 활로를 바깥부터 조이며, 안쪽 자충·먹여치기·마늘모 등의 맥을 이용해 수순 차이(유가무가)를 만드는 것이 핵심이다.",
        "key_terms": ["수상전", "유가무가", "먹여치기", "자충", "바깥수 메우기"],
        "diagram_pattern": "<1도> 수상전 대치 → <2도> 성급하게 안쪽부터 메우는 실패도 → <3도> 맥으로 수를 줄이는 정답도",
        "tags": ["수상전", "활로", "단수", "자충", "사활", "먹여치기"],
    },
    {
        "id": "seed_15_sacrifice_aji",
        "volume": "하",
        "level": "유단",
        "domain": "중반전",
        "title": "돌의 체면과 사석전법 (타개의 유연함)",
        "core_principle": "이미 역할이 끝났거나 무거워진 한두 점의 체면을 살리려 무리하게 도망치면 전체가 위험해진다. 상황에 따라 사석으로 버리고 선수나 외세를 얻는 것이 대국적인 안목이다.",
        "key_terms": ["사석전법", "돌의 체면", "가벼운 타개", "대세관"],
        "diagram_pattern": "<1도> 붙임·차단 장면 → <2도> 한두 점에 집착해 무거워지는 실패도 → <3도> 가볍게 버리고 전선을 전환하는 정답도",
        "tags": ["사석", "타개", "돌의 체면", "전반 지식", "중반전", "버림돌"],
    },
    {
        "id": "seed_16_splitting_extension",
        "volume": "상",
        "level": "초급",
        "domain": "포석",
        "title": "갈라치기와 이립삼전 (큰 곳 선택)",
        "core_principle": "상대가 큰 진영을 형성하려 할 때는 세 칸 이상 벌려진 중심에 갈라쳐 양쪽 발전을 견제하며, 내 돌이 약할 때는 '둘이면 세 칸' 이립삼전 간격으로 근거를 확보한다.",
        "key_terms": ["갈라치기", "이립삼전", "큰 곳", "근거"],
        "diagram_pattern": "<1도> 변의 진영(A/B) → <2도> 한쪽 진영 허용 실패도 → <3도> 갈라치기로 균형을 잡는 정답도",
        "tags": ["갈라치기", "이립삼전", "포석", "근거", "큰 곳", "벌림"],
    },
]


def _tokenize_ko(text: str) -> set[str]:
    tokens = re.findall(r"[가-힣A-Za-z0-9\-]+", (text or "").lower())
    out: set[str] = set()
    for t in tokens:
        if len(t) >= 2:
            out.add(t)
        # Also include 2-char prefixes/stems for Korean particle tolerance (e.g., 미생이야 -> 미생)
        if re.match(r"^[가-힣]{3,}$", t):
            out.add(t[:2])
            out.add(t[:3])
    return out


class TextbookKnowledgeBase:
    """In-memory & JSONL-backed Go pedagogy Knowledge Base aligned with 표준기력체계교과서(상/하)."""

    def __init__(self, kb_jsonl_path: str | Path | None = None) -> None:
        self.entries: list[dict[str, Any]] = [dict(e) for e in SEED_TEXTBOOK_PRINCIPLES]
        default_jsonl = Path(__file__).resolve().parents[3] / "data" / "textbook_kb" / "textbook_principles.jsonl"
        target_path = Path(kb_jsonl_path) if kb_jsonl_path else default_jsonl
        self.loaded_jsonl_path: str | None = None

        if target_path.exists():
            self.load_jsonl(target_path)

    def load_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        loaded: list[dict[str, Any]] = []
        for idx, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            ln = line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not obj.get("title") or not obj.get("core_principle"):
                continue
            loaded.append(
                {
                    "id": obj.get("id", f"kb_{idx:04d}"),
                    "volume": obj.get("volume", "상/하"),
                    "level": obj.get("level", "중급"),
                    "domain": obj.get("domain", "전반 지식"),
                    "title": str(obj["title"]),
                    "core_principle": str(obj["core_principle"]),
                    "key_terms": list(obj.get("key_terms") or []),
                    "diagram_pattern": str(obj.get("diagram_pattern") or ""),
                    "tags": list(obj.get("tags") or obj.get("key_terms") or []),
                }
            )
        if loaded:
            seen_titles = {e["title"] for e in loaded}
            merged = loaded + [e for e in self.entries if e["title"] not in seen_titles]
            self.entries = merged
            self.loaded_jsonl_path = str(p)
        return len(loaded)

    def infer_position_tags(
        self, board: GoBoard, analysis_facts: dict[str, Any] | None = None
    ) -> list[str]:
        """Infer Korean textbook domain/concept tags from current board geometry and Layer 1/2 facts."""
        tags: list[str] = []
        alerts = board.get_tactical_alerts()
        if alerts.get("groups_in_atari"):
            tags.extend(["단수", "되단수", "모양", "활로", "수상전"])
        if alerts.get("working_ladders"):
            tags.extend(["축", "축머리", "단수"])
        if board.ko_point is not None:
            tags.extend(["패", "팻감"])

        if analysis_facts:
            wgs = analysis_facts.get("weak_groups") or []
            if wgs:
                tags.extend(["미생", "근거", "타개", "공격"])
            if len(wgs) >= 2:
                tags.append("양곤마")

        # Stage of game heuristic based on stone count
        stone_count = sum(
            1 for r in range(board.size) for c in range(board.size) if board.grid[r][c] != 0
        )
        if stone_count < 40:
            tags.extend(["포석", "귀의 접전", "실리", "세력"])
        elif stone_count < 160:
            tags.extend(["중반전", "행마", "근거"])
        else:
            tags.extend(["끝내기", "선수", "후수"])

        # Inspect last move region / corner geometry
        if board.move_history:
            last_gtp = board.move_history[-1][1]
            rc = gtp_to_rc(last_gtp, board.size)
            if rc is not None:
                r, c = rc
                dr = min(r, board.size - 1 - r)
                dc = min(c, board.size - 1 - c)
                if dr <= 5 and dc <= 5:
                    tags.extend(["귀의 접전", "화점", "소목", "3-3", "붙임"])

        # Deduplicate preserving order
        seen: set[str] = set()
        uniq: list[str] = []
        for t in tags:
            if t not in seen:
                seen.add(t)
                uniq.append(t)
        return uniq

    def retrieve(
        self,
        query: str,
        domain: str | None = None,
        level: str | None = None,
        position_tags: list[str] | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Rank and retrieve top-k textbook principles matching the user query and position tags."""
        q_tokens = _tokenize_ko(query)
        tag_tokens = _tokenize_ko(" ".join(position_tags or []))
        all_q = q_tokens | tag_tokens

        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in self.entries:
            score = 0.0
            entry_text = " ".join(
                [
                    entry["title"],
                    entry["core_principle"],
                    " ".join(entry.get("key_terms", [])),
                    " ".join(entry.get("tags", [])),
                    entry["domain"],
                ]
            )
            e_tokens = _tokenize_ko(entry_text)
            title_tokens = _tokenize_ko(entry["title"] + " " + " ".join(entry.get("tags", [])))

            overlap_q = q_tokens & e_tokens
            overlap_title = q_tokens & title_tokens
            overlap_pos = tag_tokens & e_tokens

            score += len(overlap_q) * 1.5
            score += len(overlap_title) * 2.5
            score += len(overlap_pos) * 1.1

            # Explicit keyword boost
            ql = (query or "").lower()
            for kw in entry.get("key_terms", []) + entry.get("tags", []):
                if kw.lower() in ql:
                    score += 3.0

            if domain and entry["domain"] == domain:
                score += 2.5
            if level and entry["level"] == level:
                score += 1.5

            # Small tie-breaker when no tokens overlap
            if score == 0.0 and entry["domain"] in ("행마", "중반전", "포석"):
                score = 0.1

            scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[dict[str, Any]] = []
        for sc, ent in scored[: max(1, int(top_k))]:
            out.append({**ent, "relevance_score": round(sc, 2)})
        return out
