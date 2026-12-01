"""Infinite, symbolically verified Stage 1 (30급 → 20급) Go curriculum problem generator."""

from __future__ import annotations

import random
from typing import Any

from baduk_coach.board_lm.features import board_to_dict
from baduk_coach.coords import gtp_to_rc, rc_to_gtp
from baduk_coach.core.board import GoBoard, opponent_of
from baduk_coach.curriculum.concepts import (
    find_capture_and_escape_moves,
    find_connecting_and_cutting_moves,
    find_double_atari_moves,
    find_snapback_moves,
    move_creates_empty_triangle,
    move_forms_tigers_mouth,
)

STAGE1_SKILLS = [
    ("S1_LIBERTY", "30급", "활로 수 세기"),
    ("S1_CAPTURE_ESCAPE", "29급", "단수·따내기·탈출"),
    ("S1_LEGALITY_KO", "28급", "착수금지·따냄·패 판단"),
    ("S1_CONNECT_CUT", "27급", "연결과 끊기"),
    ("S1_DOUBLE_ATARI", "25급", "양단수"),
    ("S1_SHAPE_CHOICE", "24급", "빈삼각 피하기 vs 호구"),
    ("S1_LADDER", "23급", "축 성립·불성립"),
    ("S1_EYES_SNAPBACK", "21~20급", "두 집 완생·옥집·환격"),
]


def _transform_rc(r: int, c: int, size: int, sym: int) -> tuple[int, int]:
    """Apply one of 8 D4 dihedral symmetries on a size x size grid."""
    if sym & 1:
        r, c = c, r
    if sym & 2:
        r = size - 1 - r
    if sym & 4:
        c = size - 1 - c
    return r, c


def _map_patch_coords(
    patch_stones: list[tuple[str, int, int]],
    patch_h: int,
    patch_w: int,
    board_size: int,
    rng: random.Random,
    edge_anchored: bool = False,
    extra_points: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[str, int, int]], dict[tuple[int, int], tuple[int, int]]]:
    """Map local (color, dr, dc) points onto board_size with D4 symmetry and translation."""
    swap_bw = rng.random() < 0.5

    def _swap(col: str) -> str:
        if not swap_bw:
            return col
        return "W" if col == "B" else "B"

    if edge_anchored:
        # Edge r=0 stays on an edge (one of 4 edges, with optional flip along edge)
        edge = rng.randrange(4)
        flip_along = rng.random() < 0.5
        max_shift = max(0, board_size - patch_w)
        shift = rng.randint(0, max_shift)
        mapping: dict[tuple[int, int], tuple[int, int]] = {}
        out: list[tuple[str, int, int]] = []

        def _map_edge_pt(dr: int, dc: int) -> tuple[int, int]:
            lc = (patch_w - 1 - dc) if flip_along else dc
            lc_s = lc + shift
            if edge == 0:
                return dr, lc_s
            if edge == 1:
                return board_size - 1 - dr, lc_s
            if edge == 2:
                return lc_s, dr
            return lc_s, board_size - 1 - dr

        for col, dr, dc in patch_stones:
            br, bc = _map_edge_pt(dr, dc)
            mapping[(dr, dc)] = (br, bc)
            out.append((_swap(col), br, bc))
        for dr, dc in extra_points or []:
            mapping[(dr, dc)] = _map_edge_pt(dr, dc)
        return out, mapping

    sym = rng.randrange(8)
    box = max(patch_h, patch_w)
    t_pts = [_transform_rc(dr, dc, box, sym) for _, dr, dc in patch_stones]
    t_extra = [_transform_rc(dr, dc, box, sym) for dr, dc in (extra_points or [])]
    all_t = t_pts + t_extra
    min_r = min(p[0] for p in all_t)
    max_r = max(p[0] for p in all_t)
    min_c = min(p[1] for p in all_t)
    max_c = max(p[1] for p in all_t)
    span_r = max_r - min_r + 1
    span_c = max_c - min_c + 1
    off_r = rng.randint(0, max(0, board_size - span_r)) - min_r
    off_c = rng.randint(0, max(0, board_size - span_c)) - min_c

    mapping = {}
    out = []
    for (col, dr, dc), (tr, tc) in zip(patch_stones, t_pts):
        br, bc = tr + off_r, tc + off_c
        mapping[(dr, dc)] = (br, bc)
        out.append((_swap(col), br, bc))
    for (dr, dc), (tr, tc) in zip(extra_points or [], t_extra):
        mapping[(dr, dc)] = (tr + off_r, tc + off_c)
    return out, mapping


def _add_safe_distractors(
    board: GoBoard,
    rng: random.Random,
    protected_rcs: set[tuple[int, int]],
    count_range: tuple[int, int] = (0, 4),
) -> None:
    """Place isolated far-away stones (>=3 Manhattan away from tactical area) for visual diversity."""
    lo, hi = count_range
    target_n = rng.randint(lo, hi)
    n = board.size
    candidates = []
    for r in range(n):
        for c in range(n):
            if board.grid[r][c] != 0:
                continue
            if any(abs(r - pr) + abs(c - pc) <= 3 for pr, pc in protected_rcs):
                continue
            candidates.append((r, c))
    rng.shuffle(candidates)
    placed = 0
    for r, c in candidates:
        if placed >= target_n:
            break
        # Avoid touching previously placed distractors directly
        if any(board.grid[nr][nc] != 0 for nr, nc in board._neighbors(r, c)):
            continue
        col = "B" if rng.random() < 0.5 else "W"
        board.add_initial_stone(col, rc_to_gtp(r, c, n))
        placed += 1


def _make_record(
    skill_id: str,
    rank: str,
    board: GoBoard,
    question: str,
    explanation: str,
    answer_tag: str,
    ground_truth: Any,
    valid_alternatives: list[str] | None = None,
    marker_a: str | None = None,
    marker_b: str | None = None,
    target_move: str | None = None,
) -> dict[str, Any]:
    return {
        "skill_id": skill_id,
        "rank": rank,
        "board_size": board.size,
        "board": board_to_dict(board),
        "marker_a": marker_a,
        "marker_b": marker_b,
        "target_move": target_move,
        "question": question,
        "answer_text": f"{explanation}\n<answer>{answer_tag}</answer>",
        "ground_truth": ground_truth,
        "valid_alternatives": valid_alternatives or [],
    }


def _gen_liberty(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(30):
        board = GoBoard(size=size, to_play="B" if rng.random() < 0.5 else "W")
        c_str = board.to_play
        opp = opponent_of(c_str)
        sr, sc = rng.randrange(size), rng.randrange(size)
        chain: list[tuple[int, int]] = [(sr, sc)]
        target_len = rng.randint(1, 5)
        for _ in range(target_len * 3):
            if len(chain) >= target_len:
                break
            br, bc = rng.choice(chain)
            nbrs = board._neighbors(br, bc)
            nr, nc = rng.choice(nbrs)
            if (nr, nc) not in chain:
                chain.append((nr, nc))
        for r, c in chain:
            board.add_initial_stone(c_str, rc_to_gtp(r, c, size))

        anchor = rc_to_gtp(chain[0][0], chain[0][1], size)
        grp = board.get_group(anchor)
        if grp is None:
            continue

        # Optionally block 1..3 liberties with enemy stones while leaving >=1 liberty
        if len(grp.liberties) >= 2 and rng.random() < 0.7:
            libs = list(grp.liberties)
            rng.shuffle(libs)
            max_block = min(3, len(libs) - 1)
            n_block = rng.randint(1, max_block)
            for br, bc in libs[:n_block]:
                cand_gtp = rc_to_gtp(br, bc, size)
                sim = board.clone()
                if sim.play(opp, cand_gtp, allow_out_of_turn=True).legal:
                    board.add_initial_stone(opp, cand_gtp)

        grp = board.get_group(anchor)
        if grp is None or len(grp.liberties) < 1:
            continue
        _add_safe_distractors(board, rng, set(chain) | set(grp.liberties), (0, 3))
        grp = board.get_group(anchor)
        if grp is None or len(grp.liberties) < 1:
            continue

        c_ko = "흑" if c_str == "B" else "백"
        nlibs = len(grp.liberties)
        libs_str = ", ".join(grp.gtp_liberties)
        q_templates = [
            f"`{anchor}`에 있는 {c_ko}돌 그룹({len(grp.stones)}점)의 활로는 모두 몇 개입니까?",
            f"현재 판면에서 `{anchor}` {c_ko}돌의 남은 활로 수와 활로 좌표를 알려주세요.",
        ]
        expl = f"`{anchor}` {c_ko}돌 그룹({len(grp.stones)}점)과 상하좌우로 인접한 빈 점은 {libs_str}으로 총 **{nlibs}개**입니다."
        return _make_record(
            skill_id="S1_LIBERTY",
            rank="30급",
            board=board,
            question=rng.choice(q_templates),
            explanation=expl,
            answer_tag=str(nlibs),
            ground_truth={"liberty_count": nlibs, "liberties": grp.gtp_liberties, "anchor": anchor},
        )
    raise RuntimeError("Failed to generate S1_LIBERTY sample")


def _gen_capture_escape(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        mode = rng.choice(["capture", "escape_extend", "escape_counter"])
        board = GoBoard(size=size, to_play="B" if rng.random() < 0.5 else "W")
        mover = board.to_play
        opp = opponent_of(mover)

        sr = rng.randint(1, size - 2)
        sc = rng.randint(1, size - 2)
        chain = [(sr, sc)]
        if rng.random() < 0.5:
            nr, nc = rng.choice(board._neighbors(sr, sc))
            chain.append((nr, nc))

        if mode == "capture":
            for r, c in chain:
                board.add_initial_stone(opp, rc_to_gtp(r, c, size))
            grp = board.get_group(rc_to_gtp(sr, sc, size))
            if grp is None or len(grp.liberties) < 2:
                continue
            libs = list(grp.liberties)
            rng.shuffle(libs)
            for lr, lc in libs[:-1]:
                board.add_initial_stone(mover, rc_to_gtp(lr, lc, size))
            res = find_capture_and_escape_moves(board, mover)
            caps = [c["move"] for c in res["capture_moves"]]
            if not caps:
                continue
            _add_safe_distractors(board, rng, set(chain) | set(libs), (0, 3))
            res = find_capture_and_escape_moves(board, mover)
            caps = sorted({c["move"] for c in res["capture_moves"]})
            if not caps:
                continue
            m_ko = "흑" if mover == "B" else "백"
            o_ko = "백" if mover == "B" else "흑"
            target_gtp = caps[0]
            return _make_record(
                skill_id="S1_CAPTURE_ESCAPE",
                rank="29급",
                board=board,
                question=f"{m_ko} 차례입니다. 활로가 1개만 남아 단수에 몰린 {o_ko}돌을 바로 따내는 수는 어디입니까?",
                explanation=f"{o_ko}돌 그룹의 마지막 활로인 `{target_gtp}`에 착수하면 즉시 {o_ko}돌을 따낼 수 있습니다.",
                answer_tag=target_gtp,
                ground_truth={"mode": "capture", "move": target_gtp},
                valid_alternatives=caps,
                target_move=target_gtp,
            )

        elif mode == "escape_extend":
            for r, c in chain:
                board.add_initial_stone(mover, rc_to_gtp(r, c, size))
            grp = board.get_group(rc_to_gtp(sr, sc, size))
            if grp is None or len(grp.liberties) < 2:
                continue
            libs = list(grp.liberties)
            rng.shuffle(libs)
            for lr, lc in libs[:-1]:
                board.add_initial_stone(opp, rc_to_gtp(lr, lc, size))
            res = find_capture_and_escape_moves(board, mover)
            escs = sorted({e["move"] for e in res["escape_moves"]})
            if not escs:
                continue
            anchor = rc_to_gtp(sr, sc, size)
            m_ko = "흑" if mover == "B" else "백"
            target_gtp = escs[0]
            return _make_record(
                skill_id="S1_CAPTURE_ESCAPE",
                rank="29급",
                board=board,
                question=f"{m_ko} 차례입니다. 단수에 몰린 `{anchor}` {m_ko}돌을 살려 나가는(탈출) 수는 어디입니까?",
                explanation=f"`{anchor}` {m_ko}돌의 마지막 활로 `{target_gtp}`로 뻗어 나가면 활로가 2개 이상으로 늘어나 잡히지 않습니다.",
                answer_tag=target_gtp,
                ground_truth={"mode": "escape", "move": target_gtp},
                valid_alternatives=escs,
                target_move=target_gtp,
            )

        else:  # escape_counter: friendly stone in atari adjacent to 1-liberty enemy stone
            # Place friendly at (sr, sc), enemy at (sr, sc+1), surround both cleanly
            if sc + 2 >= size or sr - 1 < 0 or sr + 1 >= size:
                continue
            # Friendly stone in atari surrounded by enemies except at 1-lib enemy
            f_stone = (sr, sc)
            e_weak = (sr, sc + 1)
            # Surround f_stone on left/top/bottom by opp, and surround e_weak on top/bottom by mover except right empty!
            board.add_initial_stone(mover, rc_to_gtp(*f_stone, size))
            board.add_initial_stone(opp, rc_to_gtp(*e_weak, size))
            for wr, wc in [(sr - 1, sc), (sr + 1, sc), (sr, sc - 1)]:
                board.add_initial_stone(opp, rc_to_gtp(wr, wc, size))
            # Give those surrounding opp stones extra liberties
            board.add_initial_stone(opp, rc_to_gtp(sr - 1, sc - 1, size))
            # Surround e_weak on top and bottom with mover, leaving (sr, sc+2) as e_weak's single liberty
            board.add_initial_stone(mover, rc_to_gtp(sr - 1, sc + 1, size))
            board.add_initial_stone(mover, rc_to_gtp(sr + 1, sc + 1, size))
            board.add_initial_stone(mover, rc_to_gtp(sr - 1, sc + 2, size))
            board.add_initial_stone(mover, rc_to_gtp(sr + 1, sc + 2, size))
            # If f_stone has 0 liberties now (because opp took 3 and e_weak took 1), check:
            # Wait! f_stone at (sr, sc) needs 0 empty liberties? Yes, in real Go it can be in atari with 1 empty lib too,
            # OR we leave (sr-1, sc) empty? No: if (sr-1, sc) is empty, counter-capture at (sr, sc+2) STILL saves f_stone!
            # Wait if f_stone already has 0 liberties on initialStones it's invalid! So leave ONE of f_stone's neighbors empty OR let e_weak be atari AND f_stone have 1 liberty (say (sr, sc-1) is empty? If (sr, sc-1) is empty AND (sr-1, sc-1) is opp, wait: we want counter-capture `(sr, sc+2)` to be the BEST/clean escape, or any valid escape!).
            # Better: put opp at (sr, sc-1) EMPTY? Let's put opp at (sr-1, sc), (sr+1, sc), leave (sr, sc-1) EMPTY!
            # Actually if (sr, sc-1) is empty, extending to (sr, sc-1) might escape with >=2 libs too unless (sr, sc-1) is blocked to 1 lib (`(sr-1, sc-1)=opp, (sr+1, sc-1)=opp, (sr, sc-2)=opp`)!
            # Even better: surround (sr, sc-1) by opp so playing (sr, sc-1) would be self-atari (only 1 lib)! Look:
            # Put opp at (sr-1, sc), (sr+1, sc), AND leave (sr, sc-1) empty, with opp at (sr-1, sc-1), (sr+1, sc-1), (sr, sc-2)?
            # Wait: then if mover plays (sr, sc-1), mover chain has `(sr, sc-1)` + `(sr, sc)` -> 0 liberties -> ILLEGAL! So (sr, sc+2) is the ONLY escape!
            # Let's reset and build exact clean counter-capture!
            board2 = GoBoard(size=size, to_play=mover)
            board2.add_initial_stone(mover, rc_to_gtp(sr, sc, size))
            board2.add_initial_stone(opp, rc_to_gtp(sr - 1, sc, size))
            board2.add_initial_stone(opp, rc_to_gtp(sr + 1, sc, size))
            # Leave (sr, sc-1) empty = 1 liberty for f_stone, surrounded by opp so extending there is 0/1 lib
            if sc - 2 >= 0:
                board2.add_initial_stone(opp, rc_to_gtp(sr - 1, sc - 1, size))
                board2.add_initial_stone(opp, rc_to_gtp(sr + 1, sc - 1, size))
                board2.add_initial_stone(opp, rc_to_gtp(sr, sc - 2, size))
            else:
                continue
            # Adjacent 1-lib enemy e_weak at (sr, sc+1)
            board2.add_initial_stone(opp, rc_to_gtp(sr, sc + 1, size))
            board2.add_initial_stone(mover, rc_to_gtp(sr - 1, sc + 1, size))
            board2.add_initial_stone(mover, rc_to_gtp(sr + 1, sc + 1, size))
            cap_pt = rc_to_gtp(sr, sc + 2, size)

            res = find_capture_and_escape_moves(board2, mover)
            counter_escs = sorted({e["move"] for e in res["escape_moves"] if e["via_capture"]})
            all_escs = sorted({e["move"] for e in res["escape_moves"]})
            if cap_pt not in counter_escs:
                continue
            m_ko = "흑" if mover == "B" else "백"
            return _make_record(
                skill_id="S1_CAPTURE_ESCAPE",
                rank="29급",
                board=board2,
                question=f"{m_ko} 차례입니다. 단수에 몰린 `{rc_to_gtp(sr, sc, size)}` {m_ko}돌을 상대를 따내며(맞단수/역습) 살리는 수는 어디입니까?",
                explanation=f"단순히 도망치면 잡히지만, `{cap_pt}`에 두어 활로 1개인 상대 돌을 먼저 따내면 활로가 열리며 살아납니다.",
                answer_tag=cap_pt,
                ground_truth={"mode": "escape_counter", "move": cap_pt},
                valid_alternatives=all_escs,
                target_move=cap_pt,
            )
    raise RuntimeError("Failed to generate S1_CAPTURE_ESCAPE sample")


def _gen_legality_ko(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        cat = rng.choice(["suicide", "capture", "ko"])
        if cat == "ko":
            # Edge-anchored or interior real 1-stone ko created by an actual play() move!
            # Patch 4x5:
            # . B W .
            # B . B W   -> B at (1, 1) captures W at (1, 2)? Let's play W(1,2) on setup with B already at (1,1)?
            # Wait: before capture, (1, 2) has B stone with 1 liberty (1, 1), and W surrounds (0,2)=W, (2,2)=W, (1,3)=W!
            # On setup: B at (0,1), (2,1), (1,0), AND (1,2)! W at (0,2), (2,2), (1,3)! (1,1) is EMPTY!
            # Wait: check B(1,2) liberties -> ONLY (1,1)! Check W plays (1,1): captures B(1,2), W(1,1) has 1 lib (1,2), sets ko_point=(1,2), to_play=B!
            patch = [
                ("B", 0, 1),
                ("B", 2, 1),
                ("B", 1, 0),
                ("B", 1, 2),
                ("W", 0, 2),
                ("W", 2, 2),
                ("W", 1, 3),
            ]
            # Wait: make sure B/W neighbors outside have liberties (margins around 3x4 patch)
            mapped, mp = _map_patch_coords(patch, 3, 4, size, rng, edge_anchored=False, extra_points=[(1, 1)])
            # Determine initial mover before capture: whichever color occupies (1, 2) gets captured by the other
            victim_color = next(c for c, br, bc in mapped if (br, bc) == mp[(1, 2)])
            capturer = opponent_of(victim_color)
            board = GoBoard(size=size, to_play=capturer)
            for col, br, bc in mapped:
                board.add_initial_stone(col, rc_to_gtp(br, bc, size))
            play_pt = rc_to_gtp(*mp[(1, 1)], size)
            res = board.play(capturer, play_pt)
            if not res.legal or board.ko_point is None:
                continue
            ko_gtp = rc_to_gtp(board.ko_point[0], board.ko_point[1], size)
            ok, reason = board.is_legal(board.to_play, ko_gtp)
            if ok or reason != "ko_violation":
                continue
            p_ko = "흑" if board.to_play == "B" else "백"
            return _make_record(
                skill_id="S1_LEGALITY_KO",
                rank="28급",
                board=board,
                question=f"현재 {p_ko} 차례입니다. `A({ko_gtp})` 자리에 지금 바로 착수할 수 있습니까? 있다면/없다면 이유와 함께 답하세요.",
                explanation=f"직전 수로 한 점이 패로 따내어진 상태이므로, {p_ko}이 곧바로 `A({ko_gtp})`를 되따내는 것은 패 규칙(동형반복 금지)에 따라 불가능합니다.",
                answer_tag="불가능(패)",
                ground_truth={"legal": False, "category": "ko", "point": ko_gtp},
                marker_a=ko_gtp,
            )

        elif cat == "suicide":
            # Pocket surrounded by enemy walls; playing inside yields 0 liberties and captures nothing
            patch = [
                ("W", 0, 1),
                ("W", 2, 1),
                ("W", 1, 0),
                ("W", 1, 2),
                ("W", 0, 2),  # extra wall stone so no enemy chain has 1 lib
            ]
            mapped, mp = _map_patch_coords(patch, 3, 3, size, rng, edge_anchored=False, extra_points=[(1, 1)])
            wall_color = mapped[0][0]
            mover = opponent_of(wall_color)
            board = GoBoard(size=size, to_play=mover)
            for col, br, bc in mapped:
                board.add_initial_stone(col, rc_to_gtp(br, bc, size))
            test_gtp = rc_to_gtp(*mp[(1, 1)], size)
            ok, reason = board.is_legal(mover, test_gtp)
            if ok or reason != "suicide_illegal":
                continue
            _add_safe_distractors(board, rng, {p[1:] for p in mapped} | {mp[(1, 1)]}, (0, 2))
            ok, reason = board.is_legal(mover, test_gtp)
            if ok or reason != "suicide_illegal":
                continue
            p_ko = "흑" if mover == "B" else "백"
            return _make_record(
                skill_id="S1_LEGALITY_KO",
                rank="28급",
                board=board,
                question=f"현재 {p_ko} 차례입니다. 상대 돌로 둘러싸인 `A({test_gtp})` 자리에 {p_ko}이 착수할 수 있습니까?",
                explanation=f"`A({test_gtp})`에 두면 상대 돌을 따낼 수 없을 뿐 아니라 자기 돌의 활로가 0개가 되므로 **자충수(착수금지)**로 둘 수 없습니다.",
                answer_tag="불가능(자충)",
                ground_truth={"legal": False, "category": "suicide", "point": test_gtp},
                marker_a=test_gtp,
            )

        else:  # capture into 0-lib pocket (legal because captures >= 1 enemy!)
            # Wall: (0,1), (2,1), (1,0), (1,2) + (0,0) outer wall, with enemy chain (1, 2) having ONLY (1,1) as liberty!
            # Put B surrounding W(1,2): W(1,2) neighbors are (1,1)=EMPTY, (0,2)=B, (2,2)=B, (1,3)=B!
            patch = [
                ("W", 0, 1),
                ("W", 2, 1),
                ("W", 1, 0),
                ("B", 1, 2),  # victim! surrounded on 3 other sides by W:
                ("W", 0, 2),
                ("W", 2, 2),
                ("W", 1, 3),
            ]
            mapped, mp = _map_patch_coords(patch, 3, 4, size, rng, edge_anchored=False, extra_points=[(1, 1)])
            victim_color = next(c for c, br, bc in mapped if (br, bc) == mp[(1, 2)])
            mover = opponent_of(victim_color)
            board = GoBoard(size=size, to_play=mover)
            for col, br, bc in mapped:
                board.add_initial_stone(col, rc_to_gtp(br, bc, size))
            test_gtp = rc_to_gtp(*mp[(1, 1)], size)
            sim = board.clone()
            res = sim.play(mover, test_gtp)
            if not res.legal or len(res.captured) < 1:
                continue
            p_ko = "흑" if mover == "B" else "백"
            return _make_record(
                skill_id="S1_LEGALITY_KO",
                rank="28급",
                board=board,
                question=f"현재 {p_ko} 차례입니다. 둘러싸여 보이는 `A({test_gtp})` 자리에 {p_ko}이 착수할 수 있습니까?",
                explanation=f"빈 곳이 좁아 보이지만 `A({test_gtp})`에 두는 순간 상대 돌(`{', '.join(res.captured)}`)의 마지막 활로를 메워 따내므로 **착수 가능**합니다.",
                answer_tag="가능(따냄)",
                ground_truth={"legal": True, "category": "capture", "point": test_gtp},
                marker_a=test_gtp,
                target_move=test_gtp,
            )
    raise RuntimeError("Failed to generate S1_LEGALITY_KO sample")


def _gen_connect_cut(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        want_cut = rng.random() < 0.5
        # Classic diagonal / two-stone connection & cut motif:
        # Target color B at (0, 1), (1, 0), plus buffer extensions (0, 2), (2, 0) so neither B nor W self-ataris
        # Enemy W at (0, 0) and (2, 1)? Wait: if W at (0, 0), cutting at (1, 1) separates B(0,1)-(0,2) and B(1,0)-(2,0)!
        # Let's check liberties of (1, 1) for both B and W:
        # If W at (2, 2)? No, keep (1, 2) and (2, 1) empty so both connect at (1,1) and cut at (1,1) have >=2 libs!
        patch = [
            ("B", 0, 1),
            ("B", 0, 2),
            ("B", 1, 0),
            ("B", 2, 0),
            ("W", 0, 0),
            ("W", 2, 2),
        ]
        #Wait: W(0,0) has 0 empty neighbors if B(0,1) and B(1,0) surround it on edge! Instead shift +1 inside so W(1,1) has (0,1), (1,0) open!
        patch = [
            ("B", 1, 2),
            ("B", 1, 3),
            ("B", 2, 1),
            ("B", 3, 1),
            ("W", 1, 1),
            ("W", 0, 1),
            ("W", 3, 3),
        ]
        mapped, mp = _map_patch_coords(patch, 4, 4, size, rng, edge_anchored=False, extra_points=[(2, 2)])
        group_color = next(c for c, br, bc in mapped if (br, bc) == mp[(1, 2)])
        opp = opponent_of(group_color)
        mover = opp if want_cut else group_color

        board = GoBoard(size=size, to_play=mover)
        for col, br, bc in mapped:
            board.add_initial_stone(col, rc_to_gtp(br, bc, size))
        # Ensure initial placement has all stones intact
        if len(board.get_all_groups()) < 3:
            continue

        cc = find_connecting_and_cutting_moves(board, group_color)
        if want_cut:
            cands = sorted({m["move"] for m in cc["cut_moves"]})
            if not cands:
                continue
            preferred = rc_to_gtp(*mp[(2, 2)], size)
            target_gtp = preferred if preferred in cands else cands[0]
            m_ko = "흑" if mover == "B" else "백"
            g_ko = "흑" if group_color == "B" else "백"
            return _make_record(
                skill_id="S1_CONNECT_CUT",
                rank="27급",
                board=board,
                question=f"{m_ko} 차례입니다. 서로 갈라져 있는 {g_ko} 두 무리를 확실히 끊어 놓는 급소는 어디입니까?",
                explanation=f"`{target_gtp}` 자리로 두면 {g_ko}의 연결 통로를 차단해 두 무리로 갈라놓을 수 있습니다.",
                answer_tag=target_gtp,
                ground_truth={"mode": "cut", "move": target_gtp},
                valid_alternatives=cands,
                target_move=target_gtp,
            )
        else:
            cands = sorted({m["move"] for m in cc["connect_moves"]})
            if not cands:
                continue
            preferred = rc_to_gtp(*mp[(2, 2)], size)
            target_gtp = preferred if preferred in cands else cands[0]
            m_ko = "흑" if mover == "B" else "백"
            return _make_record(
                skill_id="S1_CONNECT_CUT",
                rank="27급",
                board=board,
                question=f"{m_ko} 차례입니다. 끊길 위기에 놓인 {m_ko} 두 무리를 하나로 튼튼히 연결하는 수는 어디입니까?",
                explanation=f"`{target_gtp}`에 두면 갈라져 있던 {m_ko} 돌이 한 몸으로 연결되어 약점이 사라집니다.",
                answer_tag=target_gtp,
                ground_truth={"mode": "connect", "move": target_gtp},
                valid_alternatives=cands,
                target_move=target_gtp,
            )
    raise RuntimeError("Failed to generate S1_CONNECT_CUT sample")


def _gen_double_atari(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        # Diagonal enemy stones at (1, 1) and (2, 2):
        # Mover at (0, 1), (1, 0), (3, 2), (2, 3) -> leaving (1, 2) EMPTY and (2, 1) EMPTY!
        # Wait: at (1, 1), its liberties are (2, 1) and (1, 2). At (2, 2), its liberties are (2, 1) and (1, 2).
        # Playing (2, 1) or (1, 2) puts BOTH enemy stones in atari!
        # Wait: ensure (2, 1) doesn't self-atari -> add another mover stone or leave (2, 0)/(3, 1) open (both are open!).
        variant = rng.randrange(2)
        if variant == 0:
            patch = [
                ("W", 1, 1),
                ("W", 2, 2),
                ("B", 0, 1),
                ("B", 1, 0),
                ("B", 3, 2),
                ("B", 2, 3),
            ]
        else:
            # One 2-stone enemy group + one 1-stone enemy group sharing a 2nd liberty at (2, 1)
            patch = [
                ("W", 1, 1),
                ("W", 1, 2),
                ("W", 2, 0),
                ("B", 0, 1),
                ("B", 0, 2),
                ("B", 1, 0),
                ("B", 1, 3),
                ("B", 2, 2),
                ("B", 3, 0),
            ]
            # Wait: check W(2, 0) neighbors: (1, 0)=B, (3, 0)=B, (2, 1)=EMPTY, (2, -1) if off edge... better shift col +1!
            patch = [
                ("W", 1, 2),
                ("W", 1, 3),
                ("W", 2, 1),
                ("B", 0, 2),
                ("B", 0, 3),
                ("B", 1, 1),
                ("B", 1, 4),
                ("B", 2, 3),
                ("B", 3, 1),
                ("B", 2, 0),
            ]
            # Now W(1,2)-(1,3) has 2 libs: (2, 2) and... wait (0,2)=B,(0,3)=B,(1,1)=B,(1,4)=B,(2,3)=B -> ONLY (2,2)!
            # Give W(1,2)-(1,3) a second lib at (0, 3) EMPTY so it has 2 libs: (2, 2) and (0, 3), AND W(2,1) has 2 libs (2, 2) and (3, 1) EMPTY? Wait then (3,1) must be open and (2,2) shared!
            # Actually leaving (0, 3) empty and removing B(3,1) or leaving (2,0) empty:
            patch = [
                ("W", 1, 2),
                ("W", 1, 3),
                ("W", 2, 1),
                ("B", 0, 2),
                ("B", 1, 1),
                ("B", 1, 4),
                ("B", 2, 3),
                ("B", 3, 1),
                ("B", 2, 0),
            ]
            # W(1,2)-(1,3) libs: (0,3) & (2,2). W(2,1) libs: (2,2) only? Oh! Leave (2,0) empty so W(2,1) has (2,0) & (2,2).
            patch = [
                ("W", 1, 2),
                ("W", 1, 3),
                ("W", 2, 1),
                ("B", 0, 2),
                ("B", 1, 1),
                ("B", 1, 4),
                ("B", 2, 3),
                ("B", 3, 1),
            ]
            # Check mover playing (2, 2): B(2,2) connects to B(2,3) (lots of libs!), puts W(1,2)-(1,3) in 1 lib (0,3), AND puts W(2,1) in 1 lib (2,0)!

        mapped, _ = _map_patch_coords(patch, 4, 5, size, rng, edge_anchored=False)
        # Identify mover color (color with more stones in our patch)
        b_cnt = sum(1 for c, _, _ in mapped if c == "B")
        w_cnt = sum(1 for c, _, _ in mapped if c == "W")
        mover = "B" if b_cnt >= w_cnt else "W"
        board = GoBoard(size=size, to_play=mover)
        for col, br, bc in mapped:
            board.add_initial_stone(col, rc_to_gtp(br, bc, size))

        das = find_double_atari_moves(board, mover)
        if not das:
            continue
        _add_safe_distractors(board, rng, {p[1:] for p in mapped}, (0, 2))
        das = find_double_atari_moves(board, mover)
        if not das:
            continue
        cands = sorted({d["move"] for d in das})
        target_gtp = cands[0]
        m_ko = "흑" if mover == "B" else "백"
        return _make_record(
            skill_id="S1_DOUBLE_ATARI",
            rank="25급",
            board=board,
            question=f"{m_ko} 차례입니다. 상대 돌 두 무리를 동시에 단수로 몰아 하나를 반드시 잡는 **양단수** 자리는 어디입니까?",
            explanation=f"`{target_gtp}` 자리에 두면 양쪽 상대 돌을 동시에 1활로 단수로 몰아(양단수) 둘 중 하나를 확실히 잡을 수 있습니다.",
            answer_tag=target_gtp,
            ground_truth={"move": target_gtp, "alternatives": cands},
            valid_alternatives=cands,
            target_move=target_gtp,
        )
    raise RuntimeError("Failed to generate S1_DOUBLE_ATARI sample")


def _gen_shape_choice(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        # Constructive patch where one candidate forms Empty Triangle (bad) and the other forms Tiger's Mouth (good)
        # Local 4x5 patch (all points interior when placed cleanly):
        # Mover stones at (1, 1), (2, 1), (0, 3), (1, 4) -> wait:
        # Bad move = (2, 2): (1,1), (2,1), (2,2) + (1,2)=EMPTY -> Empty triangle!
        # Good move = (2, 3): (0,3), (1,4), (2,3) around empty center (1,3) with entrance (1,2)=EMPTY -> Tiger's Mouth!
        # Add enemy stone at (2, 4) or (3, 1) for realistic contact context while ensuring all groups have >=2 libs
        patch = [
            ("B", 1, 1),
            ("B", 2, 1),
            ("B", 0, 3),
            ("B", 1, 4),
            ("W", 3, 2),
        ]
        # Ensure (1,3) has 4 orthogonal neighbors inside board: shift away from edges >=1
        sym = rng.randrange(8)
        t_patch = [(c, *_transform_rc(dr, dc, 5, sym)) for c, dr, dc in patch]
        _, br_bad, bc_bad = ("B", *_transform_rc(2, 2, 5, sym))
        _, br_good, bc_good = ("B", *_transform_rc(2, 3, 5, sym))
        if size < 7:
            continue
        off_r = rng.randint(1, size - 6)
        off_c = rng.randint(1, size - 6)
        swap_bw = rng.random() < 0.5
        mover = "W" if swap_bw else "B"
        board = GoBoard(size=size, to_play=mover)
        for col, tr, tc in t_patch:
            real_c = ("W" if col == "B" else "B") if swap_bw else col
            board.add_initial_stone(real_c, rc_to_gtp(tr + off_r, tc + off_c, size))

        bad_gtp = rc_to_gtp(br_bad + off_r, bc_bad + off_c, size)
        good_gtp = rc_to_gtp(br_good + off_r, bc_good + off_c, size)

        if not (
            move_creates_empty_triangle(board, mover, bad_gtp)
            and not move_creates_empty_triangle(board, mover, good_gtp)
            and move_forms_tigers_mouth(board, mover, good_gtp)
        ):
            continue

        good_is_a = rng.random() < 0.5
        mv_a = good_gtp if good_is_a else bad_gtp
        mv_b = bad_gtp if good_is_a else good_gtp
        ans_letter = "A" if good_is_a else "B"
        m_ko = "흑" if mover == "B" else "백"
        return _make_record(
            skill_id="S1_SHAPE_CHOICE",
            rank="24급",
            board=board,
            question=f"{m_ko} 차례입니다. `A({mv_a})`와 `B({mv_b})` 중 **빈삼각을 피하고 호구 좋은 모양**을 만드는 수는 어느 쪽입니까? (A 또는 B로 답하세요)",
            explanation=(
                f"`{good_gtp}`({ans_letter})는 튼튼한 **호구** 모양을 갖추는 좋은 행마인 반면, "
                f"`{bad_gtp}`는 뭉친 **빈삼각**이 되어 비효율적인 나쁜 모양입니다."
            ),
            answer_tag=ans_letter,
            ground_truth={"choice": ans_letter, "good_move": good_gtp, "bad_move": bad_gtp},
            marker_a=mv_a,
            marker_b=mv_b,
            target_move=good_gtp,
        )
    raise RuntimeError("Failed to generate S1_SHAPE_CHOICE sample")


def _gen_ladder(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        want_working = rng.random() < 0.5
        # Classic diagonal ladder toward bottom-right inside a 7x7 / larger board:
        # Runner at (1, 2); Attacker at (0, 2), (1, 1), (2, 1) -> wait:
        # If Runner=(1, 2), neighbors: (0,2)=Atk, (1,1)=Atk, (2,2)=EMPTY, (1,3)=EMPTY!
        # Wait: if Atk plays (2,2), Def plays (1,3). Then Atk plays (0,3) -> Def plays (1,4)... wait let's check both liberties!
        # Add Atk at (0, 4) or (2, 1)? Let's verify cleanly with detect_ladder!
        # Standard ladder starter: Def (1, 2), Atk (0, 2), (1, 1), (2, 3) -> no, (2,3) isn't adjacent yet.
        # Put Def (1, 2), Atk (0, 2), (1, 1), and optional Atk (2, 4)?
        # Let's test: Def(1, 2) has libs (1, 3) and (2, 2).
        # Case 1: Atk plays (1, 3) -> Def extends (2, 2) -> now Def(1,2)-(2,2) has libs (2,1), (3,2), (2,3) -> 3 liberties! Escapes!
        # So for a WORKING ladder, (2, 1) MUST be Attacker! Look: if Atk=(0, 2), (1, 1), (2, 1):
        # Atk plays (1, 3) -> Def extends (2, 2) -> Def chain has ONLY 2 libs: (3, 2) and (2, 3)! And Atk chases!
        patch = [
            ("W", 1, 2),  # runner!
            ("B", 0, 2),
            ("B", 1, 1),
            ("B", 2, 1),
        ]
        # Optionally place a ladder breaker along the runner diagonal (+k, +k) for broken ladder
        sym = rng.randrange(8)
        swap_bw = rng.random() < 0.5
        runner_col = "B" if swap_bw else "W"
        atk_col = opponent_of(runner_col)
        board = GoBoard(size=size, to_play=atk_col)

        box = size
        base_r, base_c = 1, 2
        if size >= 13:
            # Allow shifting starter away from edges on 19x19 while leaving >=6 diagonal steps of room
            sr_off = rng.randint(0, size - 8)
            sc_off = rng.randint(0, size - 8)
        else:
            sr_off, sc_off = 0, 0

        for col, lr, lc in patch:
            tr, tc = _transform_rc(lr + sr_off, lc + sc_off, box, sym)
            real_c = ("W" if col == "B" else "B") if swap_bw else col
            board.add_initial_stone(real_c, rc_to_gtp(tr, tc, size))

        runner_rc = _transform_rc(base_r + sr_off, base_c + sc_off, box, sym)
        runner_gtp = rc_to_gtp(runner_rc[0], runner_rc[1], size)

        if not want_working:
            # Place a friendly ladder-breaker stone along the chase diagonal (strictly inside bounds)
            max_k = min(5, size - 2 - max(base_r + sr_off, base_c + sc_off))
            if max_k < 3:
                continue
            k = rng.randint(3, max_k)
            br_off = rng.choice([0, 1])
            bc_off = 1 - br_off
            brk_r = base_r + sr_off + k + br_off
            brk_c = base_c + sc_off + k + bc_off
            if not (0 <= brk_r < size and 0 <= brk_c < size):
                continue
            brk_rc = _transform_rc(brk_r, brk_c, box, sym)
            if 0 <= brk_rc[0] < size and 0 <= brk_rc[1] < size and board.grid[brk_rc[0]][brk_rc[1]] == 0:
                board.add_initial_stone(runner_col, rc_to_gtp(brk_rc[0], brk_rc[1], size))

        lad = board.detect_ladder(runner_gtp, max_depth=40)
        if want_working and lad.get("can_capture") and lad.get("attacker_first_move"):
            first_mv = lad["attacker_first_move"]
            a_ko = "흑" if atk_col == "B" else "백"
            r_ko = "흑" if runner_col == "B" else "백"
            return _make_record(
                skill_id="S1_LADDER",
                rank="23급",
                board=board,
                question=f"{a_ko} 차례입니다. `{runner_gtp}` {r_ko}돌을 **축**으로 몰아 잡을 수 있습니까? 성립한다면 첫 수 좌표를 함께 답하세요.",
                explanation=f"도망가는 방향에 축머리가 없으므로 {a_ko}이 `{first_mv}`로 단수 치면 축이 **성립**하여 `{runner_gtp}` 돌을 잡을 수 있습니다.",
                answer_tag=f"성립:{first_mv}",
                ground_truth={"can_capture": True, "first_move": first_mv},
                valid_alternatives=[first_mv],
                marker_a=runner_gtp,
                target_move=first_mv,
            )
        if (not want_working) and (not lad.get("can_capture")):
            a_ko = "흑" if atk_col == "B" else "백"
            r_ko = "흑" if runner_col == "B" else "백"
            return _make_record(
                skill_id="S1_LADDER",
                rank="23급",
                board=board,
                question=f"{a_ko} 차례입니다. `{runner_gtp}` {r_ko}돌을 축으로 몰아 잡을 수 있습니까?",
                explanation=f"도망가는 대각선 진로에 {r_ko}의 축머리가 놓여 있어 도중에 끊기므로 축이 **불성립**합니다.",
                answer_tag="불성립",
                ground_truth={"can_capture": False},
                marker_a=runner_gtp,
            )
    raise RuntimeError("Failed to generate S1_LADDER sample")


def _gen_eyes_snapback(size: int, rng: random.Random) -> dict[str, Any]:
    for _ in range(40):
        mode = rng.choice(["true_two_eyes", "false_eye", "snapback"])
        if mode in ("true_two_eyes", "false_eye"):
            # Edge-anchored 2-pocket group:
            # Corner at (0,0)=EMPTY, (0,1)=G, (0,2)=EMPTY, (0,3)=G, (1,0)=G, (1,1)=G, (1,2)=G, (1,3)=G
            # For true_two_eyes: surrounded by G cleanly so (0,0) and (0,2) are BOTH true eyes!
            # Wait: check (0,2) diagonals -> (1,1)=G, (1,3)=G -> true eye! Check (0,0) -> (1,1)=G -> true eye!
            # Add outer enemy stones at row=2 and col=4 leaving (0,0) and (0,2) as only 2 libs!
            # For false_eye: add enemy stone at (1, 1) instead of G? Wait if (1, 1)=EMPTY and (1, 2)... no:
            # To make (0, 2) a FALSE eye, (1, 1) must be ENEMY! Wait if (1, 1)=ENEMY, G needs (1,0)-(2,0)-(2,1)-(2,2)-(1,2)-(1,3)-(0,3) connected!
            # Look! G at (0,1), (1,0), (2,0), (2,1), (2,2), (1,2), (1,3), (0,3), and ENEMY W at (1,1) (with NO wait, (1,1)=W has 0 libs!).
            # Right! On an EDGE (say (0, 2) pocket):
            # G = (0,1), (0,3), (1,2) -> diagonals are (1,1) and (1,3). If W occupies (1,1) (and W connects out via (2,1)), then (0,2) is a FALSE EYE!
            # Meanwhile G keeps (0,0) empty with (0,1)=G, (1,0)=G, (1,1)=W -> Wait then BOTH (0,0) and (0,2) lose diagonal (1,1)! That leaves 0 true eyes!
            # Even better: give G ONE true eye at (0,4) (diagonals (1,3)=G, (1,5)=G), and make (0,2) a FALSE eye by putting W at (1,1) connecting out!
            # Or simpler edge-interior group:
            # G at (0,1),(0,3),(1,0),(1,2),(1,3),(1,4),(0,5),(1,5) -> pockets (0,2) and (0,4)? Keep (0,4) EMPTY, (0,0) EMPTY?
            # Wait: let's build a rock-solid edge group:
            # Row 0: .(0) G(1) .(2) G(3) .(4) G(5) -> NO, make (0,0) outside, start at c=1:
            # (0,1)=G, (0,2)=EMPTY, (0,3)=G, (0,4)=EMPTY, (0,5)=G
            # Row 1: (1,1)=G, (1,2)=G, (1,3)=G, (1,4)=G, (1,5)=G -> that's ALL connected!
            # Check eyes of G: (0,2) has diagonals (1,1)=G, (1,3)=G -> TRUE EYE #1! (0,4) has diagonals (1,3)=G, (1,5)=G -> TRUE EYE #2!
            # Wait: to make (0, 2) FALSE while keeping G connected: put G at (0,1), (1,0), (2,0), (2,1), (2,2), (2,3), (1,3), (0,3), (1,4), (1,5), (0,5) and put W at (1, 1) — wait if W(1,1) is surrounded by G(0,1), G(1,0), G(2,1), (1,2)? If (1,2)=G it's 0 libs! Leave (1,2)=EMPTY or let W(1,1) connect out to (2,0)? Make W at (2, 1) & (1, 1) -> then G connects through row 3, wait why work hard when corner false-eye is tiny:
            # Put G at (0,0)=EMPTY, (0,1)=G, (1,0)=G, (2,0)=G, (2,1)=W(outside!), (1,1)=W(2 libs with (2,1)), wait: how does G stay connected around (1,1)=W? Via row 0? `(0,1)` doesn't touch `(1,0)`. Put `(0,2)` as the eye!
            # Look at c=1..5 on Row 0:
            # G = (0,1), (1,1), (1,2), (1,3), (0,3), (0,4), (0,5), (1,5) -> Wait if (1,1) is W (escaping at (2,1)=W), G connects via `(0,1)-(0,0)`? No! Look:
            # (0,2)=EMPTY is a false eye if `(0,1)=G, (0,3)=G, (1,2)=G` AND **`(1,1)=W` (connected to `(2,1)=W` and `(1,0)=W`)**!
            # Then how do `G(0,1)` and `G(0,3)-(1,2)-(1,3)` stay one group? Because `G(0,2)` isn't there — `(0,1)` and `(1,2)` aren't connected YET until G fills `(0,2)`, which means **two separate chains** unless G connects through `(0, 0)`? No! On edge `r=0`, there's no row `-1`! That's WHY in Go, when `W(1,1)` takes the diagonal of `(0,2)`, `(0,2)` is a false eye ONLY because `G(0,1)` would get atari'd/split! Look: if `G` wraps around the OTHER side:
            # `(1, 2)=EMPTY` (interior!), `(0,2)=G, (1,1)=G, (1,3)=G, (2,2)=G` (one connected ring via `(0,1),(0,3),(2,1),(2,3)` minus one corner `(2,1)=W` connected to `(3,1)=W`!).
            # TRACE THAT!
            # Ring around `(1, 2)`:
            # Top: `(0,1)=G, (0,2)=G, (0,3)=G`
            # Mid: `(1,1)=G, (1,2)=EMPTY, (1,3)=G`
            # Bot: `(2,2)=G, (2,3)=G` (missing `(2, 1)`, which is **`W(2, 1)`** connected to **`W(3, 1)`**!!).
            # Wait: check `G`'s ring! `(1,1)-(0,1)-(0,2)-(0,3)-(1,3)-(2,3)-(2,2)` IS ONE SINGLE CONNECTED GROUP!!
            # Now check `(1, 2)`'s 4 diagonals: `(0,1)=G, (0,3)=G, (2,3)=G, (2,1)=W`!
            # Wait: in `board._is_true_single_eye`: `friendly_diag == 3 and enemy_diag == 1` IS still counted as true if only 1 enemy! When TWO diagonals are enemy `(2,1)=W` and `(0,1)=W` (with `(0,2)-(0,3)-(1,3)-(2,3)-(2,2)-(1,2)?` wait: how does `(1,1)` connect if both `(0,1)` and `(2,1)` are W? `(1,0)-(2,0)-(3,0)` or `(1,1)` connects left `(1,0)-(0,0)-(0,1)`!). Yes! Put W at `(0,1)` AND `(2,1)`? No, leave G at `(0,2)-(0,3)-(1,3)-(2,3)-(2,2)` AND connect `(1,1)` via row 0/left `(1,0)-(0,0)`... wait: `(0,1)` has W -> needs escape! Up! `(0,1)` is at `r=0`, so `(0,1)`'s escape up is off-board — shift down by +1 (`r=1..5`)!
            # Then `(1,1)=W` escapes at `(0,1)=W`, `(3,1)=W` escapes at `(4,1)=W`! And G connects cleanly `(2,1)`? Wait `(2,2)` has 2 adjacent `W` diagonals `(1,1)=W` and `(3,1)=W` around `(2,2)`=`EMPTY`!
            # And G goes: `(1,2)=G, (1,3)=G, (2,3)=G, (3,3)=G, (3,2)=G` AND `(2,1)=G` connects to `(3,2)`? Via `(2,0)-(3,0)-(4,0)-(4,1)`? Even simpler: let G's eye be `(1, 2)` on an edge `(r=0)`, where G has `true_two_eyes` vs `1 true eye + 1 false eye`!
            # Let's check `_is_true_single_eye` in `board.py` lines 409-415:
            # - corner: `friendly_diag == 1`
            # - edge: `friendly_diag == 2` (so 1 enemy on an edge diagonal makes it a FALSE EYE immediately!)
            # - interior: `friendly_diag >= 3 and enemy_diag <= 1` (so 2 enemies make it a FALSE EYE immediately!)
            if mode == "true_two_eyes":
                patch = [
                    ("B", 0, 1), ("B", 0, 2), ("B", 0, 3), ("B", 0, 4), ("B", 0, 5), ("B", 0, 6),
                    ("B", 1, 1), ("B", 1, 3), ("B", 1, 5), ("B", 1, 6),
                    # Put row 0 vs edge! In edge_anchored, dr=0 IS THE EDGE! So eyes are at (0, 2) and (0, 4)!
                ]
                # Edge dr=0 eyes at (0, 2) and (0, 4):
                patch = [
                    ("B", 0, 1), ("B", 0, 3), ("B", 0, 5),
                    ("B", 1, 1), ("B", 1, 2), ("B", 1, 3), ("B", 1, 4), ("B", 1, 5),
                    ("W", 0, 0), ("W", 1, 0), ("W", 2, 1), ("W", 2, 2), ("W", 2, 3), ("W", 2, 4), ("W", 2, 5), ("W", 1, 6), ("W", 0, 6),
                ]
                mapped, mp = _map_patch_coords(patch, 3, 7, size, rng, edge_anchored=True)
                g_col = next(c for c, br, bc in mapped if (br, bc) == mp[(0, 1)])
                board = GoBoard(size=size, to_play=opponent_of(g_col))
                for col, br, bc in mapped:
                    board.add_initial_stone(col, rc_to_gtp(br, bc, size))
                anchor = rc_to_gtp(*mp[(0, 1)], size)
                grp = board.get_group(anchor)
                if grp is None or len(grp.true_eyes) < 2:
                    continue
                g_ko = "흑" if g_col == "B" else "백"
                return _make_record(
                    skill_id="S1_EYES_SNAPBACK",
                    rank="21~20급",
                    board=board,
                    question=f"`{anchor}` {g_ko}돌 그룹({len(grp.stones)}점)은 진짜 두 집을 갖춘 완생입니까, 옥집(미생)입니까?",
                    explanation=f"`{anchor}` {g_ko}돌은 `{', '.join(grp.true_eyes)}` 두 곳이 모두 가짜 집(옥집)이 아닌 독립된 **진짜 두 집**이므로 **완생**입니다.",
                    answer_tag="완생",
                    ground_truth={"status": "완생", "true_eyes": grp.true_eyes},
                    marker_a=anchor,
                )

            elif mode == "false_eye":
                # False eye on edge vs interior:
                # Pocket (0, 2) on edge with B(0,1), B(0,3), B(1,2) and W(1,1) (outside W wall) -> Wait if B(0,1) connects via (1,0)-(2,0)-(2,1)-(2,2)... NO:
                # Just make an interior 1-point false eye + 1 true eye, OR single interior false eye!
                # Interior ring (5x5):
                # Center empty = (2, 2). Orthogonal B = (1, 2), (2, 1), (2, 3), (3, 2).
                # Diagonals of (2, 2): (1, 1)=W, (1, 3)=W, (3, 1)=B, (3, 3)=B!
                # How do B(1,2), B(2,1), B(2,3), B(3,2) connect into 1 group? Via (3,1) and (3,3) PLUS outer loop?
                # Wait: B(1,2) wouldn't connect if (1,1)=W and (1,3)=W unless B loops over (0,1),(0,2),(0,3) -> then (0,1) connects to (1,0)-(2,0)-(2,1)? Look:
                # Let's just make a clean **2-pocket where ONE is true and ONE is false**, so it ONLY has 1 true eye and >=1 false eye (NOT 2 true eyes!):
                # Easy! Edge `dr=0` with ONE true eye `(0, 5)` and ONE false eye `(0, 2)`? No, B(0,1) still needs to connect if it's the SAME group!
                # Wait: if `B(0, 1)` is surrounded as an enemy, wait — `B` connects `(1,2)-(1,3)-(0,3)` while `(0,2)` is FALSE if `(0,1)` IS empty or if `B` is in danger!
                # Simpler! Make an interior ring around `(2, 2)`:
                # `B` at `(1, 2), (2, 1), (2, 3), (3, 2)` + diagonals `(3, 1)=B, (3, 3)=B` + outer connection `(1, 0)=B, (2, 0)=B, (3, 0)=B` and `(0, 0)=B, (0, 1)=B, (0, 2)=B` -> that connects `(1,2)` and `(2,1)` around `(1,1)=W`!! Wait: `(1, 1)=W` still needs 1+ libs? Leave `(0, 2)`... wait: `(1, 1)=W` can be `W` surrounded EXCEPT at `(1,1)`? No, leave **`W` at `(1, 1)` and `(1, 3)` as part of outer W, with `(0, 2)` connecting? If `(0, 2)=B` connects `B(1,2)`, how does `(0,2)` pass `W(1,1)`? It goes `(0,2)-(0,1)-(0,0)-(1,0)-(2,0)-(2,1)`!** Then `(1,1)=W` is enclosed INSIDE `(0,1)-(0,2)-(1,2)-(1,0)`! Wait if `(1, 1)=W` has NO empty lib, it's captured! Put `(0, 0)=W, (1, 1)=W`? No — put `(0, 2)=B`, `(0, 3)=B`, `(0, 4)=B`, `(1, 4)=B`, `(2, 4)=B`, `(2, 3)=B`, `(3, 2)=B`, `(3, 3)=B` -> `(1, 3)=W` is STILL enclosed.
                # Right: ONLY put ONE outer diagonal W on an **edge** pocket, OR loop around the outside of ONE corner? Wait: on an **interior** 3x3 ring, `(2, 2)` needs TWO enemy diagonals to fail `_is_true_single_eye` (`enemy_diag >= 2`), and if you have 2 enemy diagonals, those 2 W groups connect to outside W while B connects around the remaining 2 quadrants! Wait: `(1,1)=W` escapes via `(0,1)` (Wait: if `(0,1)` is W, how does B connect `(1,2)` to `(2,1)`? Around `(1,1)-(0,1)`!). Look! `(1,1)=W` goes UP `(0,1)=W`; `(1,3)=W` goes UP `(0,3)=W` — NO, then `B(1,2)` is cut off! Instead put `W` at **`(1,1)` escaping LEFT `(1,0)`** and **`(1,3)` escaping RIGHT `(1,4)`**, while `B(1,2)` escapes **UP `(0,2)`**? No, if `(0,2)=B` goes up, it STILL loops around `W` at the top if `W(0,1)` isn't there!
                # Trace: `(0,1)=EMPTY, (0,2)=B, (0,3)=EMPTY` -> Wait if `B(1,2)` goes `(0,2)-(0,3)`? No, `(1,0)=W` and `(1,1)=W` (so `W` escapes LEFT!) AND `(1,3)=W, (1,4)=W` (`W` escapes RIGHT!). Look at `B(1,2)`'s way to connect to `B(2,1), (2,3), (3,2)`: it would have to cross row 0 `(0,1)` AND `(0,0)` AND `(2,0)`... wait `(1,0)=W` blocks `(0,0)` to `(2,0)`! Right! By Jordan Curve Theorem on a grid, 2 `W` diagonals escaping to infinity in opposite directions ALWAYS separate `(1, 2)` from `(2, 1)/(2, 3)` UNLESS both `W`s escape in the SAME quadrant OR one `W` goes into a pocket with a true eye!
                # Wait: how does a REAL false eye work in Go?
                # On an **edge** `r=0`: `B(0, 1), B(1, 2), B(0, 3)`, `W(1, 1)` escaping DOWN `(2, 1)` -> **`B(0, 1)` IS a separate chain from `B(1, 2)-(0, 3)`!** That's literally WHY `(0, 2)` is a false eye: because `B(0, 1)` is a separate chain (or is in atari with `(0, 0)=W`!), so when `W` plays `(0, 2)`, `B` has to protect `(0, 1)`! And if `B` fills `(0, 2)`? No, before filling `(0, 2)`, `B`'s main chain `(1, 2)-(0, 3)-(1, 3)` has `(0, 2)` in `false_eyes` AND 0 (or 1) true eyes! Look at `_classify_eyes_for_chain` in `board.py`:
                # For `B` chain `(1,2)-(0,3)-(1,3)-(1,4)-(0,5)-(1,5)` with 1 true eye at `(0, 4)` and `(0, 2)` blocked by `B(0, 1)` + `W(1, 1)` + `W(0, 0)` + `W(2, 1)`:
                # Let's check `(0, 2)` in `board.py`!!
                # Neighbors of `(0, 2)` are `(0,1)=B, (0,3)=B, (1,2)=B` -> ALL 3 are `B`!
                # Diagonals of `(0, 2)` are `(1,1)=W` and `(1,3)=B` -> `friendly_diag = 1 != 2` -> `_is_true_single_eye` returns `False` -> **`(0, 2)` is classified in `grp.false_eyes`!**
                # Meanwhile `(0, 4)` has `(1,3)=B, (1,5)=B` -> **`(0, 4)` is classified in `grp.true_eyes` (`len=1`)!**
                # So `grp` at `(1, 2)` has **1 true eye (`(0, 4)`) and 1 false eye (`(0, 2)`)** -> IT IS NOT TWO-EYE ALIVE (`단일 진짜 집 + 1 옥집 = 미생/죽음 위기`)!!
                patch = [
                    ("B", 0, 1),
                    ("B", 0, 3), ("B", 1, 2), ("B", 1, 3), ("B", 1, 4), ("B", 1, 5), ("B", 0, 5),
                    ("W", 0, 0), ("W", 1, 0), ("W", 1, 1), ("W", 2, 1), ("W", 2, 2), ("W", 2, 3), ("W", 2, 4), ("W", 2, 5), ("W", 1, 6), ("W", 0, 6),
                ]
                mapped, mp = _map_patch_coords(patch, 3, 7, size, rng, edge_anchored=True)
                g_col = next(c for c, br, bc in mapped if (br, bc) == mp[(1, 2)])
                board = GoBoard(size=size, to_play=opponent_of(g_col))
                for col, br, bc in mapped:
                    board.add_initial_stone(col, rc_to_gtp(br, bc, size))
                anchor = rc_to_gtp(*mp[(1, 2)], size)
                grp = board.get_group(anchor)
                if grp is None or len(grp.true_eyes) >= 2 or len(grp.false_eyes) < 1:
                    continue
                g_ko = "흑" if g_col == "B" else "백"
                return _make_record(
                    skill_id="S1_EYES_SNAPBACK",
                    rank="21~20급",
                    board=board,
                    question=f"`{anchor}` {g_ko}돌 그룹({len(grp.stones)}점)은 진짜 두 집을 갖춘 완생입니까, 옥집이 섞인 미생입니까?",
                    explanation=f"`{anchor}` {g_ko}돌은 `{grp.false_eyes[0]}` 자리가 대각선 약점 때문에 메워지는 **옥집**이므로 진짜 집이 1개뿐인 미완생 형태입니다.",
                    answer_tag="옥집",
                    ground_truth={"status": "옥집", "true_eyes": grp.true_eyes, "false_eyes": grp.false_eyes},
                    marker_a=anchor,
                )

        else:  # snapback (환격)
            # Edge-anchored snapback verified earlier:
            # W1: (0,1), (1,1), (1,2), (2,2)? Wait let's use exact edge c=0 / dr=0 edge-anchored!
            # Using edge_anchored=True where dr=0 is board edge:
            # W1: (0,1), (1,1), (1,2), (2,2) + W2: (0,3), (1,3)
            # Empty: (0,2) [W's liberty], (1,2)? No:
            # Earlier exact trace (on c=0 edge, swapped to dr=0 edge here!):
            # W1: (0,1), (1,1), (2,1), (2,2) | W2: (0,3), (1,3) | Empty: (0,2), (1,2)
            # Wait: check playing B at (1,2): neighbors are (0,2)=EMPTY, (1,1)=W1, (2,2)=W1, (1,3)=W2 -> 1 lib (0,2)!
            # B outer wall: (0,0), (1,0), (2,0), (3,1), (3,2), (2,3), (1,4), (0,4)
            patch = [
                ("W", 0, 1), ("W", 1, 1), ("W", 2, 1), ("W", 2, 2),
                ("W", 0, 3), ("W", 1, 3),
                ("B", 0, 0), ("B", 1, 0), ("B", 2, 0),
                ("B", 3, 1), ("B", 3, 2), ("B", 2, 3),
                ("B", 1, 4), ("B", 0, 4),
            ]
            mapped, mp = _map_patch_coords(patch, 4, 5, size, rng, edge_anchored=True)
            mover = next(c for c, br, bc in mapped if (br, bc) == mp[(0, 0)])
            board = GoBoard(size=size, to_play=mover)
            for col, br, bc in mapped:
                board.add_initial_stone(col, rc_to_gtp(br, bc, size))
            snaps = find_snapback_moves(board, mover)
            if not snaps:
                continue
            target_gtp = snaps[0]["move"]
            m_ko = "흑" if mover == "B" else "백"
            o_ko = "백" if mover == "B" else "흑"
            return _make_record(
                skill_id="S1_EYES_SNAPBACK",
                rank="21~20급",
                board=board,
                question=f"{m_ko} 차례입니다. 스스로 단수에 들어갔다가 {o_ko}이 따내면 되따내는 **환격** 맥점은 어디입니까?",
                explanation=(
                    f"`{target_gtp}`로 먼저 단수를 치면 {o_ko}이 `{snaps[0]['opponent_capture']}`로 한 점을 따내더라도 "
                    f"곧바로 `{target_gtp}`를 되따내어 {o_ko} {snaps[0]['recaptured_count']}점을 한꺼번에 잡는 **환격**이 성립합니다."
                ),
                answer_tag=target_gtp,
                ground_truth={"status": "환격", "move": target_gtp, "recaptured_count": snaps[0]["recaptured_count"]},
                valid_alternatives=sorted({s["move"] for s in snaps}),
                target_move=target_gtp,
            )
    raise RuntimeError("Failed to generate S1_EYES_SNAPBACK sample")


_SKILL_GENERATORS = {
    "S1_LIBERTY": _gen_liberty,
    "S1_CAPTURE_ESCAPE": _gen_capture_escape,
    "S1_LEGALITY_KO": _gen_legality_ko,
    "S1_CONNECT_CUT": _gen_connect_cut,
    "S1_DOUBLE_ATARI": _gen_double_atari,
    "S1_SHAPE_CHOICE": _gen_shape_choice,
    "S1_LADDER": _gen_ladder,
    "S1_EYES_SNAPBACK": _gen_eyes_snapback,
}


def generate_stage1_dataset(
    count: int = 800,
    seed: int = 42,
    board_sizes: tuple[int, ...] = (9, 19),
    skills: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate a balanced, symbolically verified Stage 1 (30급→20급) curriculum dataset."""
    rng = random.Random(seed)
    active_skills = skills or [s[0] for s in STAGE1_SKILLS]
    items: list[dict[str, Any]] = []

    for idx in range(count):
        skill_id = active_skills[idx % len(active_skills)]
        size = board_sizes[(idx // len(active_skills)) % len(board_sizes)]
        gen_fn = _SKILL_GENERATORS[skill_id]
        rec = gen_fn(size, rng)
        rec["id"] = f"s1_{seed}_{idx:06d}_{skill_id.lower()}"
        items.append(rec)

    rng.shuffle(items)
    return items
