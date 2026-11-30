"""SGF parser with full property escaping, variation tree, and commentary extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from baduk_coach.coords import rc_to_gtp, sgf_to_rc
from baduk_coach.core.board import GoBoard, opponent_of


@dataclass
class SGFNode:
    properties: dict[str, list[str]] = field(default_factory=dict)
    children: list[SGFNode] = field(default_factory=list)
    parent: SGFNode | None = None

    def get(self, key: str, default: str | None = None) -> str | None:
        vals = self.properties.get(key)
        if not vals:
            return default
        return vals[0]

    def get_list(self, key: str) -> list[str]:
        return list(self.properties.get(key, []))

    @property
    def comment(self) -> str:
        return self.get("C", "") or ""

    @property
    def move_color_and_coord(self) -> tuple[str, str] | None:
        if "B" in self.properties:
            return "B", self.properties["B"][0]
        if "W" in self.properties:
            return "W", self.properties["W"][0]
        return None


@dataclass
class SGFGame:
    root: SGFNode
    board_size: int = 19
    komi: float = 6.5
    rules: str = "korean"
    black_player: str = ""
    white_player: str = ""
    black_rank: str = ""
    white_rank: str = ""
    result: str = ""

    def mainline(self) -> list[SGFNode]:
        """Return mainline nodes starting from root (root is index 0)."""
        nodes: list[SGFNode] = []
        cur: SGFNode | None = self.root
        while cur is not None:
            nodes.append(cur)
            cur = cur.children[0] if cur.children else None
        return nodes


def _parse_sgf_tree(text: str, pos: int, parent: SGFNode | None = None) -> tuple[SGFNode | None, int]:
    """Parse one SGF GameTree starting at '('."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n or text[pos] != "(":
        raise ValueError(f"Expected '(' at position {pos}")
    pos += 1

    first_node: SGFNode | None = None
    cur_node: SGFNode | None = parent

    while pos < n:
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n:
            break
        ch = text[pos]
        if ch == ")":
            pos += 1
            return first_node, pos
        if ch == ";":
            pos += 1
            node = SGFNode(parent=cur_node)
            if cur_node is not None:
                cur_node.children.append(node)
            if first_node is None:
                first_node = node
            cur_node = node

            # Parse properties until ';', '(', or ')'
            while pos < n:
                while pos < n and text[pos].isspace():
                    pos += 1
                if pos >= n or text[pos] in ";()":
                    break
                key_start = pos
                while pos < n and text[pos].isalpha():
                    pos += 1
                key = text[key_start:pos].upper()
                if not key:
                    pos += 1
                    continue
                values: list[str] = []
                while pos < n:
                    while pos < n and text[pos].isspace():
                        pos += 1
                    if pos >= n or text[pos] != "[":
                        break
                    pos += 1
                    buf: list[str] = []
                    while pos < n:
                        c = text[pos]
                        if c == "\\":
                            if pos + 1 < n:
                                buf.append(text[pos + 1])
                                pos += 2
                                continue
                        if c == "]":
                            pos += 1
                            break
                        buf.append(c)
                        pos += 1
                    values.append("".join(buf))
                if values:
                    node.properties.setdefault(key, []).extend(values)
        elif ch == "(":
            _, pos = _parse_sgf_tree(text, pos, parent=cur_node)
        else:
            pos += 1

    return first_node, pos


def _normalize_rules(raw_rules: str | None) -> str:
    if not raw_rules:
        return "korean"
    s = raw_rules.strip().lower()
    if "japan" in s:
        return "japanese"
    if "chin" in s:
        return "chinese"
    if "aga" in s:
        return "aga"
    if "tromp" in s:
        return "tromp-taylor"
    if "kor" in s:
        return "korean"
    return "korean"


def parse_sgf(text: str) -> SGFGame:
    """Parse an SGF string into an SGFGame."""
    idx = text.find("(")
    if idx == -1:
        raise ValueError("No SGF GameTree '(' found in text")
    root, _ = _parse_sgf_tree(text, idx, parent=None)
    if root is None:
        raise ValueError("Empty SGF tree")

    sz_str = root.get("SZ", "19") or "19"
    try:
        board_size = int(sz_str.split(":")[0])
    except ValueError:
        board_size = 19

    km_str = root.get("KM", "6.5") or "6.5"
    try:
        komi = float(km_str)
    except ValueError:
        komi = 6.5

    return SGFGame(
        root=root,
        board_size=board_size,
        komi=komi,
        rules=_normalize_rules(root.get("RU")),
        black_player=root.get("PB", "") or "",
        white_player=root.get("PW", "") or "",
        black_rank=root.get("BR", "") or "",
        white_rank=root.get("WR", "") or "",
        result=root.get("RE", "") or "",
    )


def load_sgf(path: str | Path) -> SGFGame:
    """Load and parse an SGF file using UTF-8 (with cp949/latin-1 fallback)."""
    p = Path(path)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr", "latin-1"):
        try:
            text = raw.decode(enc)
            return parse_sgf(text)
        except UnicodeDecodeError:
            continue
    return parse_sgf(raw.decode("utf-8", errors="replace"))


def _apply_setup_properties(board: GoBoard, node: SGFNode) -> None:
    for sgf_pt in node.get_list("AB"):
        rc = sgf_to_rc(sgf_pt, board.size)
        if rc is not None:
            board.add_initial_stone("B", rc_to_gtp(rc[0], rc[1], board.size))
    for sgf_pt in node.get_list("AW"):
        rc = sgf_to_rc(sgf_pt, board.size)
        if rc is not None:
            board.add_initial_stone("W", rc_to_gtp(rc[0], rc[1], board.size))
    for sgf_pt in node.get_list("AE"):
        rc = sgf_to_rc(sgf_pt, board.size)
        if rc is not None:
            board.remove_initial_stone(rc_to_gtp(rc[0], rc[1], board.size))


def board_at_move(game: SGFGame, move_number: int | None = None) -> tuple[GoBoard, dict[str, Any]]:
    """Replay SGF mainline up to `move_number` (None = end of game).

    Returns (GoBoard, metadata_dict_with_comment_and_next_move).
    """
    nodes = game.mainline()
    root = nodes[0]
    first_player = "B"
    if root.get("PL"):
        first_player = "B" if root.get("PL", "B").upper().startswith("B") else "W"
    elif len(nodes) > 1 and nodes[1].move_color_and_coord:
        first_player = nodes[1].move_color_and_coord[0]

    board = GoBoard(
        size=game.board_size,
        komi=game.komi,
        rules=game.rules,
        to_play=first_player,
    )
    _apply_setup_properties(board, root)

    # Count actual move nodes (nodes with B[...] or W[...], or root if move_number == 0)
    applied_moves = 0
    current_node = root
    target = len(nodes) if move_number is None else max(0, move_number)

    for idx in range(1, len(nodes)):
        if applied_moves >= target:
            break
        node = nodes[idx]
        _apply_setup_properties(board, node)
        mv = node.move_color_and_coord
        if mv is not None:
            color, sgf_coord = mv
            rc = sgf_to_rc(sgf_coord, board.size)
            gtp = "pass" if rc is None else rc_to_gtp(rc[0], rc[1], board.size)
            board.play(color, gtp, allow_out_of_turn=True)
            applied_moves += 1
        current_node = node

    # Peek at next actual move if any
    next_move_gtp: str | None = None
    next_move_color: str | None = None
    next_comment = ""
    for node in nodes:
        if node is current_node:
            if node.children:
                nxt = node.children[0]
                mv = nxt.move_color_and_coord
                if mv:
                    rc = sgf_to_rc(mv[1], board.size)
                    next_move_color = mv[0]
                    next_move_gtp = "pass" if rc is None else rc_to_gtp(rc[0], rc[1], board.size)
                next_comment = nxt.comment
            break

    meta = {
        "move_number": applied_moves,
        "to_play": board.to_play,
        "comment": current_node.comment.strip(),
        "next_move": {"color": next_move_color, "gtp": next_move_gtp} if next_move_gtp else None,
        "next_comment": next_comment.strip(),
        "last_move": board.move_history[-1] if board.move_history else None,
        "black_player": game.black_player,
        "white_player": game.white_player,
        "result": game.result,
    }
    return board, meta


def extract_commented_positions(
    game: SGFGame, min_comment_chars: int = 8
) -> list[dict[str, Any]]:
    """Extract all mainline positions containing human/pro commentary C[...] for corpus creation."""
    nodes = game.mainline()
    results: list[dict[str, Any]] = []
    # Walk incrementally so we only clone once per commented node
    root = nodes[0]
    first_player = "B"
    if root.get("PL"):
        first_player = "B" if root.get("PL", "B").upper().startswith("B") else "W"
    elif len(nodes) > 1 and nodes[1].move_color_and_coord:
        first_player = nodes[1].move_color_and_coord[0]

    board = GoBoard(size=game.board_size, komi=game.komi, rules=game.rules, to_play=first_player)
    _apply_setup_properties(board, root)

    move_num = 0
    for idx, node in enumerate(nodes):
        if idx > 0:
            _apply_setup_properties(board, node)
            mv = node.move_color_and_coord
            if mv is not None:
                rc = sgf_to_rc(mv[1], board.size)
                gtp = "pass" if rc is None else rc_to_gtp(rc[0], rc[1], board.size)
                board.play(mv[0], gtp, allow_out_of_turn=True)
                move_num += 1

        cmt = node.comment.strip()
        if len(cmt) >= min_comment_chars:
            next_mv = None
            if node.children:
                child_mv = node.children[0].move_color_and_coord
                if child_mv:
                    rc = sgf_to_rc(child_mv[1], board.size)
                    next_mv = {
                        "color": child_mv[0],
                        "gtp": "pass" if rc is None else rc_to_gtp(rc[0], rc[1], board.size),
                    }
            results.append(
                {
                    "move_number": move_num,
                    "board": board.clone(),
                    "comment": cmt,
                    "played_move": board.move_history[-1] if board.move_history else None,
                    "next_move": next_mv,
                }
            )
    return results
