"""Coordinate conversions, validation, and 9-region board partitioning.

Orientation convention (matches KataGo Analysis Engine row-major ownership):
- `row = 0` is the TOP edge (`y = size`, e.g., row `19` on a 19x19 board).
- `row = size - 1` is the BOTTOM edge (`y = 1`).
- `col = 0` is the LEFT edge (`A`).
- `col = size - 1` is the RIGHT edge (`T` on 19x19, skipping `'I'`).
"""

from __future__ import annotations

import re
from typing import Any

GTP_COLS = "ABCDEFGHJKLMNOPQRST"  # 'I' is intentionally skipped in GTP

REGION_LABELS_KO = {
    "top_left": "좌상귀",
    "top_side": "상변",
    "top_right": "우상귀",
    "left_side": "좌변",
    "center": "중앙",
    "right_side": "우변",
    "bottom_left": "좌하귀",
    "bottom_side": "하변",
    "bottom_right": "우하귀",
}

REGION_ALIASES = {
    "좌상귀": "top_left",
    "좌상": "top_left",
    "top_left": "top_left",
    "상변": "top_side",
    "top_side": "top_side",
    "우상귀": "top_right",
    "우상": "top_right",
    "top_right": "top_right",
    "좌변": "left_side",
    "left_side": "left_side",
    "중앙": "center",
    "중원": "center",
    "center": "center",
    "우변": "right_side",
    "right_side": "right_side",
    "좌하귀": "bottom_left",
    "좌하": "bottom_left",
    "bottom_left": "bottom_left",
    "하변": "bottom_side",
    "bottom_side": "bottom_side",
    "우하귀": "bottom_right",
    "우하": "bottom_right",
    "bottom_right": "bottom_right",
}

_GTP_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])([A-HJ-Ta-hj-t](?:1[0-9]|[1-9]))(?![A-Za-z0-9_])")
_ALL_COORD_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z](?:0|[1-9][0-9]?))(?![A-Za-z0-9_])")


def is_valid_gtp(gtp: str, size: int = 19) -> bool:
    """Return True if `gtp` is a valid board coordinate or 'pass'."""
    if not isinstance(gtp, str):
        return False
    s = gtp.strip().upper()
    if s == "PASS":
        return True
    if len(s) < 2 or len(s) > 3:
        return False
    col_ch = s[0]
    if col_ch not in GTP_COLS[:size]:
        return False
    if not s[1:].isdigit():
        return False
    row_num = int(s[1:])
    return 1 <= row_num <= size


def gtp_to_rc(gtp: str, size: int = 19) -> tuple[int, int] | None:
    """Convert GTP coordinate (e.g. 'Q16') to 0-indexed (row, col). Returns None for 'pass'."""
    s = gtp.strip().upper()
    if s == "PASS":
        return None
    if not is_valid_gtp(s, size):
        raise ValueError(f"Invalid GTP coordinate {gtp!r} for {size}x{size} board")
    col = GTP_COLS.index(s[0])
    row_num = int(s[1:])
    row = size - row_num
    return row, col


def rc_to_gtp(row: int, col: int, size: int = 19) -> str:
    """Convert 0-indexed (row, col) to GTP coordinate string."""
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"Coordinates ({row}, {col}) out of bounds for {size}x{size}")
    return f"{GTP_COLS[col]}{size - row}"


def sgf_to_rc(sgf_coord: str, size: int = 19) -> tuple[int, int] | None:
    """Convert SGF coordinate (e.g. 'pd') to (row, col). Empty or 'tt' (on 19x19) is pass."""
    s = (sgf_coord or "").strip().lower()
    if not s or (size <= 19 and s == "tt"):
        return None
    if len(s) != 2:
        raise ValueError(f"Invalid SGF coordinate {sgf_coord!r}")
    col = ord(s[0]) - ord("a")
    row = ord(s[1]) - ord("a")
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"SGF coordinate {sgf_coord!r} out of bounds for {size}x{size}")
    return row, col


def rc_to_sgf(row: int, col: int, size: int = 19) -> str:
    """Convert 0-indexed (row, col) to 2-letter SGF coordinate."""
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"Coordinates ({row}, {col}) out of bounds for {size}x{size}")
    return chr(ord("a") + col) + chr(ord("a") + row)


def extract_gtp_coords(text: str, size: int = 19) -> tuple[list[str], list[str]]:
    """Extract (valid_gtp_coords, invalid_coord_tokens) found in free-form text.

    Avoids false positives on English words or common non-Go tokens by only flagging
    letter+number tokens where the letter is A-Z (e.g., I10, U5, A20, Q0).
    """
    valid: list[str] = []
    invalid: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()
    # Skip common Go/tech abbreviations like B1/W2/T4/H1/S2/L1/C3? Careful: C3 is a Go coord, T4 is a GPU!
    ignore_tokens = {"T4", "L1", "L2", "H1", "H2", "H3", "M1", "M2", "S1", "S2", "A100", "H100"}
    for match in _ALL_COORD_CANDIDATE_RE.finditer(text or ""):
        raw = match.group(1).upper()
        if raw in ignore_tokens:
            continue
        # Only inspect tokens that look like Go board coordinates (single letter + 1..2 digits)
        col_ch = raw[0]
        num = int(raw[1:])
        # Filter out e.g. '4K' (starts with digit, already excluded) or 'X99'
        if col_ch in "I" and 1 <= num <= size:
            if raw not in seen_invalid:
                invalid.append(raw)
                seen_invalid.add(raw)
            continue
        if col_ch in GTP_COLS[:size] and 1 <= num <= size:
            if raw not in seen_valid:
                valid.append(raw)
                seen_valid.add(raw)
        elif (col_ch in "IUVWXYZ" or num == 0 or (num > size and num <= 25)) and col_ch != "V":
            # Likely a hallucinated board coordinate such as Q0, D20, U5, I5
            if raw not in seen_invalid:
                invalid.append(raw)
                seen_invalid.add(raw)
    return valid, invalid


def get_region_name(row: int, col: int, size: int = 19) -> str:
    """Partition board into 9 standard sectors: 4 corners, 4 sides, and center."""
    if size >= 13:
        band = 6 if size == 19 else 4
    else:
        band = max(2, size // 3)
    if row < band:
        v = "top"
    elif row >= size - band:
        v = "bottom"
    else:
        v = "mid"

    if col < band:
        h = "left"
    elif col >= size - band:
        h = "right"
    else:
        h = "mid"

    if v == "mid" and h == "mid":
        return "center"
    if v == "mid":
        return f"{h}_side"
    if h == "mid":
        return f"{v}_side"
    return f"{v}_{h}"


def get_region_bounds_rc(region_key: str, size: int = 19) -> tuple[int, int, int, int]:
    """Return (row_min, row_max, col_min, col_max) inclusive for a named region."""
    key = REGION_ALIASES.get(region_key.strip().lower(), region_key.strip().lower())
    if key not in REGION_LABELS_KO:
        raise ValueError(f"Unknown region name: {region_key!r}")
    band = 6 if size == 19 else (4 if size >= 13 else max(2, size // 3))
    mid_lo = max(band - 1, 0)
    mid_hi = min(size - band, size - 1)
    # Give generous 9-line corner / side windows for visual & local reading clarity
    win = 9 if size == 19 else (6 if size >= 13 else size)
    mapping = {
        "top_left": (0, min(win - 1, size - 1), 0, min(win - 1, size - 1)),
        "top_side": (0, min(band, size - 1), mid_lo, mid_hi),
        "top_right": (0, min(win - 1, size - 1), max(size - win, 0), size - 1),
        "left_side": (mid_lo, mid_hi, 0, min(band, size - 1)),
        "center": (max(3, mid_lo - 1), min(size - 4, mid_hi + 1), max(3, mid_lo - 1), min(size - 4, mid_hi + 1)),
        "right_side": (mid_lo, mid_hi, max(size - band - 1, 0), size - 1),
        "bottom_left": (max(size - win, 0), size - 1, 0, min(win - 1, size - 1)),
        "bottom_side": (max(size - band - 1, 0), size - 1, mid_lo, mid_hi),
        "bottom_right": (max(size - win, 0), size - 1, max(size - win, 0), size - 1),
    }
    return mapping[key]


def parse_region_bounds(bounds: str | dict[str, Any], size: int = 19) -> tuple[int, int, int, int]:
    """Parse bounds such as 'K1:T10', 'D4-J10', {'x_min': 'K', ...}, or '우하귀' into (r_min, r_max, c_min, c_max)."""
    if isinstance(bounds, dict):
        if "r_min" in bounds:
            r0, r1 = int(bounds["r_min"]), int(bounds["r_max"])
            c0, c1 = int(bounds["c_min"]), int(bounds["c_max"])
            return max(0, min(r0, r1)), min(size - 1, max(r0, r1)), max(0, min(c0, c1)), min(size - 1, max(c0, c1))
        if "top_left" in bounds and "bottom_right" in bounds:
            r0, c0 = gtp_to_rc(bounds["top_left"], size)  # type: ignore[misc]
            r1, c1 = gtp_to_rc(bounds["bottom_right"], size)  # type: ignore[misc]
            return min(r0, r1), max(r0, r1), min(c0, c1), max(c0, c1)
        x_min = str(bounds.get("x_min", "A")).upper()
        x_max = str(bounds.get("x_max", GTP_COLS[size - 1])).upper()
        y_min = int(bounds.get("y_min", 1))
        y_max = int(bounds.get("y_max", size))
        c0, c1 = GTP_COLS.index(x_min), GTP_COLS.index(x_max)
        r0, r1 = size - max(y_min, y_max), size - min(y_min, y_max)
        return max(0, r0), min(size - 1, r1), max(0, min(c0, c1)), min(size - 1, max(c0, c1))

    s = str(bounds).strip()
    alias_key = REGION_ALIASES.get(s.lower()) or REGION_ALIASES.get(s)
    if alias_key:
        return get_region_bounds_rc(alias_key, size)

    m = re.match(r"^\s*([A-HJ-Ta-hj-t](?:1[0-9]|[1-9]))\s*[:\-~]\s*([A-HJ-Ta-hj-t](?:1[0-9]|[1-9]))\s*$", s)
    if m:
        rc1 = gtp_to_rc(m.group(1), size)
        rc2 = gtp_to_rc(m.group(2), size)
        assert rc1 is not None and rc2 is not None
        return min(rc1[0], rc2[0]), max(rc1[0], rc2[0]), min(rc1[1], rc2[1]), max(rc1[1], rc2[1])

    raise ValueError(f"Could not parse region bounds: {bounds!r}")


def format_bounds_gtp(r_min: int, r_max: int, c_min: int, c_max: int, size: int = 19) -> str:
    """Format (r_min, r_max, c_min, c_max) as 'K1:T10' style GTP rectangle."""
    bl = rc_to_gtp(r_max, c_min, size)
    tr = rc_to_gtp(r_min, c_max, size)
    return f"{bl}:{tr}"
