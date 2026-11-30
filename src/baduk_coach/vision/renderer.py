"""Board and KataGo ownership heatmap PNG renderer with region cropping for VLM input."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from baduk_coach.coords import (
    GTP_COLS,
    format_bounds_gtp,
    gtp_to_rc,
    parse_region_bounds,
)
from baduk_coach.core.board import BLACK, WHITE, GoBoard


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arialbd.ttf", "arial.ttf", "malgunbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _hoshi_points(size: int) -> set[tuple[int, int]]:
    if size == 19:
        pts = (3, 9, 15)
    elif size == 13:
        pts = (3, 6, 9)
    elif size == 9:
        pts = (2, 4, 6)
    else:
        return set()
    return {(r, c) for r in pts for c in pts}


class BoardRenderer:
    """Renders GoBoard + optional ownership heatmap, weak-group rings, variations, and markers."""

    def __init__(self, cell_px: int = 44, margin_px: int = 38) -> None:
        self.cell_px = cell_px
        self.margin_px = margin_px
        self.font_coord = _load_font(14)
        self.font_stone = _load_font(15)
        self.font_badge = _load_font(11)
        self.font_legend = _load_font(13)

    def _compute_crop_window(
        self,
        board: GoBoard,
        region: str | dict[str, Any] | None,
        variation: list[str] | None,
        markers: dict[str, str] | None,
        weak_groups: list[dict[str, Any]] | None,
        crop_padding: int,
    ) -> tuple[int, int, int, int]:
        n = board.size
        if not region:
            return 0, n - 1, 0, n - 1

        if isinstance(region, str) and region.strip().lower() == "auto":
            focus_rcs: list[tuple[int, int]] = []
            if variation:
                for mv in variation:
                    rc = gtp_to_rc(mv, n)
                    if rc:
                        focus_rcs.append(rc)
            if markers:
                for mv in markers.values():
                    rc = gtp_to_rc(mv, n)
                    if rc:
                        focus_rcs.append(rc)
            if not focus_rcs and board.move_history:
                rc = gtp_to_rc(board.move_history[-1][1], n)
                if rc:
                    focus_rcs.append(rc)
            if not focus_rcs and weak_groups:
                rc = gtp_to_rc(weak_groups[0]["anchor"], n)
                if rc:
                    focus_rcs.append(rc)
            if not focus_rcs:
                return 0, n - 1, 0, n - 1
            rs = [p[0] for p in focus_rcs]
            cs = [p[1] for p in focus_rcs]
            pad = max(3, crop_padding + 2)
            r0 = max(0, min(rs) - pad)
            r1 = min(n - 1, max(rs) + pad)
            c0 = max(0, min(cs) - pad)
            c1 = min(n - 1, max(cs) + pad)
            # Ensure minimum 7x7 window for context
            if r1 - r0 < 6:
                r0 = max(0, min(r0, n - 7))
                r1 = min(n - 1, r0 + 6)
            if c1 - c0 < 6:
                c0 = max(0, min(c0, n - 7))
                c1 = min(n - 1, c0 + 6)
            return r0, r1, c0, c1

        r0, r1, c0, c1 = parse_region_bounds(region, n)
        return (
            max(0, r0 - crop_padding),
            min(n - 1, r1 + crop_padding),
            max(0, c0 - crop_padding),
            min(n - 1, c1 + crop_padding),
        )

    def render(
        self,
        board: GoBoard,
        output_path: str | Path,
        overlay: str = "none",
        region: str | dict[str, Any] | None = None,
        ownership: list[float] | None = None,
        weak_groups: list[dict[str, Any]] | None = None,
        variation: list[str] | None = None,
        markers: dict[str, str] | None = None,
        crop_padding: int = 2,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        """Render the board (or cropped region) to PNG and return structured metadata."""
        overlay_l = (overlay or "none").lower()
        show_own = overlay_l in {"ownership", "ownership+variation", "all"} and ownership is not None
        show_weak = overlay_l in {"weak_groups", "all"} and bool(weak_groups)
        show_var = overlay_l in {"variation", "ownership+variation", "all"} and bool(variation)

        r_min, r_max, c_min, c_max = self._compute_crop_window(
            board, region, variation, markers, weak_groups, crop_padding
        )
        rows = r_max - r_min + 1
        cols = c_max - c_min + 1
        cp = self.cell_px
        m = self.margin_px
        legend_h = 34 if (show_own or show_weak or show_var or markers) else 0

        width = m * 2 + (cols - 1) * cp
        height = m * 2 + (rows - 1) * cp + legend_h

        img = Image.new("RGBA", (width, height), (226, 180, 109, 255))

        def xy_of(r: int, c: int) -> tuple[int, int]:
            return m + (c - c_min) * cp, m + (r - r_min) * cp

        # 1. Ownership heatmap overlay (underneath grid & stones)
        if show_own and ownership is not None:
            heat = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            hdraw = ImageDraw.Draw(heat)
            half = cp // 2
            for r in range(r_min, r_max + 1):
                for c in range(c_min, c_max + 1):
                    val = float(ownership[r * board.size + c])
                    if abs(val) < 0.08:
                        continue
                    alpha = int(min(170, max(20, abs(val) * 165)))
                    color = (34, 104, 216, alpha) if val > 0 else (220, 60, 50, alpha)
                    x, y = xy_of(r, c)
                    hdraw.rectangle([x - half + 1, y - half + 1, x + half - 1, y + half - 1], fill=color)
            img = Image.alpha_composite(img, heat)

        draw = ImageDraw.Draw(img)

        # 2. Grid lines
        for r in range(r_min, r_max + 1):
            x0, y = xy_of(r, c_min)
            x1, _ = xy_of(r, c_max)
            w = 2 if r in (0, board.size - 1) else 1
            draw.line([(x0, y), (x1, y)], fill=(45, 32, 18, 255), width=w)
        for c in range(c_min, c_max + 1):
            x, y0 = xy_of(r_min, c)
            _, y1 = xy_of(r_max, c)
            w = 2 if c in (0, board.size - 1) else 1
            draw.line([(x, y0), (x, y1)], fill=(45, 32, 18, 255), width=w)

        # 3. Hoshi star points
        for hr, hc in _hoshi_points(board.size):
            if r_min <= hr <= r_max and c_min <= hc <= c_max:
                hx, hy = xy_of(hr, hc)
                draw.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=(40, 28, 16, 255))

        # 4. Coordinates along all 4 edges
        for c in range(c_min, c_max + 1):
            lbl = GTP_COLS[c]
            x, _ = xy_of(r_min, c)
            draw.text((x, 12), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")
            draw.text((x, height - legend_h - 12), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")
        for r in range(r_min, r_max + 1):
            lbl = str(board.size - r)
            _, y = xy_of(r, c_min)
            draw.text((14, y), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")
            draw.text((width - 14, y), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")

        # 5. Board stones
        rad = int(cp * 0.44)
        for r in range(r_min, r_max + 1):
            for c in range(c_min, c_max + 1):
                v = board.grid[r][c]
                if v == EMPTY_VAL:
                    continue
                x, y = xy_of(r, c)
                if v == BLACK:
                    draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(22, 22, 26, 255), outline=(65, 65, 72, 255))
                else:
                    draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(246, 245, 240, 255), outline=(55, 55, 55, 255), width=2)

        # Last move indicator
        if board.move_history:
            last_color, last_gtp = board.move_history[-1]
            rc = gtp_to_rc(last_gtp, board.size)
            if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                lx, ly = xy_of(rc[0], rc[1])
                mark_color = (255, 215, 70, 255) if last_color == "B" else (210, 40, 40, 255)
                draw.rectangle([lx - 5, ly - 5, lx + 5, ly + 5], outline=mark_color, width=2)

        # 6. Weak group highlight rings + liberty count
        if show_weak and weak_groups:
            for wg in weak_groups:
                ring_color = (255, 60, 40, 255) if wg["status"] in ("critical", "likely_dead") else (255, 165, 0, 255)
                for gtp in wg["stones"]:
                    rc = gtp_to_rc(gtp, board.size)
                    if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                        wx, wy = xy_of(rc[0], rc[1])
                        draw.ellipse([wx - rad - 3, wy - rad - 3, wx + rad + 3, wy + rad + 3], outline=ring_color, width=3)
                # Anchor badge showing liberty count
                arc = gtp_to_rc(wg["anchor"], board.size)
                if arc and r_min <= arc[0] <= r_max and c_min <= arc[1] <= c_max:
                    ax, ay = xy_of(arc[0], arc[1])
                    badge = f"{wg['liberties']}L"
                    draw.rectangle([ax - 12, ay - rad - 13, ax + 12, ay - rad + 1], fill=ring_color)
                    draw.text((ax, ay - rad - 6), badge, fill=(255, 255, 255, 255), font=self.font_badge, anchor="mm")

        # 7. Variation stones (numbered 1, 2, 3...)
        if show_var and variation:
            cur_color = board.to_play
            for idx, mv in enumerate(variation, start=1):
                rc = gtp_to_rc(mv, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    vx, vy = xy_of(rc[0], rc[1])
                    if cur_color == "B":
                        draw.ellipse([vx - rad, vy - rad, vx + rad, vy + rad], fill=(28, 28, 34, 235), outline=(80, 180, 255, 255), width=2)
                        txt_col = (245, 245, 245, 255)
                    else:
                        draw.ellipse([vx - rad, vy - rad, vx + rad, vy + rad], fill=(248, 248, 244, 235), outline=(240, 100, 40, 255), width=2)
                        txt_col = (20, 20, 20, 255)
                    draw.text((vx, vy), str(idx), fill=txt_col, font=self.font_stone, anchor="mm")
                cur_color = "W" if cur_color == "B" else "B"

        # 8. Named markers (e.g., A vs B comparison)
        if markers:
            palette = [(18, 130, 230, 255), (220, 50, 47, 255), (34, 160, 70, 255), (155, 60, 195, 255)]
            for idx, (label, mv) in enumerate(markers.items()):
                rc = gtp_to_rc(mv, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    mx, my = xy_of(rc[0], rc[1])
                    col = palette[idx % len(palette)]
                    draw.ellipse([mx - rad + 3, my - rad + 3, mx + rad - 3, my + rad - 3], fill=col, outline=(255, 255, 255, 255), width=2)
                    draw.text((mx, my), str(label)[:3], fill=(255, 255, 255, 255), font=self.font_stone, anchor="mm")

        # 9. Legend bar
        legend_parts: list[str] = []
        if show_own:
            legend_parts.append("Blue=Black Terr | Red=White Terr")
        if show_weak:
            legend_parts.append("Ring=Weak Group (nL=liberties)")
        if show_var:
            legend_parts.append("1,2,3=Variation")
        if markers:
            legend_parts.append(" ".join(f"[{k}]={v}" for k, v in markers.items()))
        legend_text = " | ".join(legend_parts)
        if legend_h > 0:
            draw.rectangle([0, height - legend_h, width, height], fill=(42, 34, 24, 245))
            draw.text((width // 2, height - legend_h // 2), legend_text, fill=(245, 238, 220, 255), font=self.font_legend, anchor="mm")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = img.convert("RGB")
        rgb.save(out, format="PNG")

        b64_str: str | None = None
        if include_base64:
            buf = BytesIO()
            rgb.save(buf, format="PNG")
            b64_str = base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "image_path": str(out.resolve()),
            "width": width,
            "height": height,
            "bounds_gtp": format_bounds_gtp(r_min, r_max, c_min, c_max, board.size),
            "overlay": overlay_l,
            "legend": legend_text,
            "base64_png": b64_str,
        }


EMPTY_VAL = 0
