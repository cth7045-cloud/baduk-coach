"""Board and KataGo ownership heatmap PNG renderer with region cropping and textbook diagram styles."""

from __future__ import annotations

import base64
from io import BytesIO
import math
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

EMPTY_VAL = 0


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arialbd.ttf", "arial.ttf", "malgunbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _load_korean_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a Hangul-capable bold font across Windows and Linux."""
    candidates = (
        "malgunbd.ttf",
        "C:/Windows/Fonts/malgunbd.ttf",
        "malgun.ttf",
        "C:/Windows/Fonts/malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return _load_font(size)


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
    """Renders GoBoard + optional ownership heatmap, weak-group rings, variations, and textbook diagrams."""

    def __init__(self, cell_px: int = 44, margin_px: int = 38) -> None:
        self.cell_px = cell_px
        self.margin_px = margin_px
        self.font_coord = _load_font(14)
        self.font_stone = _load_font(15)
        self.font_badge = _load_font(11)
        self.font_legend = _load_font(13)
        self.font_caption_ko = _load_korean_font(18)

    def _compute_crop_window(
        self,
        board: GoBoard,
        region: str | dict[str, Any] | None,
        variation: list[str] | None,
        markers: dict[str, str] | None,
        weak_groups: list[dict[str, Any]] | None,
        crop_padding: int,
        extra_coords: list[str] | None = None,
    ) -> tuple[int, int, int, int]:
        n = board.size
        if not region:
            return 0, n - 1, 0, n - 1

        if isinstance(region, str) and region.strip().lower() == "auto":
            focus_rcs: list[tuple[int, int]] = []
            for mv in extra_coords or []:
                rc = gtp_to_rc(mv, n)
                if rc:
                    focus_rcs.append(rc)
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
            # Snap to board edge when very close so textbook corner diagrams look natural
            if r0 <= 2:
                r0 = 0
            if r1 >= n - 3:
                r1 = n - 1
            if c0 <= 2:
                c0 = 0
            if c1 >= n - 3:
                c1 = n - 1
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

    def compute_shared_window(
        self,
        board: GoBoard,
        coords: list[str],
        region: str | dict[str, Any] | None = "auto",
        crop_padding: int = 2,
    ) -> tuple[int, int, int, int]:
        """Compute one shared (r_min, r_max, c_min, c_max) window covering all coordinates across diagrams."""
        reg = region or "auto"
        return self._compute_crop_window(
            board=board,
            region=reg,
            variation=None,
            markers=None,
            weak_groups=None,
            crop_padding=crop_padding,
            extra_coords=coords,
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
        style: str = "standard",
        caption: str | None = None,
        triangle_markers: list[str] | None = None,
        circle_markers: list[str] | None = None,
        fixed_bounds: tuple[int, int, int, int] | None = None,
        show_coords: bool | None = None,
    ) -> dict[str, Any]:
        """Render the board (or cropped region) to PNG and return structured metadata."""
        style_l = (style or "standard").lower()
        is_textbook = style_l == "textbook"
        overlay_l = (overlay or "none").lower()
        show_own = overlay_l in {"ownership", "ownership+variation", "all"} and ownership is not None
        show_weak = overlay_l in {"weak_groups", "all"} and bool(weak_groups)
        show_var = overlay_l in {"variation", "ownership+variation", "all"} and bool(variation)
        render_coords = True if show_coords is None else bool(show_coords)

        if fixed_bounds is not None:
            r_min, r_max, c_min, c_max = fixed_bounds
            r_min = max(0, min(board.size - 1, int(r_min)))
            r_max = max(r_min, min(board.size - 1, int(r_max)))
            c_min = max(0, min(board.size - 1, int(c_min)))
            c_max = max(c_min, min(board.size - 1, int(c_max)))
        else:
            r_min, r_max, c_min, c_max = self._compute_crop_window(
                board, region, variation, markers, weak_groups, crop_padding
            )

        rows = r_max - r_min + 1
        cols = c_max - c_min + 1
        cp = self.cell_px
        m = self.margin_px
        show_legend = (
            (show_own or show_weak or ((not is_textbook) and (show_var or bool(markers))))
        )
        legend_h = 34 if show_legend else 0
        caption_h = 44 if caption else 0

        board_w = m * 2 + (cols - 1) * cp
        board_h = m * 2 + (rows - 1) * cp
        width = board_w
        height = board_h + legend_h + caption_h

        board_bg = (238, 198, 134, 255) if is_textbook else (226, 180, 109, 255)
        img = Image.new("RGBA", (width, height), board_bg)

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

        # Clean white footer strip for textbook caption
        if caption_h > 0:
            draw.rectangle([0, height - caption_h, width, height], fill=(255, 255, 255, 255))

        # 2. Grid lines
        grid_color = (42, 30, 16, 255)
        for r in range(r_min, r_max + 1):
            x0, y = xy_of(r, c_min)
            x1, _ = xy_of(r, c_max)
            w = 2 if r in (0, board.size - 1) else 1
            draw.line([(x0, y), (x1, y)], fill=grid_color, width=w)
        for c in range(c_min, c_max + 1):
            x, y0 = xy_of(r_min, c)
            _, y1 = xy_of(r_max, c)
            w = 2 if c in (0, board.size - 1) else 1
            draw.line([(x, y0), (x, y1)], fill=grid_color, width=w)

        # 3. Hoshi star points
        for hr, hc in _hoshi_points(board.size):
            if r_min <= hr <= r_max and c_min <= hc <= c_max:
                hx, hy = xy_of(hr, hc)
                draw.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=(40, 28, 16, 255))

        # 4. Coordinates along all 4 edges of the board area
        if render_coords:
            for c in range(c_min, c_max + 1):
                lbl = GTP_COLS[c]
                x, _ = xy_of(r_min, c)
                draw.text((x, 12), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")
                draw.text((x, board_h - 12), lbl, fill=(40, 25, 12, 255), font=self.font_coord, anchor="mm")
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
                    draw.ellipse(
                        [x - rad, y - rad, x + rad, y + rad],
                        fill=(24, 24, 27, 255),
                        outline=(60, 60, 68, 255),
                    )
                else:
                    draw.ellipse(
                        [x - rad, y - rad, x + rad, y + rad],
                        fill=(252, 251, 247, 255),
                        outline=(45, 45, 45, 255),
                        width=2,
                    )

        # Last move indicator (suppressed in textbook mode if triangle_markers handles it)
        if board.move_history and not (is_textbook and triangle_markers):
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
                mv_norm = str(mv).strip()
                if mv_norm.lower() == "pass":
                    cur_color = "W" if cur_color == "B" else "B"
                    continue
                rc = gtp_to_rc(mv_norm, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    vx, vy = xy_of(rc[0], rc[1])
                    if cur_color == "B":
                        fill_col = (24, 24, 27, 255) if is_textbook else (28, 28, 34, 235)
                        out_col = (55, 55, 62, 255) if is_textbook else (80, 180, 255, 255)
                        draw.ellipse([vx - rad, vy - rad, vx + rad, vy + rad], fill=fill_col, outline=out_col, width=2)
                        txt_col = (250, 250, 250, 255)
                    else:
                        fill_col = (252, 251, 247, 255) if is_textbook else (248, 248, 244, 235)
                        out_col = (34, 34, 34, 255) if is_textbook else (240, 100, 40, 255)
                        draw.ellipse([vx - rad, vy - rad, vx + rad, vy + rad], fill=fill_col, outline=out_col, width=2)
                        txt_col = (18, 18, 18, 255)
                    draw.text((vx, vy), str(idx), fill=txt_col, font=self.font_stone, anchor="mm")
                cur_color = "W" if cur_color == "B" else "B"

        # 8. Textbook markers: △ (triangle_markers) and ◎ (circle_markers)
        if triangle_markers:
            tr = max(7, int(rad * 0.56))
            for mv in triangle_markers:
                rc = gtp_to_rc(mv, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    tx, ty = xy_of(rc[0], rc[1])
                    stone_val = board.grid[rc[0]][rc[1]]
                    if stone_val == BLACK:
                        t_col = (250, 250, 250, 255)
                    elif stone_val == WHITE:
                        t_col = (24, 24, 24, 255)
                    else:
                        t_col = (38, 24, 12, 255)
                        draw.ellipse([tx - tr - 1, ty - tr - 1, tx + tr + 1, ty + tr + 1], fill=board_bg)
                    pts = [
                        (tx, ty - tr + 1),
                        (tx - int(tr * 0.866), ty + int(tr * 0.55)),
                        (tx + int(tr * 0.866), ty + int(tr * 0.55)),
                    ]
                    draw.polygon(pts, outline=t_col, width=2)

        if circle_markers:
            cr1 = max(7, int(rad * 0.62))
            cr2 = max(4, int(rad * 0.34))
            for mv in circle_markers:
                rc = gtp_to_rc(mv, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    cx, cy = xy_of(rc[0], rc[1])
                    stone_val = board.grid[rc[0]][rc[1]]
                    c_col = (250, 250, 250, 255) if stone_val == BLACK else (24, 24, 24, 255)
                    if stone_val == EMPTY_VAL:
                        draw.ellipse([cx - cr1 - 1, cy - cr1 - 1, cx + cr1 + 1, cy + cr1 + 1], fill=board_bg)
                    draw.ellipse([cx - cr1, cy - cr1, cx + cr1, cy + cr1], outline=c_col, width=2)
                    draw.ellipse([cx - cr2, cy - cr2, cx + cr2, cy + cr2], outline=c_col, width=2)

        # 9. Named markers (e.g., A vs B comparison)
        if markers:
            palette = [(18, 130, 230, 255), (220, 50, 47, 255), (34, 160, 70, 255), (155, 60, 195, 255)]
            for idx, (label, mv) in enumerate(markers.items()):
                rc = gtp_to_rc(mv, board.size)
                if rc and r_min <= rc[0] <= r_max and c_min <= rc[1] <= c_max:
                    mx, my = xy_of(rc[0], rc[1])
                    if is_textbook:
                        stone_val = board.grid[rc[0]][rc[1]]
                        if stone_val == BLACK:
                            draw.text((mx, my), str(label)[:3], fill=(250, 250, 250, 255), font=self.font_stone, anchor="mm")
                        elif stone_val == WHITE:
                            draw.text((mx, my), str(label)[:3], fill=(22, 22, 22, 255), font=self.font_stone, anchor="mm")
                        else:
                            kr = int(rad * 0.72)
                            draw.ellipse([mx - kr, my - kr, mx + kr, my + kr], fill=board_bg)
                            draw.text((mx, my), str(label)[:3], fill=(24, 18, 12, 255), font=self.font_stone, anchor="mm")
                    else:
                        col = palette[idx % len(palette)]
                        draw.ellipse(
                            [mx - rad + 3, my - rad + 3, mx + rad - 3, my + rad - 3],
                            fill=col,
                            outline=(255, 255, 255, 255),
                            width=2,
                        )
                        draw.text((mx, my), str(label)[:3], fill=(255, 255, 255, 255), font=self.font_stone, anchor="mm")

        # 10. Legend bar (standard / heatmap mode)
        legend_parts: list[str] = []
        if show_own:
            legend_parts.append("Blue=Black Terr | Red=White Terr")
        if show_weak:
            legend_parts.append("Ring=Weak Group (nL=liberties)")
        if show_var and not is_textbook:
            legend_parts.append("1,2,3=Variation")
        if markers and not is_textbook:
            legend_parts.append(" ".join(f"[{k}]={v}" for k, v in markers.items()))
        legend_text = " | ".join(legend_parts)
        if legend_h > 0:
            draw.rectangle([0, board_h, width, board_h + legend_h], fill=(42, 34, 24, 245))
            draw.text(
                (width // 2, board_h + legend_h // 2),
                legend_text,
                fill=(245, 238, 220, 255),
                font=self.font_legend,
                anchor="mm",
            )

        # 11. Textbook blue caption pill (1도, 2도, 3도, 4도)
        if caption_h > 0 and caption:
            pill_w = min(width - 24, max(88, len(caption) * 20 + 40))
            pill_h = 28
            px0 = (width - pill_w) // 2
            py0 = height - caption_h + (caption_h - pill_h) // 2
            draw.rounded_rectangle(
                [px0, py0, px0 + pill_w, py0 + pill_h],
                radius=6,
                fill=(102, 158, 204, 255),
            )
            draw.text(
                (width // 2, py0 + pill_h // 2),
                str(caption),
                fill=(255, 255, 255, 255),
                font=self.font_caption_ko,
                anchor="mm",
            )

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
            "style": style_l,
            "caption": caption,
            "legend": legend_text,
            "base64_png": b64_str,
        }

    def render_diagram_grid(
        self,
        diagram_paths: list[str | Path],
        output_path: str | Path,
        cols: int = 2,
        bg_color: tuple[int, int, int] = (255, 255, 255),
        pad_px: int = 18,
    ) -> dict[str, Any]:
        """Compose multiple textbook diagram PNGs (<1도>~<4도>) into one clean side-by-side sheet."""
        paths = [Path(p) for p in diagram_paths if Path(p).exists()]
        if not paths:
            raise ValueError("No valid diagram PNG paths provided for render_diagram_grid.")

        imgs = [Image.open(p).convert("RGB") for p in paths]
        try:
            cols_n = max(1, min(int(cols), len(imgs)))
            rows_n = math.ceil(len(imgs) / cols_n)
            cell_w = max(im.width for im in imgs)
            cell_h = max(im.height for im in imgs)

            total_w = pad_px + cols_n * (cell_w + pad_px)
            total_h = pad_px + rows_n * (cell_h + pad_px)
            canvas = Image.new("RGB", (total_w, total_h), bg_color)

            for idx, im in enumerate(imgs):
                r = idx // cols_n
                c = idx % cols_n
                x = pad_px + c * (cell_w + pad_px) + (cell_w - im.width) // 2
                y = pad_px + r * (cell_h + pad_px) + (cell_h - im.height) // 2
                canvas.paste(im, (x, y))

            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(out, format="PNG")
            return {
                "sheet_image_path": str(out.resolve()),
                "width": total_w,
                "height": total_h,
                "diagram_count": len(imgs),
            }
        finally:
            for im in imgs:
                im.close()
