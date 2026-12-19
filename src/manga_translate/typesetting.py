"""Stage 3: Polygon-aware vertical & horizontal Traditional Chinese typesetting with page-level font consistency."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detection import PALETTE
from .models import Region

# Horizontal punctuation -> vertical presentation forms.
VERTICAL_FORMS = str.maketrans({
    "，": "︐", "、": "︑", "。": "︒", "：": "︓", "；": "︔", "！": "︕", "？": "︖",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "（": "︵", "）": "︶", "(": "︵", ")": "︶",
    "《": "︽", "》": "︾", "〈": "︿", "〉": "﹀", "【": "︻", "】": "︼", "〔": "︹", "〕": "︺",
    "…": "︙", "⋯": "︙", "—": "︱", "─": "︱", "ー": "︱", "-": "︱", "～": "︴", "~": "︴", "!": "︕", "?": "︖",
})
NO_LINE_START_V = set("︐︑︒︓︔︕︖﹂﹄︶︾﹀︼︺︙")
NO_LINE_START_H = set("，、。：；！？）」』》〉】〕…⋯—─～!?.,)")

MARGIN_FRAC = 0.10
MIN_MARGIN = 6
COL_W = 1.2
ADV = 1.05
ROW_H = 1.25

_FALLBACK_CJK_FONTS: tuple[tuple[str, int], ...] = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansTC-Bold.ttf", 0),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
    ("C:/Windows/Fonts/msjhbd.ttc", 0),
    ("C:/Windows/Fonts/msjh.ttc", 0),
)


@lru_cache(maxsize=64)
def _load_font(font_path: str, font_index: int, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(font_path, size, index=font_index)


def find_cjk_font() -> tuple[str, int]:
    """Locate a Traditional Chinese bold font via fontconfig with cross-platform path fallbacks."""
    for query in ("Noto Sans CJK TC:style=Bold", "Noto Sans CJK TC", "Noto Serif CJK TC", "sans-serif"):
        try:
            out = subprocess.run(
                ["fc-match", query, "-f", "%{file}\n%{index}"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.splitlines()
            if out and out[0] and Path(out[0]).exists():
                return out[0], int(out[1] or 0) if len(out) > 1 else 0
        except Exception:
            continue
    for path_str, idx in _FALLBACK_CJK_FONTS:
        if Path(path_str).exists():
            return path_str, idx
    raise RuntimeError("Could not locate a CJK font via fc-match or standard system paths")


def compute_text_area(
    shape: tuple[int, int],
    poly: np.ndarray,
    margin_frac: float = MARGIN_FRAC,
    min_margin: int = MIN_MARGIN,
) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Inset polygon by a margin and find its pole of inaccessibility (visual center)."""
    pts = np.asarray(poly, dtype=np.int32)
    _, _, w, h = cv2.boundingRect(pts)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    m = max(min_margin, int(margin_frac * min(w, h)))
    area = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)))
    if not area.any():
        # Fall back to smaller inset for very tight frameless boxes.
        m2 = max(2, min(min_margin, int(0.04 * min(w, h))))
        area = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m2 + 1, 2 * m2 + 1)))
        if not area.any():
            area = mask
            if not area.any():
                return None, None
    dist = cv2.distanceTransform(area, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(dist >= 0.9 * dist.max())
    return area, (float(xs.mean()), float(ys.mean()))


def _column_span(area: np.ndarray, x0: float, x1: float, cy: float) -> tuple[int, int] | None:
    a, b = max(0, int(x0)), min(area.shape[1], int(np.ceil(x1)))
    if b <= a:
        return None
    inside = area[:, a:b].min(axis=1) > 0
    if not inside.any():
        return None
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        if s <= cy < e:
            return int(s), int(e)
    return None


def _row_span(area: np.ndarray, y0: float, y1: float, cx: float) -> tuple[int, int] | None:
    a, b = max(0, int(y0)), min(area.shape[0], int(np.ceil(y1)))
    if b <= a:
        return None
    inside = area[a:b, :].min(axis=0) > 0
    if not inside.any():
        return None
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        if s <= cx < e:
            return int(s), int(e)
    return None


def _distribute(text: str, caps: list[int], no_start: set[str]) -> list[str]:
    """Split text into balanced lines/columns respecting capacity and kinsoku rules."""
    n = len(text)
    target = -(-n // len(caps))
    take = [min(c, target) for c in caps]
    for i in range(len(caps)):
        while sum(take) < n and take[i] < caps[i]:
            take[i] += 1
    i, chunks = 0, []
    for t in take:
        chunks.append(text[i : i + t])
        i += t
    if chunks:
        chunks[-1] += text[i:]
    for ci in range(1, len(chunks)):
        while chunks[ci] and chunks[ci][0] in no_start:
            chunks[ci - 1] += chunks[ci][0]
            chunks[ci] = chunks[ci][1:]
    return chunks


@dataclass
class LayoutFit:
    orientation: str  # "vertical" or "horizontal"
    size: int
    positions: list[float]  # column x coords (vertical) or row y coords (horizontal)
    spans: list[tuple[int, int]]
    chunks: list[str]


def fit_vertical(
    area: np.ndarray,
    center: tuple[float, float],
    text: str,
    max_size: int = 44,
    min_size: int = 9,
) -> LayoutFit | None:
    """Find largest font size whose right-to-left vertical columns fit inside `area`."""
    cx, cy = center
    explicit = [ln for ln in text.split("\n") if ln]
    if not explicit:
        return None

    # Honor explicit manual line breaks when they fit inside the polygon.
    if len(explicit) > 1:
        n_exp = len(explicit)
        for s in range(max_size, min_size - 1, -1):
            colw, adv = s * COL_W, s * ADV
            xs = [cx + ((n_exp - 1) / 2.0 - i) * colw for i in range(n_exp)]
            spans = [_column_span(area, x - colw / 2.0, x + colw / 2.0, cy) for x in xs]
            if any(sp is None for sp in spans):
                continue
            valid_spans = [sp for sp in spans if sp is not None]
            caps = [int((e - st) / adv) for st, e in valid_spans]
            if all(1 <= len(col) <= cap for col, cap in zip(explicit, caps)):
                return LayoutFit("vertical", s, xs, valid_spans, explicit)

    flat = "".join(explicit)
    n_chars = len(flat)
    for s in range(max_size, min_size - 1, -1):
        colw, adv = s * COL_W, s * ADV
        for n in range(1, n_chars + 1):
            xs = [cx + ((n - 1) / 2.0 - i) * colw for i in range(n)]
            spans = [_column_span(area, x - colw / 2.0, x + colw / 2.0, cy) for x in xs]
            if any(sp is None for sp in spans):
                break
            valid_spans = [sp for sp in spans if sp is not None]
            caps = [int((e - st) / adv) for st, e in valid_spans]
            if min(caps) < 1 or sum(caps) < n_chars:
                continue
            cols = _distribute(flat, caps, NO_LINE_START_V)
            if all(1 <= len(c) <= cap for c, cap in zip(cols, caps)):
                return LayoutFit("vertical", s, xs, valid_spans, cols)
    return None


def fit_horizontal(
    area: np.ndarray,
    center: tuple[float, float],
    text: str,
    max_size: int = 44,
    min_size: int = 9,
) -> LayoutFit | None:
    """Find largest font size whose top-to-bottom horizontal rows fit inside `area`."""
    cx, cy = center
    explicit = [ln for ln in text.split("\n") if ln]
    if not explicit:
        return None

    if len(explicit) > 1:
        n_exp = len(explicit)
        for s in range(max_size, min_size - 1, -1):
            rowh, adv = s * ROW_H, s * ADV
            ys = [cy + (i - (n_exp - 1) / 2.0) * rowh for i in range(n_exp)]
            spans = [_row_span(area, y - rowh / 2.0, y + rowh / 2.0, cx) for y in ys]
            if any(sp is None for sp in spans):
                continue
            valid_spans = [sp for sp in spans if sp is not None]
            caps = [int((e - st) / adv) for st, e in valid_spans]
            if all(1 <= len(row) <= cap for row, cap in zip(explicit, caps)):
                return LayoutFit("horizontal", s, ys, valid_spans, explicit)

    flat = "".join(explicit)
    n_chars = len(flat)
    for s in range(max_size, min_size - 1, -1):
        rowh, adv = s * ROW_H, s * ADV
        for n in range(1, n_chars + 1):
            ys = [cy + (i - (n - 1) / 2.0) * rowh for i in range(n)]
            spans = [_row_span(area, y - rowh / 2.0, y + rowh / 2.0, cx) for y in ys]
            if any(sp is None for sp in spans):
                break
            valid_spans = [sp for sp in spans if sp is not None]
            caps = [int((e - st) / adv) for st, e in valid_spans]
            if min(caps) < 1 or sum(caps) < n_chars:
                continue
            rows = _distribute(flat, caps, NO_LINE_START_H)
            if all(1 <= len(r) <= cap for r, cap in zip(rows, caps)):
                return LayoutFit("horizontal", s, ys, valid_spans, rows)
    return None


def _normalize_text(text: str, vertical: bool) -> str:
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("...", "…")
    lines: list[str] = []
    for line in raw.split("\n"):
        # Remove spaces adjacent to non-ASCII (CJK) characters while keeping spaces between Latin words.
        cleaned = re.sub(r"(?<=[^\x00-\x7f])[ \t]+|[ \t]+(?=[^\x00-\x7f])", "", line.strip())
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        if cleaned:
            lines.append(cleaned)
    joined = "\n".join(lines)
    return joined.translate(VERTICAL_FORMS) if vertical else joined


def _choose_layout(
    area: np.ndarray,
    center: tuple[float, float],
    poly: np.ndarray,
    raw_text: str,
    orientation: str,
    max_size: int = 44,
    min_size: int = 9,
) -> LayoutFit | None:
    _, _, bw, bh = cv2.boundingRect(poly)
    aspect = bw / max(1.0, float(bh))

    if orientation == "horizontal":
        return fit_horizontal(area, center, _normalize_text(raw_text, False), max_size=max_size, min_size=min_size)
    if orientation == "vertical":
        return fit_vertical(area, center, _normalize_text(raw_text, True), max_size=max_size, min_size=min_size)

    # Auto orientation: prefer vertical for Traditional Chinese manga, switch to horizontal for wide/flat boxes.
    v_fit = fit_vertical(area, center, _normalize_text(raw_text, True), max_size=max_size, min_size=min_size)
    if aspect >= 1.65:
        h_fit = fit_horizontal(area, center, _normalize_text(raw_text, False), max_size=max_size, min_size=min_size)
        if h_fit is not None and (v_fit is None or h_fit.size >= v_fit.size * 1.1):
            return h_fit
    if v_fit is None:
        return fit_horizontal(area, center, _normalize_text(raw_text, False), max_size=max_size, min_size=min_size)
    return v_fit


def typeset_page(
    cleaned_image: np.ndarray,
    regions: list[Region],
    font_path: str | None = None,
    font_index: int = 0,
    consistent_size: bool = True,
    max_size: int = 44,
    min_size: int = 9,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray | None, tuple[float, float] | None]]]:
    """Typeset all translated regions onto `cleaned_image`.

    Returns `(final_bgr_image, geometry_by_region_id)` where geometry holds `(inset_area, center)`.
    """
    if font_path is None:
        font_path, font_index = find_cjk_font()

    geom: dict[int, tuple[np.ndarray | None, tuple[float, float] | None]] = {}
    initial_fits: dict[int, LayoutFit | None] = {}

    for r in regions:
        poly = np.asarray(r.polygon, dtype=np.int32)
        area, center = compute_text_area(cleaned_image.shape[:2], poly)
        geom[r.id] = (area, center)
        r.typeset_failed = False
        r.font_size = 0
        raw = (r.translation or "").strip()
        if not raw or area is None or center is None:
            initial_fits[r.id] = None
            continue
        fit = _choose_layout(area, center, poly, raw, r.orientation, max_size=max_size, min_size=min_size)
        initial_fits[r.id] = fit
        if fit is None:
            r.typeset_failed = True

    # Page-level font consistency: softly cap outlier large font sizes relative to page median.
    size_cap = max_size
    if consistent_size:
        fitted_sizes = [f.size for f in initial_fits.values() if f is not None]
        if len(fitted_sizes) >= 3:
            median_s = float(np.median(fitted_sizes))
            target_body = float(np.clip(median_s, 16.0, 32.0))
            size_cap = max(min_size, int(round(target_body * 1.35)))

    pil = Image.fromarray(cv2.cvtColor(cleaned_image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    for r in regions:
        fit = initial_fits.get(r.id)
        area, center = geom[r.id]
        if fit is None or area is None or center is None:
            continue
        if consistent_size and fit.size > size_cap:
            poly = np.asarray(r.polygon, dtype=np.int32)
            refit = _choose_layout(
                area,
                center,
                poly,
                r.translation,
                fit.orientation,
                max_size=size_cap,
                min_size=min_size,
            )
            if refit is not None:
                fit = refit

        r.font_size = fit.size
        r.rendered_orientation = fit.orientation
        font = _load_font(font_path, font_index, fit.size)
        if r.bg_color >= 128:
            fill, stroke = (0, 0, 0), (255, 255, 255)
        else:
            fill, stroke = (255, 255, 255), (0, 0, 0)
        stroke_w = max(1, fit.size // 10 if r.kind == "frameless" else fit.size // 12)
        adv = fit.size * ADV

        if fit.orientation == "vertical":
            block_top = center[1] - max(len(c) for c in fit.chunks) * adv / 2.0
            for x, (st, e), col in zip(fit.positions, fit.spans, fit.chunks):
                col_h = len(col) * adv
                top = min(max(block_top, st), e - col_h)
                for ri, ch in enumerate(col):
                    draw.text(
                        (x, top + (ri + 0.5) * adv),
                        ch,
                        font=font,
                        fill=fill,
                        anchor="mm",
                        stroke_width=stroke_w,
                        stroke_fill=stroke,
                    )
        else:
            for y, (st, e), row in zip(fit.positions, fit.spans, fit.chunks):
                row_w = len(row) * adv
                left = min(max(center[0] - row_w / 2.0, st), e - row_w)
                for ci, ch in enumerate(row):
                    draw.text(
                        (left + (ci + 0.5) * adv, y),
                        ch,
                        font=font,
                        fill=fill,
                        anchor="mm",
                        stroke_width=stroke_w,
                        stroke_fill=stroke,
                    )

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), geom


def render_kinds_overlay(
    image: np.ndarray,
    regions: list[Region],
    text_masks: dict[int, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Color-coded background classification overlay + blue text masks."""
    kind_colors = {
        "solid": (60, 190, 90),
        "screentone": (30, 180, 240),
        "translucent": (40, 40, 230),
        "frameless": (220, 60, 200),
        "skip": (150, 150, 150),
    }
    fill = image.copy()
    for r in regions:
        poly = np.asarray(r.polygon, dtype=np.int32)
        cv2.fillPoly(fill, [poly], kind_colors.get(r.kind, (150, 150, 150)))
    out = cv2.addWeighted(fill, 0.30, image, 0.70, 0)
    for r in regions:
        if text_masks and text_masks.get(r.id) is not None:
            m = text_masks[r.id] > 0
            out[m] = (out[m] * 0.4 + np.array([255, 120, 0]) * 0.6).astype(np.uint8)
        poly = np.asarray(r.polygon, dtype=np.int32)
        x, y, _, _ = cv2.boundingRect(poly)
        label = f"{r.id}:{r.kind}({r.clean_method})"
        cv2.putText(out, label, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 3)
        cv2.putText(out, label, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return out


def render_final_overlay(
    final_image: np.ndarray,
    regions: list[Region],
    geom: dict[int, tuple[np.ndarray | None, tuple[float, float] | None]] | None = None,
) -> np.ndarray:
    """Render polygon boundaries, vertices, inset text areas, centers, and labels over the final page."""
    fill = final_image.copy()
    for r in regions:
        poly = np.asarray(r.polygon, dtype=np.int32)
        cv2.fillPoly(fill, [poly], PALETTE[(r.id - 1) % len(PALETTE)])
    out = cv2.addWeighted(fill, 0.25, final_image, 0.75, 0)
    for r in regions:
        poly = np.asarray(r.polygon, dtype=np.int32)
        color = PALETTE[(r.id - 1) % len(PALETTE)]
        cv2.polylines(out, [poly], True, color, 2)
        for p in poly:
            cv2.circle(out, (int(p[0]), int(p[1])), 3, color, -1)
        if geom and r.id in geom:
            area, center = geom[r.id]
            if area is not None and center is not None:
                contours, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(out, contours, -1, (120, 120, 120), 1)
                cv2.drawMarker(out, (int(center[0]), int(center[1])), color, cv2.MARKER_CROSS, 10, 2)
        x, y, _, _ = cv2.boundingRect(poly)
        flag = " FIT-FAIL" if r.typeset_failed else ""
        orient = "H" if r.rendered_orientation == "horizontal" else "V"
        lab = f"#{r.id} {r.kind} {orient}{r.font_size}{flag}"
        cv2.putText(out, lab, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3)
        cv2.putText(out, lab, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return out
