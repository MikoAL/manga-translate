"""[LEGACY PROTOTYPE] Early single-file probe kept for course history.

Superseded by the modular package in `src/manga_translate/` (run via `uv run manga-translate`).
Note: this script retains early prototype heuristics (e.g. INTER_NEAREST LaMa mask resize).

detect bubbles -> classify (solid / complex) -> clean (fill / LaMa) -> OCR
-> DeepSeek (Set-of-Mark page image + OCR + running story summary) -> vertical typesetting.

Usage:
    uv run scripts/prototype.py data/open-mantra/images/tojime_no_siora/ja/00{1..8}.jpg -o out/prototype
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from manga_ocr import MangaOcr
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from raw_bubbles import BUBBLE_CLASS, PALETTE, load_model, simplify_polygon  # noqa: E402

LLM_MODEL = "deepseek-flash"
SOLID_UNIFORMITY = 0.95  # share of non-text pixels that must match the background level
TEXT_CONTRAST = 70  # grey-level distance from the background that counts as ink

# Horizontal punctuation -> vertical presentation forms.
VERTICAL_FORMS = str.maketrans({
    "，": "︐", "、": "︑", "。": "︒", "：": "︓", "；": "︔", "！": "︕", "？": "︖",
    "「": "﹁", "」": "﹂", "『": "﹃", "』": "﹄", "（": "︵", "）": "︶", "(": "︵", ")": "︶",
    "…": "︙", "⋯": "︙", "—": "︱", "ー": "︱", "-": "︱", "～": "︴", "~": "︴", "!": "︕", "?": "︖",
})
NO_COLUMN_START = set("︐︑︒︓︔︕︖﹂﹄︶︙")


# ---------------------------------------------------------------- detection

def detect(model, image: np.ndarray, max_vertices: int) -> list[dict]:
    result = model(image, imgsz=1024, conf=0.25, verbose=False)[0]
    bubbles = []
    if result.masks is None:
        return bubbles
    for cls, score, poly in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.masks.xy):
        if result.names[int(cls)] != BUBBLE_CLASS or len(poly) < 3:
            continue
        bubbles.append({"score": round(score, 3), "polygon": simplify_polygon(poly, max_vertices)})
    # Manga reading order: top-to-bottom in bands, right-to-left within a band.
    band = image.shape[0] / 6
    def key(b):
        x, y, w, h = cv2.boundingRect(b["polygon"])
        return (int((y + h / 2) // band), -(x + w / 2))
    bubbles.sort(key=key)
    for i, b in enumerate(bubbles, 1):
        b["id"] = i
    return bubbles


# ---------------------------------------------------------------- analysis

def analyse(gray: np.ndarray, bubble: dict) -> None:
    """Add background level, text mask and solid/complex kind to the bubble."""
    poly = bubble["polygon"]
    x, y, w, h = cv2.boundingRect(poly)
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    k = max(3, int(0.05 * min(w, h)))
    inner = cv2.erode(mask, np.ones((k, k), np.uint8))
    px = gray[inner > 0]
    if px.size < 50:
        bubble.update(kind="skip", text_mask=None)
        return

    hist = np.convolve(np.bincount(px, minlength=256), np.ones(7), "same")
    peak = int(hist.argmax())
    # Smoothing biases the peak low near 255; refine with the median of pixels around it.
    bg = int(np.median(px[np.abs(px.astype(int) - peak) <= 10]))
    ink = (gray < bg - TEXT_CONTRAST) if bg >= 128 else (gray > bg + TEXT_CONTRAST)
    ink = (ink & (inner > 0)).astype(np.uint8)

    # Drop thin rim pieces (left-over bubble outline) hugging the inner boundary.
    dist = cv2.distanceTransform(inner, cv2.DIST_L2, 3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        comp = labels == i
        if stats[i, cv2.CC_STAT_AREA] < 4 or (dist[comp] < 4).mean() > 0.5:
            ink[comp] = 0

    text_mask = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=3)
    near_text = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=6)
    rest = gray[(inner > 0) & (near_text == 0)]
    uniformity = float((np.abs(rest.astype(int) - bg) <= 12).mean()) if rest.size else 0.0

    ys, xs = np.nonzero(ink)
    text_box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)) if xs.size else None
    bubble.update(
        bg=bg, uniformity=round(uniformity, 3), text_mask=text_mask if xs.size else None,
        text_box=text_box, inner_box=cv2.boundingRect(inner),
        kind="solid" if uniformity >= SOLID_UNIFORMITY else "complex",
    )


# ---------------------------------------------------------------- cleaning

class Lama:
    def __init__(self) -> None:
        path = hf_hub_download("Carve/LaMa-ONNX", "lama_fp32.onnx")
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def inpaint(self, image: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        """Inpaint `mask` inside a square crop around `box` (model input is fixed at 512x512)."""
        H, W = mask.shape
        x, y, w, h = box
        side = int(max(w, h) * 1.5)
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(W, x0 + side), min(H, y0 + side)
        crop, mcrop = image[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        rgb = cv2.cvtColor(cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        m = (cv2.resize(mcrop, (512, 512), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
        out = self.session.run(None, {
            "image": (rgb.astype(np.float32) / 255).transpose(2, 0, 1)[None],
            "mask": m[None, None],
        })[0][0].transpose(1, 2, 0)
        out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        out = cv2.resize(out, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
        result = image.copy()
        sel = mcrop > 0
        result[y0:y1, x0:x1][sel] = out[sel]
        return result


def clean(image: np.ndarray, bubbles: list[dict], lama: Lama) -> np.ndarray:
    out = image.copy()
    for b in bubbles:
        if b.get("text_mask") is None:
            continue
        if b["kind"] == "solid":
            out[b["text_mask"] > 0] = (b["bg"], b["bg"], b["bg"])
        else:
            out = lama.inpaint(out, b["text_mask"], cv2.boundingRect(b["polygon"]))
    return out


# ---------------------------------------------------------------- translation

def marks_image(image: np.ndarray, bubbles: list[dict]) -> np.ndarray:
    """Set-of-Mark: each bubble outlined in its own colour with a large number."""
    out = image.copy()
    for b in bubbles:
        color = PALETTE[(b["id"] - 1) % len(PALETTE)]
        cv2.polylines(out, [b["polygon"]], True, color, 4)
        x, y, w, h = cv2.boundingRect(b["polygon"])
        label = str(b["id"])
        cv2.putText(out, label, (x + 2, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 7)
        cv2.putText(out, label, (x + 2, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    return out


SYSTEM_PROMPT = """You are a professional manga translator. Translate Japanese manga dialogue into natural Traditional Chinese as used in Taiwan (繁體中文，台灣用語). Never use Simplified Chinese or Mainland-specific wording.
Keep each line short enough to fit its speech bubble, keep character names consistent with the story summary, and match each speaker's tone."""

USER_PROMPT = """The image is one manga page. Every text region is outlined in a distinct colour and labelled with a number.
OCR text for each region (it may contain mistakes; use the image to correct them):
{ocr}

Story so far:
{summary}

Return json in exactly this shape:
{{"translations": {{"1": "譯文", "2": "譯文"}}, "page_summary": "一到兩句話描述本頁劇情（繁體中文）", "ocr_issues": [3]}}
"translations" must have one entry per region number. "ocr_issues" lists region numbers whose OCR looked wrong (empty list if none)."""


def translate(client: OpenAI, marked: np.ndarray, bubbles: list[dict], summary: str) -> dict:
    scale = 1400 / max(marked.shape[:2])
    small = cv2.resize(marked, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else marked
    b64 = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
    ocr = "\n".join(f"{b['id']}: {b['ocr']}" for b in bubbles)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        response_format={"type": "json_object"},
        max_tokens=4000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT.format(ocr=ocr, summary=summary or "（故事開頭）")},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]},
        ],
    )
    content = resp.choices[0].message.content or ""
    if not content.strip():
        raise RuntimeError(f"empty LLM response (finish_reason={resp.choices[0].finish_reason})")
    return json.loads(content)


# ---------------------------------------------------------------- typesetting

def find_font() -> tuple[str, int]:
    out = subprocess.run(["fc-match", "Noto Sans CJK TC:style=Bold", "-f", "%{file}\n%{index}"],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0], int(out[1] or 0)


MARGIN_FRAC, MIN_MARGIN = 0.10, 6  # text keeps this distance from the polygon edge
COL_W, ADV = 1.2, 1.05  # column width and character advance, as multiples of font size


def text_area(shape: tuple[int, int], poly: np.ndarray) -> tuple[np.ndarray | None, tuple[float, float] | None]:
    """Polygon shrunk by the margin, and its visual centre (pole of inaccessibility)."""
    _, _, w, h = cv2.boundingRect(poly)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    m = max(MIN_MARGIN, int(MARGIN_FRAC * min(w, h)))
    area = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)))
    if not area.any():
        return None, None
    # The point farthest from every edge ignores tails, unlike the centroid. Average the
    # near-maximum ridge so long ovals get their middle, not an arbitrary ridge point.
    dist = cv2.distanceTransform(area, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(dist >= 0.9 * dist.max())
    return area, (float(xs.mean()), float(ys.mean()))


def column_span(area: np.ndarray, x0: float, x1: float, cy: float) -> tuple[int, int] | None:
    """Vertical run of rows fully inside the area for a column spanning x0..x1."""
    a, b = max(0, int(x0)), min(area.shape[1], int(np.ceil(x1)))
    if b <= a:
        return None
    inside = area[:, a:b].min(axis=1) > 0
    if not inside.any():
        return None
    edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(np.int8), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    for s, e in runs:
        if s <= cy < e:
            return int(s), int(e)
    return None  # a column that cannot pass through the centre is unusable


def fit_vertical(area: np.ndarray, center: tuple[float, float], text: str, max_size: int = 48, min_size: int = 9):
    """Largest font size whose columns, centred on `center`, all fit inside the area."""
    cx, cy = center
    n_chars = len(text)
    for s in range(max_size, min_size - 1, -1):
        colw, adv = s * COL_W, s * ADV
        for n in range(1, n_chars + 1):
            xs = [cx + ((n - 1) / 2 - i) * colw for i in range(n)]  # right to left
            spans = [column_span(area, x - colw / 2, x + colw / 2, cy) for x in xs]
            if any(sp is None for sp in spans):
                break  # columns already wider than the area; more columns won't help
            caps = [int((e - st) / adv) for st, e in spans]
            if min(caps) < 1 or sum(caps) < n_chars:
                continue
            cols = distribute(text, caps)
            # Kinsoku can move characters between columns: re-check that every column
            # is non-empty (keeps the block centred) and still fits its capacity.
            if all(1 <= len(c) <= cap for c, cap in zip(cols, caps)):
                return s, xs, spans, cols
    return None


def distribute(text: str, caps: list[int]) -> list[str]:
    """Split text into even columns (right to left) within each column's capacity, with kinsoku."""
    n = len(text)
    target = -(-n // len(caps))  # ceil: even column lengths
    take = [min(c, target) for c in caps]
    for i in range(len(caps)):  # overflow goes to columns with spare room, rightmost first
        while sum(take) < n and take[i] < caps[i]:
            take[i] += 1
    i, cols = 0, []
    for t in take:
        cols.append(text[i:i + t])
        i += t
    cols[-1] += text[i:]
    for ci in range(1, len(cols)):  # closing punctuation never starts a column
        while cols[ci] and cols[ci][0] in NO_COLUMN_START:
            cols[ci - 1] += cols[ci][0]
            cols[ci] = cols[ci][1:]
    return cols


def typeset(image: np.ndarray, bubbles: list[dict], font_path: str, font_index: int) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for b in bubbles:
        area, center = text_area(image.shape[:2], b["polygon"])
        b["area"], b["center"] = area, center
        text = (b.get("translation") or "").replace("...", "…").replace(" ", "").replace("\n", "")
        if not text or area is None:
            continue
        text = text.translate(VERTICAL_FORMS)
        fit = fit_vertical(area, center, text)
        if fit is None:
            b["typeset_failed"] = True
            continue
        size, xs, spans, cols = fit
        font = ImageFont.truetype(font_path, size, index=font_index)
        fill, stroke = ((0, 0, 0), (255, 255, 255)) if b.get("bg", 255) >= 128 else ((255, 255, 255), (0, 0, 0))
        adv = size * ADV
        block_top = center[1] - max(len(c) for c in cols) * adv / 2  # all columns share one top line
        for x, (st, e), col in zip(xs, spans, cols):
            col_h = len(col) * adv
            top = min(max(block_top, st), e - col_h)  # pushed down/up only if the shape requires it
            for ri, ch in enumerate(col):
                draw.text((x, top + (ri + 0.5) * adv), ch, font=font, fill=fill, anchor="mm",
                          stroke_width=max(1, size // 12), stroke_fill=stroke)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def overlay_image(final: np.ndarray, bubbles: list[dict]) -> np.ndarray:
    """Translated page with polygons (30% fill), editable vertices, text area and centre."""
    fill = final.copy()
    for b in bubbles:
        cv2.fillPoly(fill, [b["polygon"]], PALETTE[(b["id"] - 1) % len(PALETTE)])
    out = cv2.addWeighted(fill, 0.3, final, 0.7, 0)
    for b in bubbles:
        c = PALETTE[(b["id"] - 1) % len(PALETTE)]
        cv2.polylines(out, [b["polygon"]], True, c, 2)
        for p in b["polygon"]:
            cv2.circle(out, (int(p[0]), int(p[1])), 3, c, -1)
        if b.get("area") is not None:
            contours, _ = cv2.findContours(b["area"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, (120, 120, 120), 1)
            cx, cy = (int(v) for v in b["center"])
            cv2.drawMarker(out, (cx, cy), c, cv2.MARKER_CROSS, 10, 2)
        x, y, _, _ = cv2.boundingRect(b["polygon"])
        lab = f"{b['id']} {b['kind']}" + (" FIT-FAIL" if b.get("typeset_failed") else "")
        cv2.putText(out, lab, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
        cv2.putText(out, lab, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
    return out


def kinds_image(image: np.ndarray, bubbles: list[dict]) -> np.ndarray:
    """Green = solid fill, red = complex (LaMa), grey = no text found; text mask in blue."""
    fill = image.copy()
    for b in bubbles:
        color = {"solid": (60, 190, 90), "complex": (40, 40, 230)}.get(b["kind"], (150, 150, 150))
        cv2.fillPoly(fill, [b["polygon"]], color)
    out = cv2.addWeighted(fill, 0.3, image, 0.7, 0)
    for b in bubbles:
        if b.get("text_mask") is not None:
            out[b["text_mask"] > 0] = (out[b["text_mask"] > 0] * 0.4 + np.array([255, 120, 0]) * 0.6).astype(np.uint8)
        x, y, _, _ = cv2.boundingRect(b["polygon"])
        cv2.putText(out, f"{b['id']} u{b.get('uniformity', 0):.2f}", (x, max(12, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="+", type=Path, help="page images, in reading order")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/prototype"))
    ap.add_argument("--max-vertices", type=int, default=20)
    ap.add_argument("--reuse", type=Path, help="log.json from an earlier run: reuse its translations, skip the LLM")
    args = ap.parse_args()
    reused = {e["page"]: e for e in json.loads(args.reuse.read_text())} if args.reuse else {}

    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        sys.exit("DEEPSEEK_API_KEY missing (put it in .env)")
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    t = time.time()
    detector, lama, ocr = load_model(), Lama(), MangaOcr()
    font_path, font_index = find_font()
    print(f"models loaded in {time.time() - t:.1f}s")

    args.out.mkdir(parents=True, exist_ok=True)
    summary = ""
    log = []
    for page in args.pages:
        image = cv2.imread(str(page))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        stem = f"{page.parts[-3]}_{page.stem}" if len(page.parts) >= 3 else page.stem
        times = {}

        t = time.time(); bubbles = detect(detector, image, args.max_vertices); times["detect"] = time.time() - t
        t = time.time()
        for b in bubbles:
            analyse(gray, b)
        times["analyse"] = time.time() - t

        t = time.time(); cleaned = clean(image, bubbles, lama); times["clean"] = time.time() - t

        t = time.time()
        for b in bubbles:
            x, y, w, h = cv2.boundingRect(b["polygon"])
            crop = image[max(0, y):y + h, max(0, x):x + w]
            b["ocr"] = ocr(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        times["ocr"] = time.time() - t

        marked = marks_image(image, bubbles)
        t = time.time()
        if str(page) in reused:
            prev = reused[str(page)]
            result = {"translations": {str(x["id"]): x["translation"] for x in prev["bubbles"]},
                      "page_summary": prev["page_summary"], "ocr_issues": prev["ocr_issues"]}
        elif bubbles:
            result = translate(client, marked, bubbles, summary)
        else:
            result = {"translations": {}, "page_summary": "", "ocr_issues": []}
        times["llm"] = time.time() - t
        for b in bubbles:
            b["translation"] = result["translations"].get(str(b["id"]), "")
        if result.get("page_summary"):
            summary = (summary + "\n" + result["page_summary"]).strip()

        t = time.time(); final = typeset(cleaned, bubbles, font_path, font_index); times["typeset"] = time.time() - t

        cv2.imwrite(str(args.out / f"{stem}_1_kinds.png"), kinds_image(image, bubbles))
        cv2.imwrite(str(args.out / f"{stem}_2_marks.jpg"), marked)
        cv2.imwrite(str(args.out / f"{stem}_3_clean.png"), cleaned)
        cv2.imwrite(str(args.out / f"{stem}_4_final.png"), final)
        cv2.imwrite(str(args.out / f"{stem}_5_overlay.png"), overlay_image(final, bubbles))
        kinds = {k: sum(b["kind"] == k for b in bubbles) for k in ("solid", "complex", "skip")}
        log.append({"page": str(page), "times": {k: round(v, 2) for k, v in times.items()}, "kinds": kinds,
                    "ocr_issues": result.get("ocr_issues", []), "page_summary": result.get("page_summary", ""),
                    "bubbles": [{**{k: b.get(k) for k in ("id", "kind", "uniformity", "bg", "ocr", "translation")},
                                 "polygon": b["polygon"].tolist()} for b in bubbles]})
        print(f"{stem}: {len(bubbles)} bubbles {kinds} | " + " ".join(f"{k} {v:.1f}s" for k, v in times.items()))

    (args.out / "log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1))
    (args.out / "summary.txt").write_text(summary)


if __name__ == "__main__":
    main()
