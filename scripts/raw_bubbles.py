"""[LEGACY PROBE] Standalone YOLO11m bubble segmentation probe kept for course history.

Superseded by `manga_translate.detection.BubbleDetector` in `src/manga_translate/`.
Model: anonimkaq4/manga-page-element-segmentation (YOLO11m-seg, trained on MangaSeg / Manga109-s).

Usage:
    uv run scripts/raw_bubbles.py data/open-mantra/images -o out/raw_bubbles
    uv run scripts/raw_bubbles.py page.jpg -o out/raw_bubbles --text-boxes data/open-mantra/annotation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from ultralytics import YOLO

REPO = "anonimkaq4/manga-page-element-segmentation"
SNAPSHOT = "snapshots/yolo11m_1024_synthetic_mangaseg"
BUBBLE_CLASS = "speech_bubble"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Distinct BGR colors cycled per bubble.
PALETTE = [
    (230, 90, 40), (40, 160, 240), (60, 190, 90), (200, 60, 200),
    (30, 200, 220), (240, 160, 30), (120, 90, 230), (90, 210, 170),
]


def load_model() -> YOLO:
    weights = hf_hub_download(REPO, f"{SNAPSHOT}/best.safetensors")
    config = hf_hub_download(REPO, f"{SNAPSHOT}/yolo11m-seg.yaml")
    model = YOLO(config, task="segment")
    model.model.load_state_dict(load_file(weights), strict=True)
    with safe_open(weights, framework="pt", device="cpu") as f:
        model.model.names = {int(k): v for k, v in json.loads(f.metadata()["names"]).items()}
    return model


def load_text_boxes(annotation: Path) -> dict[str, list[dict]]:
    """Map image path (relative to the dataset root) -> Open Mantra text boxes."""
    boxes: dict[str, list[dict]] = {}
    for book in json.loads(annotation.read_text()):
        for page in book["pages"]:
            boxes[page["image_paths"]["ja"]] = page["text"]
    return boxes


def collect_images(inputs: list[Path]) -> list[tuple[Path, str]]:
    """Return (image path, output stem); stems encode the path below each input dir."""
    images: list[tuple[Path, str]] = []
    for p in inputs:
        if p.is_dir():
            for f in sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS):
                images.append((f, "_".join(f.relative_to(p).with_suffix("").parts)))
        else:
            images.append((p, p.stem))
    return images


def simplify_polygon(poly: np.ndarray, max_vertices: int) -> np.ndarray:
    """Reduce a closed polygon to between 3 and `max_vertices` points.

    Binary-searches the Douglas-Peucker epsilon (cv2.approxPolyDP) for the smallest
    tolerance whose result has <= max_vertices points, so the shape stays as faithful
    as possible. Returns an int32 (M, 2) array.
    """
    if max_vertices < 3:
        raise ValueError("max_vertices must be >= 3")
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) <= max_vertices:
        return np.round(pts).astype(np.int32)

    contour = pts.reshape(-1, 1, 2)

    def approx(eps: float) -> np.ndarray:
        return cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)

    lo, hi = 0.0, float(cv2.arcLength(contour, True))
    best = None  # result at the smallest epsilon so far that has 3 <= M <= max_vertices
    for _ in range(40):
        mid = (lo + hi) / 2
        r = approx(mid)
        if len(r) <= max_vertices:
            hi = mid
            if len(r) >= 3:
                best = r
        else:
            lo = mid

    if best is None:  # no epsilon gave a valid polygon: fall back to the convex hull
        hull = cv2.convexHull(pts).reshape(-1, 2)
        if len(hull) < 3:  # degenerate (collinear) input: subsample the raw points
            hull = pts
        if len(hull) > max_vertices:  # evenly spaced subsample, keeps max_vertices (>= 3) points
            hull = hull[np.linspace(0, len(hull) - 1, max_vertices).round().astype(int)]
        best = hull

    return np.round(best).astype(np.int32)


def draw_overlay(image: np.ndarray, bubbles: list[dict], text_boxes: list[dict], alpha: float) -> np.ndarray:
    fill = image.copy()
    for i, b in enumerate(bubbles):
        pts = np.array(b["polygon"], dtype=np.int32)
        cv2.fillPoly(fill, [pts], PALETTE[i % len(PALETTE)])
    out = cv2.addWeighted(fill, alpha, image, 1 - alpha, 0)

    for t in text_boxes:  # reference text regions: thin red rectangles
        cv2.rectangle(out, (t["x"], t["y"]), (t["x"] + t["w"], t["y"] + t["h"]), (0, 0, 255), 1)

    for i, b in enumerate(bubbles):
        color = PALETTE[i % len(PALETTE)]
        pts = np.array(b["polygon"], dtype=np.int32)
        cv2.polylines(out, [pts], True, color, 2)
        for vx, vy in pts:  # editable vertices
            cv2.circle(out, (int(vx), int(vy)), 3, color, -1)
        x, y, _, _ = b["bbox"]
        label = f"#{b['id']} {b['score']:.2f}"
        cv2.putText(out, label, (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
        cv2.putText(out, label, (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="image files or directories")
    ap.add_argument("-o", "--out", type=Path, default=Path("out/raw_bubbles"))
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=0.35, help="overlay opacity")
    ap.add_argument("--text-boxes", type=Path, help="Open Mantra annotation.json to draw reference text boxes")
    ap.add_argument("--max-vertices", type=int, default=20, help="simplify each bubble polygon to at most N vertices (0 disables)")
    args = ap.parse_args()
    if args.max_vertices != 0 and args.max_vertices < 3:
        ap.error("--max-vertices must be 0 or >= 3")

    text_index = load_text_boxes(args.text_boxes) if args.text_boxes else {}
    dataset_root = args.text_boxes.parent.resolve() if args.text_boxes else None

    model = load_model()
    images = collect_images(args.inputs)
    print(f"{len(images)} images")

    for n, (path, stem) in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"skip (unreadable): {path}")
            continue
        result = model(image, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]

        bubbles = []
        if result.masks is not None:
            for cls, score, box, poly in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(), result.masks.xy,
            ):
                if result.names[int(cls)] != BUBBLE_CLASS or len(poly) < 3:
                    continue
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                if args.max_vertices > 0:
                    points = simplify_polygon(np.asarray(poly), args.max_vertices)
                else:
                    points = np.round(poly).astype(int)
                bubbles.append({
                    "id": len(bubbles),
                    "score": round(score, 4),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "polygon": points.tolist(),
                })

        rel = path.resolve().relative_to(dataset_root).as_posix() if dataset_root and path.resolve().is_relative_to(dataset_root) else None
        text_boxes = text_index.get(rel, []) if rel else []

        args.out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / f"{stem}.png"), draw_overlay(image, bubbles, text_boxes, args.alpha))
        (args.out / f"{stem}.json").write_text(json.dumps({
            "image": str(path), "width": image.shape[1], "height": image.shape[0], "bubbles": bubbles,
        }))
        print(f"[{n}/{len(images)}] {path.name}: {len(bubbles)} bubbles")


if __name__ == "__main__":
    main()
