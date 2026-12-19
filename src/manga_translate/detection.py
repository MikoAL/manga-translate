"""Stage 1: Speech bubble segmentation, frameless text detection, and background classification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from ultralytics import YOLO

from .models import BackgroundKind, Region, default_clean_method

BUBBLE_REPO = "anonimkaq4/manga-page-element-segmentation"
BUBBLE_SNAPSHOT = "snapshots/yolo11m_1024_synthetic_mangaseg"
BUBBLE_CLASS = "speech_bubble"
FRAME_CLASS = "frame"

CTD_REPO = "mayocream/comic-text-detector-onnx"
CTD_FILE = "comic-text-detector.onnx"

PALETTE: list[tuple[int, int, int]] = [
    (230, 90, 40),
    (40, 160, 240),
    (60, 190, 90),
    (200, 60, 200),
    (30, 200, 220),
    (240, 160, 30),
    (120, 90, 230),
    (90, 210, 170),
]

SOLID_UNIFORMITY = 0.93
TEXT_CONTRAST = 70


def simplify_polygon(poly: np.ndarray, max_vertices: int = 20) -> np.ndarray:
    """Reduce a closed polygon to between 3 and `max_vertices` points via binary-searched approxPolyDP."""
    if max_vertices < 3:
        raise ValueError("max_vertices must be >= 3")
    pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    if len(pts) <= max_vertices:
        return np.round(pts).astype(np.int32)

    contour = pts.reshape(-1, 1, 2)

    def approx(eps: float) -> np.ndarray:
        return cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)

    lo, hi = 0.0, float(cv2.arcLength(contour, True))
    best = None
    for _ in range(40):
        mid = (lo + hi) / 2
        r = approx(mid)
        if len(r) <= max_vertices:
            hi = mid
            if len(r) >= 3:
                best = r
        else:
            lo = mid

    if best is None:
        hull = cv2.convexHull(pts).reshape(-1, 2)
        if len(hull) < 3:
            hull = pts
        if len(hull) > max_vertices:
            hull = hull[np.linspace(0, len(hull) - 1, max_vertices).round().astype(int)]
        best = hull

    return np.round(best).astype(np.int32)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Standard greedy NMS on [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thresh]
    return keep


class BubbleDetector:
    """YOLO11m instance segmentation model for manga speech bubbles and panel frames."""

    def __init__(self, local_files_only: bool = False) -> None:
        try:
            weights = hf_hub_download(BUBBLE_REPO, f"{BUBBLE_SNAPSHOT}/best.safetensors", local_files_only=True)
            config = hf_hub_download(BUBBLE_REPO, f"{BUBBLE_SNAPSHOT}/yolo11m-seg.yaml", local_files_only=True)
        except Exception:
            if local_files_only:
                raise
            weights = hf_hub_download(BUBBLE_REPO, f"{BUBBLE_SNAPSHOT}/best.safetensors")
            config = hf_hub_download(BUBBLE_REPO, f"{BUBBLE_SNAPSHOT}/yolo11m-seg.yaml")
        self.model = YOLO(config, task="segment")
        self.model.model.load_state_dict(load_file(weights), strict=True)
        with safe_open(weights, framework="pt", device="cpu") as f:
            self.model.model.names = {int(k): v for k, v in json.loads(f.metadata()["names"]).items()}

    def detect(
        self,
        image: np.ndarray,
        conf: float = 0.25,
        imgsz: int = 1024,
        max_vertices: int = 20,
    ) -> tuple[list[dict[str, Any]], list[list[int]]]:
        """Return (bubbles, frame_bboxes) detected on the page."""
        result = self.model(image, imgsz=imgsz, conf=conf, verbose=False)[0]
        bubbles: list[dict[str, Any]] = []
        frames: list[list[int]] = []
        if result.masks is None:
            return bubbles, frames
        for cls, score, box, poly in zip(
            result.boxes.cls.tolist(),
            result.boxes.conf.tolist(),
            result.boxes.xyxy.tolist(),
            result.masks.xy,
        ):
            name = result.names[int(cls)]
            if name == BUBBLE_CLASS and len(poly) >= 3:
                pts = simplify_polygon(np.asarray(poly), max_vertices) if max_vertices > 0 else np.round(poly).astype(np.int32)
                bubbles.append({
                    "score": round(float(score), 4),
                    "polygon": pts,
                    "source": "bubble",
                })
            elif name == FRAME_CLASS and score >= 0.4:
                x1, y1, x2, y2 = (int(round(v)) for v in box)
                frames.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
        return bubbles, frames


@dataclass
class TextDetectionResult:
    """Outputs of comic-text-detector on a single page."""

    blocks: list[dict[str, Any]]  # each: {"bbox": [x, y, w, h], "score": float}
    seg_mask: np.ndarray  # uint8 (H, W) binary 0/255 mask of text strokes
    seg_prob: np.ndarray  # float32 (H, W) probability map in [0, 1]


class ComicTextDetector:
    """ONNX wrapper for dmMaze/comic-text-detector (frameless text blocks + pixel text segmentation)."""

    def __init__(self, local_files_only: bool = False) -> None:
        try:
            path = hf_hub_download(CTD_REPO, CTD_FILE, local_files_only=True)
        except Exception:
            if local_files_only:
                raise
            path = hf_hub_download(CTD_REPO, CTD_FILE)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def detect(
        self,
        image: np.ndarray,
        conf_thresh: float = 0.45,
        nms_iou: float = 0.45,
        seg_thresh: float = 0.35,
    ) -> TextDetectionResult:
        h, w = image.shape[:2]
        scale = min(1024.0 / w, 1024.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((1024, 1024, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        inp = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

        blk, seg, _det = self.session.run(None, {self.input_name: inp})

        # Decode seg mask back to original image dimensions.
        seg_crop = seg[0, 0, :nh, :nw]
        seg_prob = cv2.resize(seg_crop, (w, h), interpolation=cv2.INTER_LINEAR)
        seg_mask = (seg_prob >= seg_thresh).astype(np.uint8) * 255

        # Decode YOLOv5-style blk detections: [cx, cy, bw, bh, obj, cls0, cls1].
        preds = blk[0]
        obj = preds[:, 4]
        cls_conf = preds[:, 5:].max(axis=1)
        scores = obj * cls_conf
        keep_mask = (obj >= conf_thresh) & (scores >= conf_thresh)
        preds = preds[keep_mask]
        scores = scores[keep_mask]

        blocks: list[dict[str, Any]] = []
        if len(preds) > 0:
            cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
            x1 = np.clip((cx - bw / 2.0) / scale, 0, w)
            y1 = np.clip((cy - bh / 2.0) / scale, 0, h)
            x2 = np.clip((cx + bw / 2.0) / scale, 0, w)
            y2 = np.clip((cy + bh / 2.0) / scale, 0, h)
            boxes = np.stack([x1, y1, x2, y2], axis=1)
            keep = _nms_xyxy(boxes, scores, iou_thresh=nms_iou)
            for idx in keep:
                bx1, by1, bx2, by2 = (int(round(v)) for v in boxes[idx])
                bw_i, bh_i = bx2 - bx1, by2 - by1
                if bw_i < 8 or bh_i < 8:
                    continue
                blocks.append({
                    "bbox": [bx1, by1, bw_i, bh_i],
                    "score": round(float(scores[idx]), 4),
                })

        return TextDetectionResult(blocks=blocks, seg_mask=seg_mask, seg_prob=seg_prob)


def extract_frameless_regions(
    image_shape: tuple[int, int],
    bubbles: list[dict[str, Any]],
    ctd_result: TextDetectionResult,
    overlap_thresh: float = 0.30,
    min_seg_pixels: int = 25,
    pad: int = 6,
) -> list[dict[str, Any]]:
    """Find text blocks from comic-text-detector that lie outside detected speech bubbles."""
    h, w = image_shape
    bubble_union = np.zeros((h, w), dtype=np.uint8)
    for b in bubbles:
        cv2.fillPoly(bubble_union, [np.asarray(b["polygon"], dtype=np.int32)], 255)

    frameless: list[dict[str, Any]] = []
    for blk in ctd_result.blocks:
        x, y, bw, bh = blk["bbox"]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        area = max(1, (x1 - x0) * (y1 - y0))
        overlap = float((bubble_union[y0:y1, x0:x1] > 0).sum()) / area
        if overlap >= overlap_thresh:
            continue
        # Ensure the block actually has segmented text strokes outside bubbles.
        seg_outside = (ctd_result.seg_mask[y0:y1, x0:x1] > 0) & (bubble_union[y0:y1, x0:x1] == 0)
        if int(seg_outside.sum()) < min_seg_pixels:
            continue
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)
        poly = np.array([[px0, py0], [px1, py0], [px1, py1], [px0, py1]], dtype=np.int32)
        frameless.append({
            "score": blk["score"],
            "polygon": poly,
            "source": "frameless",
        })
    return frameless


def _xy_cut_order(boxes: list[tuple[int, int, int, int, int]]) -> list[int]:
    """Order (idx, x1, y1, x2, y2) boxes in Japanese manga reading order via recursive XY-cut."""
    if len(boxes) <= 1:
        return [b[0] for b in boxes]

    # 1) Try a horizontal cut (top-to-bottom): find a gap or minimal-overlap split along Y.
    by_y = sorted(boxes, key=lambda b: (b[2], b[4]))
    running_max_y2 = by_y[0][4]
    for i in range(1, len(by_y)):
        if by_y[i][2] >= running_max_y2 - 8:
            return _xy_cut_order(by_y[:i]) + _xy_cut_order(by_y[i:])
        if by_y[i][4] > running_max_y2:
            running_max_y2 = by_y[i][4]

    # 2) Try a vertical cut (right-to-left): sweep from rightmost x2 toward left.
    by_x = sorted(boxes, key=lambda b: (-b[3], -b[1]))
    running_min_x1 = by_x[0][1]
    for i in range(1, len(by_x)):
        if by_x[i][3] <= running_min_x1 + 8:
            return _xy_cut_order(by_x[:i]) + _xy_cut_order(by_x[i:])
        if by_x[i][1] < running_min_x1:
            running_min_x1 = by_x[i][1]

    # 3) Fallback for overlapping boxes: top-to-bottom by top edge, then right-to-left.
    return [b[0] for b in sorted(boxes, key=lambda b: (b[2], -(b[1] + b[3]) / 2.0))]


def sort_reading_order(
    items: list[dict[str, Any]],
    image_shape: tuple[int, int],
    frames: list[list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Order manga regions in Japanese reading order: panel-aware top-to-bottom, right-to-left."""
    h, _w = image_shape
    if not items:
        return []

    def poly_bbox(item: dict[str, Any]) -> tuple[int, int, int, int]:
        x, y, bw, bh = cv2.boundingRect(np.asarray(item["polygon"], dtype=np.int32))
        return x, y, x + bw, y + bh

    if frames:
        # Assign each item to the smallest containing frame (with 12px margin), or leave unframed.
        frame_items: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(frames))}
        unframed: list[tuple[int, dict[str, Any], tuple[int, int, int, int]]] = []
        for item in items:
            x1, y1, x2, y2 = poly_bbox(item)
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            best_fi = -1
            best_area = float("inf")
            for fi, (fx, fy, fw, fh) in enumerate(frames):
                if fx - 12 <= cx <= fx + fw + 12 and fy - 12 <= cy <= fy + fh + 12:
                    area = float(fw * fh)
                    if area < best_area:
                        best_area = area
                        best_fi = fi
            if best_fi != -1:
                frame_items[best_fi].append(item)
            else:
                unframed.append((len(frames) + len(unframed), item, (x1, y1, x2, y2)))

        # Order frames and unframed regions together in a unified XY-cut layout.
        layout_boxes: list[tuple[int, int, int, int, int]] = []
        for fi, (fx, fy, fw, fh) in enumerate(frames):
            if frame_items[fi]:
                layout_boxes.append((fi, fx, fy, fx + fw, fy + fh))
        unframed_map: dict[int, dict[str, Any]] = {}
        for uid, item, (x1, y1, x2, y2) in unframed:
            layout_boxes.append((uid, x1, y1, x2, y2))
            unframed_map[uid] = item

        ordered_nodes = _xy_cut_order(layout_boxes)
        ordered: list[dict[str, Any]] = []
        for node_id in ordered_nodes:
            if node_id in unframed_map:
                ordered.append(unframed_map[node_id])
            else:
                fx, fy, fw, fh = frames[node_id]
                sub_band = max(1.0, fh / 3.0)
                sub = sorted(
                    frame_items[node_id],
                    key=lambda it: (
                        int(((poly_bbox(it)[1] + poly_bbox(it)[3]) / 2.0 - fy) // sub_band),
                        -(poly_bbox(it)[0] + poly_bbox(it)[2]) / 2.0,
                    ),
                )
                ordered.extend(sub)
        return ordered

    # Fallback when no panel frames were detected: 6 horizontal bands, right-to-left.
    band = max(1.0, h / 6.0)

    def fallback_key(item: dict[str, Any]) -> tuple[int, float]:
        x1, y1, x2, y2 = poly_bbox(item)
        return (int(((y1 + y2) / 2.0) // band), -(x1 + x2) / 2.0)

    return sorted(items, key=fallback_key)


def _estimate_screentone_score(gray: np.ndarray, bg_mask: np.ndarray) -> float:
    """Estimate whether the non-text background is a periodic screentone or smooth gradient.

    Returns a score in [0, 1] combining:
      - high-frequency 2D FFT periodicity (halftone dot grids)
      - linear gradient fit quality (how well a planar ramp explains non-solid variance)
    """
    ys, xs = np.nonzero(bg_mask)
    if ys.size < 64:
        return 0.0
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    patch = gray[y0:y1, x0:x1].astype(np.float32)
    pmask = bg_mask[y0:y1, x0:x1] > 0

    # 1) Linear gradient R^2 on background pixels.
    vals = gray[ys, xs].astype(np.float32)
    var = float(np.var(vals))
    if var < 4.0:
        return 0.0
    xn = (xs - xs.mean()) / (xs.std() + 1e-6)
    yn = (ys - ys.mean()) / (ys.std() + 1e-6)
    design = np.column_stack([np.ones_like(xn), xn, yn])
    coef, *_ = np.linalg.lstsq(design, vals, rcond=None)
    pred = design @ coef
    r2_grad = max(0.0, 1.0 - float(np.mean((vals - pred) ** 2)) / (var + 1e-6))

    # 2) Periodic halftone peak ratio via 2D FFT on residuals inside bounding patch.
    fft_score = 0.0
    if min(patch.shape) >= 24:
        centered = np.zeros_like(patch)
        mean_v = float(vals.mean())
        centered[pmask] = patch[pmask] - mean_v
        # Apply Hann window to suppress border leakage.
        wy = np.hanning(patch.shape[0])[:, None]
        wx = np.hanning(patch.shape[1])[None, :]
        spec = np.abs(np.fft.fftshift(np.fft.fft2(centered * wy * wx)))
        cy, cx = spec.shape[0] // 2, spec.shape[1] // 2
        yy, xx = np.ogrid[: spec.shape[0], : spec.shape[1]]
        dist = np.hypot(yy - cy, xx - cx)
        # Halftone dots have mid-to-high spatial frequency (wavelength ~2..12 px).
        min_r = max(3.0, min(spec.shape) / 14.0)
        max_r = min(spec.shape) / 2.0
        ring = spec[(dist >= min_r) & (dist <= max_r)]
        if ring.size > 16:
            peak_ratio = float(ring.max() / (np.median(ring) + 1e-6))
            # Typical halftone dot grids produce peak_ratio > 8..30; natural art is ~3..6.
            fft_score = float(np.clip((peak_ratio - 6.0) / 10.0, 0.0, 1.0))

    return float(max(fft_score, r2_grad * 0.9 if r2_grad > 0.65 else 0.0))


def extract_text_mask_and_classify(
    gray: np.ndarray,
    polygon: np.ndarray,
    source: str = "bubble",
    ctd_seg_mask: np.ndarray | None = None,
    kind_override: BackgroundKind | None = None,
) -> dict[str, Any]:
    """Compute text mask, background luminance, uniformity, and background category for one region."""
    poly = np.asarray(polygon, dtype=np.int32)
    h, w = gray.shape[:2]
    x, y, bw, bh = cv2.boundingRect(poly)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)

    # Frameless text sits directly on artwork: rely on comic-text-detector seg mask when available.
    if source == "frameless" or kind_override == "frameless":
        if ctd_seg_mask is not None:
            seg_in = (ctd_seg_mask > 0) & (mask > 0)
            if int(seg_in.sum()) >= 8:
                text_mask = cv2.dilate(seg_in.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=2)
                bg_px = gray[(mask > 0) & (text_mask == 0)]
                bg = int(np.median(bg_px)) if bg_px.size else 255
                return {
                    "kind": "frameless",
                    "bg_color": bg,
                    "uniformity": 0.0,
                    "screentone_score": 0.0,
                    "text_mask": text_mask,
                }
        return {
            "kind": "frameless",
            "bg_color": 255,
            "uniformity": 0.0,
            "screentone_score": 0.0,
            "text_mask": None,
        }

    k = max(3, int(0.05 * min(bw, bh)))
    inner = cv2.erode(mask, np.ones((k, k), np.uint8))
    px = gray[inner > 0]
    if px.size < 50:
        return {
            "kind": "skip",
            "bg_color": 255,
            "uniformity": 0.0,
            "screentone_score": 0.0,
            "text_mask": None,
        }

    # Estimate dominant background level from smoothed histogram mode.
    hist = np.convolve(np.bincount(px, minlength=256), np.ones(7), "same")
    peak = int(hist.argmax())
    near_peak = px[np.abs(px.astype(int) - peak) <= 10]
    bg = int(np.median(near_peak)) if near_peak.size else peak

    ink = (gray < bg - TEXT_CONTRAST) if bg >= 128 else (gray > bg + TEXT_CONTRAST)
    ink = (ink & (inner > 0)).astype(np.uint8)

    # Drop thin leftover bubble outline fragments hugging the eroded boundary.
    dist = cv2.distanceTransform(inner, cv2.DIST_L2, 3)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n_cc):
        comp = labels == i
        if stats[i, cv2.CC_STAT_AREA] < 4 or (dist[comp] < 4).mean() > 0.5:
            ink[comp] = 0

    contrast_mask = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=3) * 255
    near_text = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=6)
    bg_region = (inner > 0) & (near_text == 0)
    rest = gray[bg_region]
    uniformity = float((np.abs(rest.astype(int) - bg) <= 12).mean()) if rest.size else 0.0

    # Decide background category.
    screentone_score = 0.0
    if uniformity >= SOLID_UNIFORMITY:
        kind: BackgroundKind = "solid"
    else:
        screentone_score = _estimate_screentone_score(gray, bg_region)
        kind = "screentone" if screentone_score >= 0.45 else "translucent"

    # For non-solid backgrounds, prefer comic-text-detector's pixel segmentation mask (clipped to inner bubble)
    # because contrast thresholding falsely captures screentone dots or background artwork.
    final_mask: np.ndarray | None = contrast_mask if ink.any() else None
    if kind != "solid" and ctd_seg_mask is not None:
        seg_in = (ctd_seg_mask > 0) & (inner > 0)
        if int(seg_in.sum()) >= 12:
            final_mask = cv2.dilate(seg_in.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=2)
            # Re-evaluate background region excluding the cleaner neural text mask.
            near_seg = cv2.dilate(seg_in.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=5)
            bg_region = (inner > 0) & (near_seg == 0)
            rest = gray[bg_region]
            if rest.size >= 32:
                uniformity = float((np.abs(rest.astype(int) - bg) <= 12).mean())
                if uniformity >= SOLID_UNIFORMITY:
                    kind = "solid"
                else:
                    screentone_score = _estimate_screentone_score(gray, bg_region)
                    kind = "screentone" if screentone_score >= 0.45 else "translucent"

    if final_mask is None:
        kind = "skip"

    return {
        "kind": kind,
        "bg_color": bg,
        "uniformity": round(uniformity, 4),
        "screentone_score": round(screentone_score, 4),
        "text_mask": final_mask,
    }


def detect_page_regions(
    image: np.ndarray,
    bubble_detector: BubbleDetector,
    text_detector: ComicTextDetector | None = None,
    conf: float = 0.25,
    max_vertices: int = 20,
    include_frameless: bool = True,
) -> tuple[list[Region], list[list[int]], dict[int, np.ndarray | None], np.ndarray | None]:
    """Run full Stage 1 detection, frameless text extraction, reading-order sort, and classification.

    Returns: (regions, frames, text_masks_by_region_id, full_page_ctd_seg_mask)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bubbles, frames = bubble_detector.detect(image, conf=conf, max_vertices=max_vertices)

    ctd_res: TextDetectionResult | None = None
    if text_detector is not None:
        ctd_res = text_detector.detect(image)
        if include_frameless:
            frameless = extract_frameless_regions(image.shape[:2], bubbles, ctd_res)
            bubbles.extend(frameless)

    ordered = sort_reading_order(bubbles, image.shape[:2], frames=frames)

    regions: list[Region] = []
    text_masks: dict[int, np.ndarray | None] = {}
    seg_mask = ctd_res.seg_mask if ctd_res is not None else None

    for idx, item in enumerate(ordered, 1):
        poly = np.asarray(item["polygon"], dtype=np.int32)
        info = extract_text_mask_and_classify(
            gray,
            poly,
            source=item["source"],
            ctd_seg_mask=seg_mask,
        )
        kind: BackgroundKind = info["kind"]
        region = Region(
            id=idx,
            polygon=poly.tolist(),
            source=item["source"],
            score=float(item["score"]),
            kind=kind,
            clean_method=default_clean_method(kind),
            bg_color=int(info["bg_color"]),
            uniformity=float(info["uniformity"]),
            screentone_score=float(info["screentone_score"]),
        )
        regions.append(region)
        text_masks[idx] = info["text_mask"]

    return regions, frames, text_masks, seg_mask
