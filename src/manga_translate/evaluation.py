"""Quantitative evaluation suite for all stages of manga-translate on Open Mantra Dataset."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from sacrebleu.metrics import CHRF

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .cleaning import LamaInpainter, ProceduralBackgroundFitter, TeleaInpainter  # noqa: E402
from .detection import (  # noqa: E402
    BubbleDetector,
    ComicTextDetector,
    extract_frameless_regions,
    extract_text_mask_and_classify,
    sort_reading_order,
)
from .models import Region, default_clean_method  # noqa: E402
from .translation import LLMTranslator, MangaOcrEngine, draw_set_of_mark  # noqa: E402
from .typesetting import find_cjk_font, typeset_page  # noqa: E402


def normalize_ja(text: str) -> str:
    """Normalize Japanese text for fair CER comparison (NFKC, strip whitespace and common punctuation jitter)."""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[\s\u3000]+", "", s)
    s = s.replace("⋯", "…").replace("...", "…").replace("。", "").replace("、", "")
    return s


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(pred: str, ref: str) -> float:
    p, r = normalize_ja(pred), normalize_ja(ref)
    if not r:
        return 0.0 if not p else 1.0
    return levenshtein_distance(p, r) / len(r)


def compute_chrf(hyps: list[str], refs: list[str]) -> float:
    if not hyps or not refs:
        return 0.0
    metric = CHRF(word_order=0, beta=2)
    return round(float(metric.corpus_score(hyps, [refs]).score), 2)


def load_open_mantra(dataset_root: Path) -> list[dict[str, Any]]:
    ann = json.loads((dataset_root / "annotation.json").read_text(encoding="utf-8"))
    pages: list[dict[str, Any]] = []
    for book in ann:
        title = book["book_title"]
        for idx, p in enumerate(book["pages"]):
            rel = p["image_paths"]["ja"]
            img_path = dataset_root / rel
            pages.append({
                "book": title,
                "page_idx": idx,
                "page_id": f"{title}_{img_path.stem}",
                "image_path": img_path,
                "texts": p.get("text", []),
            })
    return pages


def _match_gt_to_regions(
    gt_boxes: list[dict[str, Any]],
    regions: list[dict[str, Any]],
    shape: tuple[int, int],
) -> dict[int, int]:
    """Match each GT box index to best overlapping region index (by intersection over GT area >= 0.35 or center inside)."""
    h, w = shape
    reg_masks = []
    for r in regions:
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [np.asarray(r["polygon"], dtype=np.int32)], 255)
        reg_masks.append(m)

    matches: dict[int, int] = {}
    for gi, gt in enumerate(gt_boxes):
        x, y, bw, bh = int(gt["x"]), int(gt["y"]), int(gt["w"]), int(gt["h"])
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = min(w - 1, max(0, x + bw // 2)), min(h - 1, max(0, y + bh // 2))
        area = max(1, (x1 - x0) * (y1 - y0))
        best_ri, best_cov = -1, 0.0
        for ri, rm in enumerate(reg_masks):
            cov = float((rm[y0:y1, x0:x1] > 0).sum()) / area
            center_in = rm[cy, cx] > 0
            if (cov >= 0.35 or center_in) and cov > best_cov:
                best_cov = cov
                best_ri = ri
        if best_ri != -1:
            matches[gi] = best_ri
    return matches


def evaluate_detection_and_classification(
    dataset_root: Path,
    raw_bubbles_dir: Path | None = None,
    max_pages: int | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Stage 1 eval: compare YOLO11m bubbles-only vs YOLO11m + comic-text-detector frameless recall."""
    pages = load_open_mantra(dataset_root)
    if max_pages is not None:
        pages = pages[:max_pages]

    ctd = ComicTextDetector(local_files_only=local_files_only)
    bubble_det: BubbleDetector | None = None

    total_gt = 0
    covered_bubbles_only = 0
    covered_with_frameless = 0
    total_bubbles = 0
    total_frameless = 0
    kind_counts: dict[str, int] = {"solid": 0, "screentone": 0, "translucent": 0, "frameless": 0, "skip": 0}
    ctd_times: list[float] = []
    per_book: dict[str, dict[str, int]] = {}

    for entry in pages:
        img = cv2.imread(str(entry["image_path"]))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = img.shape[:2]

        # Reuse precomputed YOLO11m polygons from out/raw_bubbles when available for speed.
        bubbles: list[dict[str, Any]] = []
        raw_json = (
            raw_bubbles_dir / f"{entry['book']}_ja_{entry['image_path'].stem}.json"
            if raw_bubbles_dir is not None
            else None
        )
        if raw_json is not None and raw_json.exists():
            data = json.loads(raw_json.read_text(encoding="utf-8"))
            for b in data.get("bubbles", []):
                bubbles.append({
                    "polygon": np.asarray(b["polygon"], dtype=np.int32),
                    "score": float(b.get("score", 1.0)),
                    "source": "bubble",
                })
        else:
            if bubble_det is None:
                bubble_det = BubbleDetector(local_files_only=local_files_only)
            bubbles, _ = bubble_det.detect(img)

        t0 = time.perf_counter()
        ctd_res = ctd.detect(img)
        ctd_times.append(time.perf_counter() - t0)

        frameless = extract_frameless_regions((h, w), bubbles, ctd_res)
        combined = bubbles + frameless

        gt_boxes = entry["texts"]
        m_bub = _match_gt_to_regions(gt_boxes, bubbles, (h, w))
        m_all = _match_gt_to_regions(gt_boxes, combined, (h, w))

        total_gt += len(gt_boxes)
        covered_bubbles_only += len(m_bub)
        covered_with_frameless += len(m_all)
        total_bubbles += len(bubbles)
        total_frameless += len(frameless)

        bk = per_book.setdefault(entry["book"], {"pages": 0, "gt": 0, "bubbles_hit": 0, "combined_hit": 0, "frameless_added": 0})
        bk["pages"] += 1
        bk["gt"] += len(gt_boxes)
        bk["bubbles_hit"] += len(m_bub)
        bk["combined_hit"] += len(m_all)
        bk["frameless_added"] += len(frameless)

        for r in combined:
            info = extract_text_mask_and_classify(gray, r["polygon"], source=r["source"], ctd_seg_mask=ctd_res.seg_mask)
            kind_counts[info["kind"]] = kind_counts.get(info["kind"], 0) + 1

    frameless_rescued = covered_with_frameless - covered_bubbles_only
    return {
        "pages_evaluated": len(pages),
        "total_gt_text_boxes": total_gt,
        "total_detected_bubbles": total_bubbles,
        "total_detected_frameless": total_frameless,
        "recall_bubbles_only": round(covered_bubbles_only / max(1, total_gt), 4),
        "recall_with_frameless": round(covered_with_frameless / max(1, total_gt), 4),
        "covered_bubbles_only": covered_bubbles_only,
        "covered_with_frameless": covered_with_frameless,
        "frameless_gt_rescued": frameless_rescued,
        "frameless_rescue_precision": round(frameless_rescued / max(1, total_frameless), 4),
        "missed_remaining": total_gt - covered_with_frameless,
        "avg_ctd_time_s": round(float(np.mean(ctd_times)) if ctd_times else 0.0, 3),
        "kind_distribution": kind_counts,
        "per_book": per_book,
    }


def _make_synthetic_stroke_mask(h: int, w: int, seed: int) -> np.ndarray:
    """Create a realistic synthetic text-stroke hole mask inside the center of a clean background patch."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = w // 2, h // 2
    rw, rh = max(12, w // 4), max(16, h // 3)
    # Draw 4–6 stroke-like segments resembling Japanese kanji/kana strokes.
    for _ in range(5):
        x1 = int(rng.integers(max(4, cx - rw), min(w - 4, cx + rw)))
        y1 = int(rng.integers(max(4, cy - rh), min(h - 4, cy + rh)))
        x2 = int(np.clip(x1 + rng.integers(-rw // 2, rw // 2 + 1), 4, w - 4))
        y2 = int(np.clip(y1 + rng.integers(-rh // 2, rh // 2 + 1), 4, h - 4))
        cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=max(3, min(h, w) // 22))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return mask


def evaluate_cleaning_methods(
    dataset_root: Path,
    raw_bubbles_dir: Path,
    figures_dir: Path,
    max_samples_per_kind: int = 12,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Stage 2A eval: self-supervised synthetic-stroke benchmark on real solid, screentone, and translucent patches."""
    pages = load_open_mantra(dataset_root)
    ctd = ComicTextDetector(local_files_only=local_files_only)
    lama = LamaInpainter(local_files_only=local_files_only)
    telea = TeleaInpainter()
    proc = ProceduralBackgroundFitter()

    samples: dict[str, list[dict[str, Any]]] = {"solid": [], "screentone": [], "translucent": []}

    # Scan pages until we collect real clean-interior patches for each background kind.
    for entry in pages:
        if all(len(v) >= max_samples_per_kind for v in samples.values()):
            break
        raw_json = raw_bubbles_dir / f"{entry['book']}_ja_{entry['image_path'].stem}.json"
        if not raw_json.exists():
            continue
        img = cv2.imread(str(entry["image_path"]))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        ctd_res = ctd.detect(img)
        data = json.loads(raw_json.read_text(encoding="utf-8"))

        for b in data.get("bubbles", []):
            poly = np.asarray(b["polygon"], dtype=np.int32)
            x, y, bw, bh = cv2.boundingRect(poly)
            if bw < 60 or bh < 60:
                continue
            info = extract_text_mask_and_classify(gray, poly, source="bubble", ctd_seg_mask=ctd_res.seg_mask)
            kind = info["kind"]
            if kind not in samples or len(samples[kind]) >= max_samples_per_kind:
                continue
            tm = info["text_mask"]
            if tm is None:
                continue

            # Find a clean sub-region inside the bubble (away from real text) where ground truth is known!
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [poly], 255)
            inner = cv2.erode(poly_mask, np.ones((9, 9), np.uint8))
            avoid = cv2.dilate(tm, np.ones((7, 7), np.uint8), iterations=2)
            clean_zone = (inner > 0) & (avoid == 0)
            dist = cv2.distanceTransform(clean_zone.astype(np.uint8) * 255, cv2.DIST_L2, 5)
            max_r = float(dist.max())
            if max_r < 10.0:
                continue
            cy, cx = np.unravel_index(int(dist.argmax()), dist.shape)
            rad = int(min(max_r - 1, 24, cx, cy, w - cx - 1, h - cy - 1))
            if rad < 8:
                continue
            synth_mask = np.zeros((h, w), dtype=np.uint8)
            patch_m = _make_synthetic_stroke_mask(2 * rad, 2 * rad, seed=len(samples[kind]) * 31 + x + y)
            synth_mask[cy - rad : cy + rad, cx - rad : cx + rad] = patch_m
            synth_mask &= clean_zone.astype(np.uint8) * 255
            if int((synth_mask > 0).sum()) < 40:
                continue

            # Create a corrupted image where synthetic strokes are painted in black/white ink.
            corrupted = img.copy()
            ink_val = 15 if info["bg_color"] >= 128 else 240
            corrupted[synth_mask > 0] = (ink_val, ink_val, ink_val)

            samples[kind].append({
                "page_id": entry["page_id"],
                "gt_image": img,
                "corrupted": corrupted,
                "polygon": poly,
                "box": (x, y, bw, bh),
                "bg_color": info["bg_color"],
                "real_text_mask": tm,
                "synth_mask": synth_mask,
                "center": (int(cx), int(cy)),
                "rad": rad,
            })

    # Benchmark all 4 methods on collected samples.
    results: dict[str, dict[str, dict[str, Any]]] = {}
    visual_examples: dict[str, dict[str, np.ndarray]] = {}

    for kind, items in samples.items():
        results[kind] = {}
        for method in ("fill", "telea", "lama", "procedural"):
            maes, mses, psnrs, times_ms = [], [], [], []
            for idx, s in enumerate(items):
                # Combined mask passed to cleaners so they cannot cheat using real text pixels as background.
                synth = s["synth_mask"] > 0
                t0 = time.perf_counter()
                if method == "fill":
                    out = s["corrupted"].copy()
                    c = int(s["bg_color"])
                    out[synth] = (c, c, c)
                elif method == "telea":
                    out = telea.inpaint(s["corrupted"], s["synth_mask"], s["box"])
                elif method == "lama":
                    out = lama.inpaint(s["corrupted"], s["synth_mask"], s["box"])
                else:
                    # Pass union of real text mask + synth mask so procedural fitter only observes clean bg.
                    combined_mask = np.maximum(s["real_text_mask"], s["synth_mask"])
                    fit = proc.fit_and_inpaint(s["corrupted"], s["polygon"], combined_mask)
                    out = s["corrupted"].copy()
                    out[synth] = fit.image[synth]
                dt_ms = (time.perf_counter() - t0) * 1000.0

                gt_px = s["gt_image"][synth].astype(np.float32)
                pr_px = out[synth].astype(np.float32)
                mae = float(np.mean(np.abs(gt_px - pr_px)))
                mse = float(np.mean((gt_px - pr_px) ** 2))
                psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6)))
                maes.append(mae)
                mses.append(mse)
                psnrs.append(psnr)
                times_ms.append(dt_ms)

                if idx == 0:
                    cx, cy, rad = s["center"][0], s["center"][1], s["rad"] + 14
                    y0, y1 = max(0, cy - rad), min(s["gt_image"].shape[0], cy + rad)
                    x0, x1 = max(0, cx - rad), min(s["gt_image"].shape[1], cx + rad)
                    vis = visual_examples.setdefault(kind, {
                        "Ground Truth": s["gt_image"][y0:y1, x0:x1],
                        "Corrupted": s["corrupted"][y0:y1, x0:x1],
                    })
                    vis[method.upper()] = out[y0:y1, x0:x1]

            pooled_psnr = float(10.0 * np.log10((255.0 ** 2) / max(float(np.mean(mses)), 1e-6))) if mses else 0.0
            results[kind][method] = {
                "n": len(items),
                "mae": round(float(np.mean(maes)), 2) if maes else 0.0,
                "psnr": round(pooled_psnr, 2),
                "mean_sample_psnr": round(float(np.mean(psnrs)), 2) if psnrs else 0.0,
                "median_psnr": round(float(np.median(psnrs)), 2) if psnrs else 0.0,
                "avg_ms": round(float(np.mean(times_ms)), 1) if times_ms else 0.0,
            }

    # Save visual comparison grid for the report.
    figures_dir.mkdir(parents=True, exist_ok=True)
    if visual_examples:
        kinds_list = [k for k in ("solid", "screentone", "translucent") if k in visual_examples]
        cols = ["Ground Truth", "Corrupted", "FILL", "TELEA", "LAMA", "PROCEDURAL"]
        fig, axes = plt.subplots(len(kinds_list), len(cols), figsize=(12, 2.4 * len(kinds_list)))
        if len(kinds_list) == 1:
            axes = np.expand_dims(axes, 0)
        for ri, k in enumerate(kinds_list):
            for ci, cname in enumerate(cols):
                ax = axes[ri, ci]
                patch = visual_examples[k].get(cname)
                if patch is not None:
                    ax.imshow(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
                if ri == 0:
                    ax.set_title(cname, fontsize=10)
                if ci == 0:
                    ax.set_ylabel(k, fontsize=10, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
        plt.tight_layout()
        fig.savefig(figures_dir / "cleaning_comparison.png", dpi=160)
        plt.close(fig)

    return results


def evaluate_ocr_translation_and_typesetting(
    dataset_root: Path,
    raw_bubbles_dir: Path,
    books_pages: dict[str, list[int]],
    run_deepseek_ablations: bool = True,
    llm_model: str | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Stage 2B + Stage 3 eval: OCR CER, 2x2 DeepSeek translation ablations (chrF2), OCR-flag accuracy, and typesetting."""
    all_pages = load_open_mantra(dataset_root)
    selected = [
        p for p in all_pages
        if p["book"] in books_pages and p["page_idx"] in books_pages[p["book"]]
    ]
    selected.sort(key=lambda p: (list(books_pages.keys()).index(p["book"]), p["page_idx"]))

    ctd = ComicTextDetector(local_files_only=local_files_only)
    ocr = MangaOcrEngine()
    font_path, font_idx = find_cjk_font()

    # Step 1: Run detection + OCR + GT matching on selected pages.
    prepared_pages: list[dict[str, Any]] = []
    ocr_cers: list[float] = []
    ocr_pairs: list[dict[str, Any]] = []

    for entry in selected:
        img = cv2.imread(str(entry["image_path"]))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        raw_json = raw_bubbles_dir / f"{entry['book']}_ja_{entry['image_path'].stem}.json"
        raw_bubbles = []
        if raw_json.exists():
            for b in json.loads(raw_json.read_text(encoding="utf-8")).get("bubbles", []):
                raw_bubbles.append({
                    "polygon": np.asarray(b["polygon"], dtype=np.int32),
                    "score": float(b.get("score", 1.0)),
                    "source": "bubble",
                })
        ctd_res = ctd.detect(img)
        frameless = extract_frameless_regions((h, w), raw_bubbles, ctd_res)
        ordered = sort_reading_order(raw_bubbles + frameless, (h, w))

        regions: list[Region] = []
        text_masks: dict[int, np.ndarray | None] = {}
        for idx, item in enumerate(ordered, 1):
            info = extract_text_mask_and_classify(gray, item["polygon"], source=item["source"], ctd_seg_mask=ctd_res.seg_mask)
            r = Region(
                id=idx,
                polygon=item["polygon"].tolist(),
                source=item["source"],
                score=float(item["score"]),
                kind=info["kind"],
                clean_method=default_clean_method(info["kind"]),
                bg_color=int(info["bg_color"]),
                uniformity=float(info["uniformity"]),
                screentone_score=float(info["screentone_score"]),
            )
            r.ocr_text = ocr.recognize_region(img, item["polygon"], text_mask=info["text_mask"])
            regions.append(r)
            text_masks[idx] = info["text_mask"]

        # Match GT boxes to regions (1-to-1 best match per region for OCR/translation scoring).
        raw_matches = _match_gt_to_regions(entry["texts"], ordered, (h, w))
        # Aggregate GT texts per matched region (handles rare case of 2 GT boxes inside 1 split bubble).
        gt_by_region: dict[int, list[dict[str, Any]]] = {}
        for gi, ri in raw_matches.items():
            gt_by_region.setdefault(ri + 1, []).append(entry["texts"][gi])

        region_cer: dict[int, float] = {}
        for rid, gts in gt_by_region.items():
            # Sort multiple GT lines right-to-left to align with manga reading order.
            gts_sorted = sorted(gts, key=lambda g: -(g["x"] + g["w"] / 2.0))
            ref_ja = "".join(g["text_ja"] for g in gts_sorted)
            ref_zh = " ".join(g["text_zh"] for g in gts_sorted if g.get("text_zh"))
            pred_ja = next(r.ocr_text for r in regions if r.id == rid)
            cer = compute_cer(pred_ja, ref_ja)
            ocr_cers.append(cer)
            region_cer[rid] = cer
            ocr_pairs.append({
                "page_id": entry["page_id"],
                "region_id": rid,
                "pred_ja": pred_ja,
                "ref_ja": ref_ja,
                "ref_zh": ref_zh,
                "cer": round(cer, 4),
            })

        prepared_pages.append({
            "entry": entry,
            "image": img,
            "regions": regions,
            "marked": draw_set_of_mark(img, regions),
            "gt_by_region": gt_by_region,
            "region_cer": region_cer,
        })

    ocr_summary = {
        "matched_regions": len(ocr_cers),
        "mean_cer": round(float(np.mean(ocr_cers)), 4) if ocr_cers else 0.0,
        "median_cer": round(float(np.median(ocr_cers)), 4) if ocr_cers else 0.0,
        "exact_match_rate": round(float(np.mean([c == 0.0 for c in ocr_cers])), 4) if ocr_cers else 0.0,
        "high_error_rate_gt20pct": round(float(np.mean([c > 0.20 for c in ocr_cers])), 4) if ocr_cers else 0.0,
    }

    # Step 2: DeepSeek 2x2 Ablation Study.
    ablation_results: dict[str, Any] = {}
    full_translations_by_page: dict[str, dict[str, str]] = {}

    if run_deepseek_ablations:
        translator = LLMTranslator(model=llm_model)
        conditions = [
            ("text_no_summary", False, False),
            ("text_with_summary", False, True),
            ("image_no_summary", True, False),
            ("image_with_summary", True, True),
        ]
        for cond_name, use_img, use_sum in conditions:
            hyps, refs = [], []
            latencies: list[float] = []
            prompt_toks, comp_toks = 0, 0
            actually_used_image = 0
            flagged_cers: list[float] = []
            unflagged_cers: list[float] = []
            tp = fp = fn = tn = 0
            summaries_by_book: dict[str, str] = {}

            empty_pages_skipped = 0
            for pdata in prepared_pages:
                if not pdata["regions"]:
                    empty_pages_skipped += 1
                    continue
                book = pdata["entry"]["book"]
                summary = summaries_by_book.get(book, "") if use_sum else ""
                t0 = time.perf_counter()
                res = translator.translate_page(
                    pdata["marked"],
                    pdata["regions"],
                    story_summary=summary,
                    use_image=use_img,
                    use_summary=use_sum,
                )
                latencies.append(time.perf_counter() - t0)
                prompt_toks += res.prompt_tokens
                comp_toks += res.completion_tokens
                if res.used_image:
                    actually_used_image += 1
                if use_sum and res.page_summary:
                    summaries_by_book[book] = (summary + "\n" + res.page_summary).strip()

                if cond_name == "image_with_summary":
                    full_translations_by_page[pdata["entry"]["page_id"]] = res.translations

                issue_set = set(res.ocr_issues)
                for rid, gts in pdata["gt_by_region"].items():
                    gts_sorted = sorted(gts, key=lambda g: -(g["x"] + g["w"] / 2.0))
                    ref_zh = "".join(g["text_zh"] for g in gts_sorted if g.get("text_zh"))
                    hyp_zh = res.translations.get(str(rid), "")
                    if ref_zh:
                        hyps.append(hyp_zh)
                        refs.append(ref_zh)
                    cer = pdata["region_cer"].get(rid, 0.0)
                    is_err = cer > 0.20
                    is_flag = rid in issue_set
                    if is_flag:
                        flagged_cers.append(cer)
                    else:
                        unflagged_cers.append(cer)
                    if is_flag and is_err:
                        tp += 1
                    elif is_flag and not is_err:
                        fp += 1
                    elif not is_flag and is_err:
                        fn += 1
                    else:
                        tn += 1

            ablation_results[cond_name] = {
                "model": translator.model,
                "use_image": use_img,
                "use_summary": use_sum,
                "pages_used_image": actually_used_image,
                "empty_pages_skipped": empty_pages_skipped,
                "scored_regions": len(hyps),
                "chrf2": compute_chrf(hyps, refs),
                "avg_latency_s": round(float(np.mean(latencies)), 2) if latencies else 0.0,
                "total_prompt_tokens": prompt_toks,
                "total_completion_tokens": comp_toks,
                "ocr_flag_stats": {
                    "flagged_count": tp + fp,
                    "flagged_mean_cer": round(float(np.mean(flagged_cers)), 4) if flagged_cers else 0.0,
                    "unflagged_mean_cer": round(float(np.mean(unflagged_cers)), 4) if unflagged_cers else 0.0,
                    "precision_at_cer20": round(tp / max(1, tp + fp), 4),
                    "recall_at_cer20": round(tp / max(1, tp + fn), 4),
                },
            }
            print(
                f"  [ablation] {cond_name}: chrF2={ablation_results[cond_name]['chrf2']} "
                f"avg_lat={ablation_results[cond_name]['avg_latency_s']}s "
                f"used_img={actually_used_image}/{len(prepared_pages)}",
                flush=True,
            )

    # Step 3: Typesetting evaluation (consistent font size vs unconstrained).
    ts_stats: dict[str, Any] = {}
    for mode_name, consistent in (("unconstrained", False), ("consistent_page_size", True)):
        total_r = 0
        failed_r = 0
        horiz_r = 0
        small_r = 0  # font_size < 14
        sizes: list[int] = []
        per_page_stds: list[float] = []
        for pdata in prepared_pages:
            pid = pdata["entry"]["page_id"]
            trans_map = full_translations_by_page.get(pid, {})
            # Use LLM translation if available, else fall back to GT Chinese translation.
            regs_copy = [Region.from_dict(r.to_dict()) for r in pdata["regions"]]
            for r in regs_copy:
                if str(r.id) in trans_map and trans_map[str(r.id)]:
                    r.translation = trans_map[str(r.id)]
                elif r.id in pdata["gt_by_region"]:
                    r.translation = "".join(g["text_zh"] for g in pdata["gt_by_region"][r.id] if g.get("text_zh"))
            typeset_page(pdata["image"], regs_copy, font_path=font_path, font_index=font_idx, consistent_size=consistent)
            page_sizes = []
            for r in regs_copy:
                if not r.translation:
                    continue
                total_r += 1
                if r.typeset_failed:
                    failed_r += 1
                else:
                    sizes.append(r.font_size)
                    page_sizes.append(r.font_size)
                    if r.rendered_orientation == "horizontal":
                        horiz_r += 1
                    if r.font_size < 14:
                        small_r += 1
            if len(page_sizes) >= 2:
                per_page_stds.append(float(np.std(page_sizes)))

        ts_stats[mode_name] = {
            "total_regions": total_r,
            "fit_success_rate": round((total_r - failed_r) / max(1, total_r), 4),
            "fit_failures": failed_r,
            "horizontal_auto_count": horiz_r,
            "small_font_lt14_rate": round(small_r / max(1, total_r), 4),
            "median_font_size": round(float(np.median(sizes)), 1) if sizes else 0.0,
            "mean_within_page_size_std": round(float(np.mean(per_page_stds)), 2) if per_page_stds else 0.0,
        }

    return {
        "pages_evaluated": len(prepared_pages),
        "ocr": ocr_summary,
        "ablations": ablation_results,
        "typesetting": ts_stats,
        "sample_ocr_pairs": ocr_pairs[:20],
    }
