"""Run full quantitative evaluations and save results + charts for the final report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from manga_translate.evaluation import (  # noqa: E402
    evaluate_cleaning_methods,
    evaluate_detection_and_classification,
    evaluate_ocr_translation_and_typesetting,
)


def plot_charts(results: dict, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Detection recall bar chart per book (YOLO11m only vs + Frameless).
    det = results.get("detection", {})
    per_book = det.get("per_book", {})
    if per_book:
        books = list(per_book.keys())
        bub_rec = [per_book[b]["bubbles_hit"] / max(1, per_book[b]["gt"]) * 100 for b in books]
        all_rec = [per_book[b]["combined_hit"] / max(1, per_book[b]["gt"]) * 100 for b in books]
        x = np.arange(len(books))
        w = 0.36
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        ax.bar(x - w / 2, bub_rec, w, label="YOLO11m Bubbles Only", color="#4c8dff")
        ax.bar(x + w / 2, all_rec, w, label="YOLO11m + Frameless (CTD)", color="#38c172")
        ax.set_ylabel("Text Region Recall (%)")
        ax.set_title("Stage 1 Detection Recall on Open Mantra Dataset (214 Pages)")
        ax.set_xticks(x)
        ax.set_xticklabels(books, rotation=15, ha="right")
        ax.set_ylim(85, 101)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        for i, (v1, v2) in enumerate(zip(bub_rec, all_rec)):
            ax.text(i - w / 2, v1 + 0.3, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8)
            ax.text(i + w / 2, v2 + 0.3, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8)
        plt.tight_layout()
        fig.savefig(figures_dir / "stage1_recall.png", dpi=160)
        plt.close(fig)

    # 2. Cleaning PSNR comparison by background kind.
    clean = results.get("cleaning", {})
    if clean:
        kinds = [k for k in ("solid", "screentone", "translucent") if k in clean]
        methods = ["fill", "telea", "lama", "procedural"]
        colors = ["#64748b", "#f0a530", "#4c8dff", "#a66cff"]
        x = np.arange(len(kinds))
        w = 0.19
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        for mi, (m, col) in enumerate(zip(methods, colors)):
            vals = [clean[k][m]["psnr"] for k in kinds]
            bars = ax.bar(x + (mi - 1.5) * w, vals, w, label=m.upper(), color=col)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("PSNR (dB, higher is better)")
        ax.set_title("Stage 2A Cleaning Quality by Background Type (Synthetic Text-Mask Benchmark)")
        ax.set_xticks(x)
        ax.set_xticklabels([k.capitalize() for k in kinds])
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        plt.tight_layout()
        fig.savefig(figures_dir / "stage2a_cleaning_psnr.png", dpi=160)
        plt.close(fig)

    # 3. DeepSeek 2x2 Ablation chrF2 chart.
    abls = results.get("ocr_translation_typesetting", {}).get("ablations", {})
    if abls:
        order = ["text_no_summary", "text_with_summary", "image_no_summary", "image_with_summary"]
        labels = ["Text Only\n(No Summary)", "Text Only\n(+ Summary)", "Set-of-Mark Image\n(No Summary)", "Full System\n(Image + Summary)"]
        present = [(k, lab) for k, lab in zip(order, labels) if k in abls]
        vals = [abls[k]["chrf2"] for k, _ in present]
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        bars = ax.bar(range(len(present)), vals, color=["#64748b", "#38bdf8", "#a66cff", "#38c172"], width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_ylabel("chrF2 Score (vs. Professional Zh-TW)")
        ax.set_title("Stage 2B Translation Ablation Study (DeepSeek API)")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([lab for _, lab in present])
        ax.set_ylim(max(0, min(vals) - 5), max(vals) + 4)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(figures_dir / "stage2b_ablation_chrf.png", dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=Path("data/open-mantra"))
    ap.add_argument("--raw-bubbles", type=Path, default=Path("out/raw_bubbles"))
    ap.add_argument("--out", type=Path, default=Path("out/eval"))
    ap.add_argument("--figures", type=Path, default=Path("docs/report/figures"))
    ap.add_argument("--max-det-pages", type=int, default=None)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--reuse-det", action="store_true", help="Reuse cached Stage 1 detection results if present")
    ap.add_argument("--only-llm", action="store_true", help="Keep saved detection/cleaning results and run only Stage 2B/3 with LLM")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--offline", action="store_true", help="Require cached local Hugging Face models only")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "results.json"
    existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}

    if (args.only_llm or args.reuse_det) and "detection" in existing:
        det = existing["detection"]
    else:
        print("=== 1/3 Stage 1: Detection & Frameless Text Recall ===")
        det = evaluate_detection_and_classification(
            args.dataset,
            args.raw_bubbles,
            max_pages=args.max_det_pages,
            local_files_only=args.offline,
        )
        print(json.dumps(det, ensure_ascii=False, indent=2))
        existing["detection"] = det
        out_json.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.only_llm and "cleaning" in existing:
        clean = existing["cleaning"]
    else:
        print("\n=== 2/3 Stage 2A: Cleaning Benchmark (Fill vs Telea vs LaMa vs Procedural) ===")
        clean = evaluate_cleaning_methods(
            args.dataset,
            args.raw_bubbles,
            args.figures,
            max_samples_per_kind=12,
            local_files_only=args.offline,
        )
        print(json.dumps(clean, ensure_ascii=False, indent=2))
        existing["cleaning"] = clean
        out_json.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 3/3 Stage 2B & 3: OCR, DeepSeek 2x2 Ablations, and Typesetting ===")
    # 3 distinct manga series, 4 consecutive narrative pages each = 12 pages (~100 regions).
    books_pages = {
        "tojime_no_siora": [1, 2, 3, 4],
        "rasetugari": [37, 38, 39, 40],
        "balloon_dream": [2, 3, 4, 5],
    }
    ott = evaluate_ocr_translation_and_typesetting(
        args.dataset,
        args.raw_bubbles,
        books_pages=books_pages,
        run_deepseek_ablations=not args.skip_llm,
        llm_model=args.model,
        local_files_only=args.offline,
    )
    print(json.dumps(ott, ensure_ascii=False, indent=2))

    results = {
        "detection": det,
        "cleaning": clean,
        "ocr_translation_typesetting": ott,
    }
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_charts(results, args.figures)
    print(f"\nSaved evaluation results to {out_json} and charts to {args.figures}")


if __name__ == "__main__":
    main()
