# manga-translate

An automated **Japanese → Traditional Chinese (Taiwan usage)** manga translation system with a **human-in-the-loop review studio**, designed to run end-to-end on a laptop CPU.

## Features

- **Stage 1 — Detection & Classification (`detection.py`)**
  - Pretrained **YOLO11m** instance segmentation (`anonimkaq4/manga-page-element-segmentation`) for speech bubbles and panel frames, simplifying each bubble mask into an editable polygon (≤ 20 vertices).
  - Pretrained **comic-text-detector ONNX** (`mayocream/comic-text-detector-onnx`) for **frameless text** outside speech bubbles and pixel-level text masks on complex backgrounds.
  - Panel-aware Japanese reading order (top-to-bottom, right-to-left) and 4-class background classification (`solid`, `screentone`, `translucent`, `frameless`).
- **Stage 2A — Cleaning (`cleaning.py`)**
  - Fast median **solid fill** for solid-color bubbles (~93% of regions, <1 ms/bubble).
  - **LaMa ONNX** inpainting (`Carve/LaMa-ONNX`) with linear mask upscaling + dilation to prevent anti-aliased stroke bleed.
  - **Procedural background fitting** (`ProceduralBackgroundFitter`: closed-form linear gradient + 2D FFT peak initialization + SciPy Nelder-Mead halftone dot grid optimization) and **OpenCV Telea** baseline.
- **Stage 2B — OCR & Context-Aware Translation (`translation.py`)**
  - Local **`manga-ocr`** per region.
  - **Set-of-Mark** color-coded numbered page overlay + OCR + cumulative story summary sent to a multimodal LLM (DeepSeek `deepseek-flash` by default, OpenAI-compatible) returning Traditional Chinese translations, page summary, and suspected `ocr_issues`.
- **Stage 3 — Typesetting (`typesetting.py`)**
  - Inset polygon layout centered on the **pole of inaccessibility** (distance transform).
  - Vertical Traditional Chinese typesetting with vertical punctuation forms and kinsoku rules, automatic **horizontal** switching for wide/flat boxes, and **page-wide font size consistency**.
- **Human-in-the-Loop Web Review Studio (`web/`)**
  - Self-contained **FastAPI + Vanilla HTML5 Canvas** UI (zero Node build step): zoom/pan, draggable polygon vertices, double-click edge to add vertex, right-click to delete, draw new regions, switch layers (`Final` / `Overlay` / `Original` / `Cleaned` / `Kinds` / `Marks`), edit kinds/cleaning methods/OCR/translations, inspect LLM `ocr_issues` badges, live re-clean/re-typeset/re-translate, and track per-page `human_edits`.

## Setup

Requires Python 3.13+ and [`uv`](https://docs.astral.sh/uv/) plus a Traditional Chinese system font (e.g. `Noto Sans CJK TC`).

```bash
uv sync
```

Put your DeepSeek API key in `.env` (for Stage 2B LLM translation):

```env
DEEPSEEK_API_KEY=sk-...
```

## Usage

### 1. Run the End-to-End Pipeline (CLI)

```bash
# Full pipeline on manga pages (saves persistent project session + all layers)
uv run manga-translate run page1.jpg page2.jpg -o out/my_project

# Offline mode (skip LLM or reuse saved log.json)
uv run manga-translate run data/open-mantra/images/rasetugari/ja/038.jpg -o out/demo --no-llm --offline
```

### 2. Launch the Human-in-the-Loop Review UI

```bash
uv run manga-translate serve --project out/demo_project --port 8000
```

Then open `http://127.0.0.1:8000` in your browser. You can also upload new manga pages directly from the sidebar.

### 3. Run Evaluations & Tests

```bash
# Unit + FastAPI review studio integration tests
uv run pytest -v

# Quantitative benchmarks on Open Mantra Dataset (offline local stages)
uv run python scripts/run_eval.py --skip-llm

# Include live 2x2 DeepSeek ablation study
uv run python scripts/run_eval.py --only-llm
```

## Key Benchmark Results (Open Mantra Dataset, 214 Pages)

Full report and figures: [`docs/report/final_report.md`](docs/report/final_report.md) (raw metrics in [`out/eval/results.json`](out/eval/results.json)).

- **Stage 1 Detection Recall (1,592 GT text boxes)**: `97.93%` (YOLO11m bubbles only) → **`99.69%`** (+ `comic-text-detector` frameless text; only 5 missed across 214 pages, 28/37 added frameless regions rescuing missed GT boxes; ~0.60 s/page for CTD alone, ~1.5–2.0 s/page combined CPU).
- **Stage 2A Cleaning (Synthetic Stroke Benchmark)**:
  - Solid (92.9% of regions): Fill achieves **0.03 MAE / 90.89 dB** in **0.9 ms** (vs. LaMa 1.07 MAE / 1,919 ms).
  - Screentone (3.7%): LaMa achieves **5.66 MAE / 35.89 dB** (Telea 5.38 MAE / 37.08 dB, Procedural 13.74 MAE / 27.22 dB, Fill 26.12 MAE).
- **Stage 2B OCR & DeepSeek 2×2 Ablation (12 pages, 101 regions)**:
  - `manga-ocr` mean CER: **3.77%** (median 0.00%, 85.15% exact match).
  - Multimodal Set-of-Mark achieved highest chrF2 (**20.62** vs. 19.65 text-only) and flagged OCR errors with **4.2× higher CER** (`12.69%` flagged vs. `3.00%` unflagged; text-only had 0% recall at CER > 20%).
- **Stage 3 Typesetting**: **100.0% fit success** (0 failures); page-wide font consistency reduced within-page font size standard deviation by **23.6%** (`6.64 → 5.07 px`).
