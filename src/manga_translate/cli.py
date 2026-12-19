"""Command-line interface for manga-translate (pipeline execution and review UI server)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import MangaPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _collect_pages(inputs: list[Path]) -> list[Path]:
    pages: list[Path] = []
    for p in inputs:
        if p.is_dir():
            pages.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS))
        elif p.exists():
            pages.append(p)
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return pages


def _cmd_run(args: argparse.Namespace) -> None:
    pages = _collect_pages(args.inputs)
    if not pages:
        raise SystemExit("No input images found.")

    reused_map: dict[str, dict] = {}
    if args.reuse:
        raw = json.loads(args.reuse.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for entry in raw:
                reused_map[str(entry["page"])] = entry
                reused_map[Path(entry["page"]).name] = entry

    pipeline = MangaPipeline(
        project_dir=args.out,
        project_name=args.name or args.out.name,
        use_frameless=not args.no_frameless,
        llm_model=args.model,
        local_files_only=args.offline,
    )

    for idx, page_path in enumerate(pages, 1):
        reused = reused_map.get(str(page_path)) or reused_map.get(page_path.name)
        state = pipeline.process_page(
            page_path,
            run_ocr=not args.no_ocr,
            run_llm=not args.no_llm,
            use_image_for_llm=not args.text_only_llm,
            use_summary_for_llm=not args.no_summary,
            reused_entry=reused,
            clean_override=args.clean_method,
            consistent_font_size=not args.no_consistent_font,
            max_vertices=args.max_vertices,
        )
        kinds: dict[str, int] = {}
        for r in state.regions:
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        t_str = " ".join(f"{k}={v:.2f}s" for k, v in state.timings.items())
        print(f"[{idx}/{len(pages)}] {state.page_id}: {len(state.regions)} regions {kinds} | {t_str}")

    print(f"\nSaved project session to {pipeline.state_path}")
    print(f"Launch human-in-the-loop review UI with: uv run manga-translate serve --project {args.out}")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .web.app import create_app

    app = create_app(
        project_dir=args.project,
        use_frameless=not args.no_frameless,
        llm_model=args.model,
        local_files_only=args.offline,
    )
    print(f"Serving manga-translate review UI for project: {args.project}")
    print(f"Open http://{args.host}:{args.port} in your browser")
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="manga-translate",
        description="Automated Japanese -> Traditional Chinese manga translation system with human-in-the-loop review.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run the translation pipeline on manga page images")
    p_run.add_argument("inputs", nargs="+", type=Path, help="Input manga image files or directories")
    p_run.add_argument("-o", "--out", type=Path, default=Path("out/project"), help="Output project directory")
    p_run.add_argument("--name", type=str, default=None, help="Project name")
    p_run.add_argument("--max-vertices", type=int, default=20, help="Max polygon vertices per bubble")
    p_run.add_argument("--no-frameless", action="store_true", help="Disable comic-text-detector frameless text detection")
    p_run.add_argument("--clean-method", choices=["fill", "lama", "procedural", "telea"], default=None, help="Force one cleaning method for all regions")
    p_run.add_argument("--no-ocr", action="store_true", help="Skip manga-ocr")
    p_run.add_argument("--no-llm", action="store_true", help="Skip LLM translation")
    p_run.add_argument("--text-only-llm", action="store_true", help="Ablation: send OCR text without Set-of-Mark page image")
    p_run.add_argument("--no-summary", action="store_true", help="Ablation: disable running story summary")
    p_run.add_argument("--no-consistent-font", action="store_true", help="Disable page-wide font size consistency cap")
    p_run.add_argument("--model", type=str, default=None, help="Override LLM model name (default: deepseek-flash)")
    p_run.add_argument("--reuse", type=Path, default=None, help="Reuse OCR/translations from an earlier prototype log.json")
    p_run.add_argument("--offline", action="store_true", help="Require cached local HF models only")
    p_run.set_defaults(func=_cmd_run)

    p_serve = sub.add_parser("serve", help="Launch the FastAPI + Canvas human-in-the-loop review UI")
    p_serve.add_argument("--project", type=Path, default=Path("out/project"), help="Project directory to open or create")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--no-frameless", action="store_true")
    p_serve.add_argument("--model", type=str, default=None)
    p_serve.add_argument("--offline", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)
