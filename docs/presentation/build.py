"""Build the final-project slide deck PDF.

Usage (from the repo root):

    uv run --no-project --with segno python docs/presentation/build.py \
        --youtube https://youtu.be/XXXX --repo https://github.com/you/manga-translate

Either link may be omitted; the deck then shows a dashed "to be filled" box instead.
Needs Chromium (or Chrome) on PATH, or pass --chrome.
"""

from __future__ import annotations

import argparse
import html
import io
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def qr_svg(url: str) -> str:
    import segno

    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", border=2, omitsize=True, xmldecl=False, svgns=True)
    return buf.getvalue().decode()


def link_block(label: str, url: str | None, todo_text: str) -> str:
    if url:
        safe = html.escape(url, quote=True)
        return (
            f'<div class="linkbox"><div class="qr">{qr_svg(url)}</div>'
            f'<div><div class="lab">{label}</div>'
            f'<a class="url" href="{safe}">{safe.replace("/", "/<wbr>")}</a></div></div>'
        )
    return (
        f'<div class="linkbox todo"><div class="qr">QR code<br/>待補</div>'
        f'<div><div class="lab">{label}</div>'
        f'<div class="url">{todo_text}</div></div></div>'
    )


def find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    for name in ("chromium", "chromium-browser", "google-chrome-stable", "google-chrome"):
        path = shutil.which(name)
        if path:
            return path
    sys.exit("Chromium/Chrome not found; pass --chrome /path/to/chrome")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--youtube", help="YouTube demo video URL (3 min or less)")
    ap.add_argument("--repo", help="Public code/demo link, e.g. a GitHub repository")
    ap.add_argument("--out", default=str(HERE / "manga-translate_final_presentation.pdf"))
    ap.add_argument("--chrome", help="Path to the Chromium/Chrome binary")
    args = ap.parse_args()

    template = (HERE / "slides.html").read_text(encoding="utf-8")
    rendered = template.replace(
        "{{YOUTUBE_BLOCK}}",
        link_block("Demo 影片（YouTube，3 分鐘內）", args.youtube, "（錄製後填入：build.py --youtube URL）"),
    ).replace(
        "{{REPO_BLOCK}}",
        link_block("程式碼與實作（GitHub）", args.repo, "（上傳後填入：build.py --repo URL）"),
    )
    # Written next to slides.html so relative asset paths keep working.
    tmp = HERE / ".slides.rendered.html"
    tmp.write_text(rendered, encoding="utf-8")
    out = Path(args.out).resolve()
    try:
        subprocess.run(
            [
                find_chrome(args.chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--run-all-compositor-stages-before-draw",
                "--virtual-time-budget=10000",
                f"--print-to-pdf={out}",
                tmp.as_uri(),
            ],
            check=True,
            capture_output=True,
        )
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
