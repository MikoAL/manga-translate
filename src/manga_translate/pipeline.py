"""End-to-end manga translation pipeline with persistent project sessions and stage-level re-execution."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cleaning import (
    LamaInpainter,
    ProceduralBackgroundFitter,
    TeleaInpainter,
    clean_page,
)
from .detection import (
    BubbleDetector,
    ComicTextDetector,
    detect_page_regions,
    extract_text_mask_and_classify,
)
from .models import CleanMethod, PageState, ProjectState, Region, default_clean_method
from .translation import LLMTranslator, MangaOcrEngine, draw_set_of_mark
from .typesetting import find_cjk_font, render_final_overlay, render_kinds_overlay, typeset_page


class MangaPipeline:
    """Lazily loads models on demand and manages a persistent project directory on disk."""

    def __init__(
        self,
        project_dir: Path,
        project_name: str | None = None,
        use_frameless: bool = True,
        llm_model: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir = self.project_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.project_dir / "project.json"
        self.use_frameless = use_frameless
        self.llm_model = llm_model
        self.local_files_only = local_files_only
        self.lock = threading.RLock()

        # Lazy-loaded heavy components.
        self._bubble_detector: BubbleDetector | None = None
        self._text_detector: ComicTextDetector | None = None
        self._lama: LamaInpainter | None = None
        self._procedural = ProceduralBackgroundFitter()
        self._telea = TeleaInpainter()
        self._ocr: MangaOcrEngine | None = None
        self._translator: LLMTranslator | None = None
        self._font: tuple[str, int] | None = None

        if self.state_path.exists():
            self.project = ProjectState.from_dict(json.loads(self.state_path.read_text(encoding="utf-8")))
        else:
            self.project = ProjectState(
                name=project_name or self.project_dir.name,
                config={"use_frameless": use_frameless},
            )
            self.save()

    @property
    def bubble_detector(self) -> BubbleDetector:
        with self.lock:
            if self._bubble_detector is None:
                self._bubble_detector = BubbleDetector(local_files_only=self.local_files_only)
            return self._bubble_detector

    @property
    def text_detector(self) -> ComicTextDetector:
        with self.lock:
            if self._text_detector is None:
                self._text_detector = ComicTextDetector(local_files_only=self.local_files_only)
            return self._text_detector

    @property
    def lama(self) -> LamaInpainter:
        with self.lock:
            if self._lama is None:
                self._lama = LamaInpainter(local_files_only=self.local_files_only)
            return self._lama

    @property
    def ocr(self) -> MangaOcrEngine:
        with self.lock:
            if self._ocr is None:
                self._ocr = MangaOcrEngine()
            return self._ocr

    @property
    def translator(self) -> LLMTranslator:
        with self.lock:
            if self._translator is None:
                self._translator = LLMTranslator(model=self.llm_model)
            return self._translator

    @property
    def font(self) -> tuple[str, int]:
        with self.lock:
            if self._font is None:
                self._font = find_cjk_font()
            return self._font

    def save(self) -> None:
        with self.lock:
            payload = json.dumps(self.project.to_dict(), ensure_ascii=False, indent=2)
            tmp_path = self.state_path.with_suffix(".json.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self.state_path)

    @staticmethod
    def sanitize_page_id(raw_id: str) -> str:
        if not raw_id or "/" in raw_id or "\\" in raw_id or raw_id in {".", ".."} or ".." in raw_id:
            raise ValueError(f"Invalid page_id: {raw_id!r}")
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id).strip("._")
        if not cleaned:
            raise ValueError(f"Invalid page_id: {raw_id!r}")
        return cleaned

    @classmethod
    def make_page_id(cls, image_path: Path) -> str:
        parts = image_path.parts
        lang_dirs = {"ja", "jp", "en", "zh", "zh-tw", "raw"}
        if len(parts) >= 3 and parts[-2].lower() in lang_dirs:
            raw = f"{parts[-3]}_{image_path.stem}"
        elif len(parts) >= 2 and parts[-2] not in {"/", "\\", "."}:
            raw = f"{parts[-2]}_{image_path.stem}"
        else:
            raw = image_path.stem
        return cls.sanitize_page_id(raw)

    def resolve_page_dir(self, page_id: str, create: bool = False) -> Path:
        if not page_id or "/" in page_id or "\\" in page_id or page_id in {".", ".."} or ".." in page_id:
            raise ValueError(f"Invalid page_id: {page_id!r}")
        base = self.pages_dir.resolve()
        target = (base / page_id).resolve()
        if not target.is_relative_to(base) or target == base:
            raise ValueError(f"Page path escapes project directory: {page_id!r}")
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def page_dir(self, page_id: str) -> Path:
        return self.resolve_page_dir(page_id, create=True)

    def _auto_joined_summaries(self) -> str:
        return "\n".join(p.page_summary for p in self.project.pages if p.page_summary).strip()

    def _summary_is_auto_managed(self) -> bool:
        cur = self.project.story_summary.strip()
        return not cur or cur == self._auto_joined_summaries()

    def _story_summary_before(self, page_id: str | None) -> str:
        if not self._summary_is_auto_managed():
            return self.project.story_summary
        if page_id is None:
            return self._auto_joined_summaries()
        prior: list[str] = []
        for p in self.project.pages:
            if p.page_id == page_id:
                break
            if p.page_summary:
                prior.append(p.page_summary)
        return "\n".join(prior).strip()

    def _load_original(self, page_id: str) -> np.ndarray:
        p = self.page_dir(page_id) / "original.png"
        img = cv2.imread(str(p))
        if img is None:
            page = self.project.get_page(page_id)
            if page and Path(page.image_path).exists():
                img = cv2.imread(page.image_path)
        if img is None:
            raise FileNotFoundError(f"Original image missing for page {page_id}")
        return img

    def _load_ctd_seg(self, page_id: str) -> np.ndarray | None:
        p = self.page_dir(page_id) / "ctd_seg.png"
        if p.exists():
            return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return None

    def _recompute_masks(
        self,
        image: np.ndarray,
        regions: list[Region],
        ctd_seg: np.ndarray | None,
        preserve_kind: bool = True,
    ) -> dict[int, np.ndarray | None]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        masks: dict[int, np.ndarray | None] = {}
        for r in regions:
            info = extract_text_mask_and_classify(
                gray,
                np.asarray(r.polygon, dtype=np.int32),
                source=r.source,
                ctd_seg_mask=ctd_seg,
                kind_override=r.kind if (preserve_kind or r.human_edited_kind) else None,
            )
            if not r.human_edited_bg_color:
                r.bg_color = int(info["bg_color"])
            r.uniformity = float(info["uniformity"])
            r.screentone_score = float(info["screentone_score"])
            if not preserve_kind and not r.human_edited_kind:
                r.kind = info["kind"]
                r.clean_method = default_clean_method(r.kind)
            masks[r.id] = info["text_mask"]
        return masks

    def process_page(
        self,
        image_path: Path,
        page_id: str | None = None,
        run_ocr: bool = True,
        run_llm: bool = True,
        use_image_for_llm: bool = True,
        use_summary_for_llm: bool = True,
        reused_entry: dict[str, Any] | None = None,
        clean_override: CleanMethod | None = None,
        consistent_font_size: bool = True,
        max_vertices: int = 20,
    ) -> PageState:
        """Run the full 3-stage pipeline on one manga page and persist all intermediate artifacts."""
        image_path = Path(image_path)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        if page_id is None:
            page_id = self.make_page_id(image_path)
        else:
            page_id = self.sanitize_page_id(page_id)

        with self.lock:
            pdir = self.page_dir(page_id)
            cv2.imwrite(str(pdir / "original.png"), image)
            timings: dict[str, float] = {}
            summary_was_auto = self._summary_is_auto_managed()
            prior_summary = self._story_summary_before(page_id)

            # Stage 1: Detection + frameless text + classification.
            t0 = time.perf_counter()
            td = self.text_detector if self.use_frameless else None
            regions, frames, text_masks, ctd_seg = detect_page_regions(
                image,
                self.bubble_detector,
                text_detector=td,
                max_vertices=max_vertices,
                include_frameless=self.use_frameless,
            )
            timings["detect_and_classify"] = round(time.perf_counter() - t0, 3)

            if ctd_seg is not None:
                cv2.imwrite(str(pdir / "ctd_seg.png"), ctd_seg)

            # Stage 2A: Cleaning.
            t0 = time.perf_counter()
            needs_lama = any(
                (clean_override or r.clean_method) == "lama" and text_masks.get(r.id) is not None
                for r in regions
            )
            lama = self.lama if needs_lama else None
            cleaned = clean_page(
                image,
                regions,
                text_masks,
                lama=lama,
                procedural=self._procedural,
                telea=self._telea,
                method_override=clean_override,
            )
            timings["clean"] = round(time.perf_counter() - t0, 3)

            # Stage 2B: OCR + Set-of-Mark + LLM translation.
            t0 = time.perf_counter()
            if reused_entry is not None:
                prev_by_id = {int(b["id"]): b for b in reused_entry.get("bubbles", [])}
                for r in regions:
                    if r.id in prev_by_id:
                        r.ocr_text = str(prev_by_id[r.id].get("ocr", ""))
            elif run_ocr and regions:
                self.ocr.recognize_page(image, regions, text_masks=text_masks)
            timings["ocr"] = round(time.perf_counter() - t0, 3)

            marked = draw_set_of_mark(image, regions)
            cv2.imwrite(str(pdir / "marks.jpg"), marked, [cv2.IMWRITE_JPEG_QUALITY, 90])

            page_summary = ""
            t0 = time.perf_counter()
            if reused_entry is not None:
                prev_by_id = {int(b["id"]): b for b in reused_entry.get("bubbles", [])}
                issues = set(int(i) for i in reused_entry.get("ocr_issues", []))
                for r in regions:
                    if r.id in prev_by_id:
                        r.translation = str(prev_by_id[r.id].get("translation", ""))
                    r.ocr_issue = r.id in issues
                page_summary = str(reused_entry.get("page_summary", ""))
            elif run_llm and regions:
                res = self.translator.translate_page(
                    marked,
                    regions,
                    story_summary=prior_summary,
                    use_image=use_image_for_llm,
                    use_summary=use_summary_for_llm,
                )
                issue_set = set(res.ocr_issues)
                for r in regions:
                    r.translation = res.translations.get(str(r.id), "")
                    r.ocr_issue = r.id in issue_set
                page_summary = res.page_summary
            timings["llm"] = round(time.perf_counter() - t0, 3)

            # Stage 3: Typesetting.
            t0 = time.perf_counter()
            font_path, font_idx = self.font
            final, geom = typeset_page(
                cleaned,
                regions,
                font_path=font_path,
                font_index=font_idx,
                consistent_size=consistent_font_size,
            )
            timings["typeset"] = round(time.perf_counter() - t0, 3)

            cv2.imwrite(str(pdir / "kinds.png"), render_kinds_overlay(image, regions, text_masks))
            cv2.imwrite(str(pdir / "cleaned.png"), cleaned)
            cv2.imwrite(str(pdir / "final.png"), final)
            cv2.imwrite(str(pdir / "overlay.png"), render_final_overlay(final, regions, geom))

            page_state = PageState(
                page_id=page_id,
                image_path=str(image_path),
                width=int(image.shape[1]),
                height=int(image.shape[0]),
                regions=regions,
                frames=frames,
                page_summary=page_summary,
                timings=timings,
            )
            # Replace existing page with same id or append.
            existing_idx = next((i for i, p in enumerate(self.project.pages) if p.page_id == page_id), None)
            if existing_idx is not None:
                self.project.pages[existing_idx] = page_state
            else:
                self.project.pages.append(page_state)

            if summary_was_auto:
                self.project.story_summary = self._auto_joined_summaries()
            elif page_summary and existing_idx is None:
                self.project.story_summary = (self.project.story_summary + "\n" + page_summary).strip()

            self.save()
            return page_state

    def reclean_page(self, page_id: str, preserve_kind: bool = True) -> PageState:
        """Re-run cleaning and typesetting after human polygon/kind/method edits."""
        with self.lock:
            page = self.project.get_page(page_id)
            if page is None:
                raise KeyError(f"Unknown page: {page_id}")
            pdir = self.page_dir(page_id)
            image = self._load_original(page_id)
            ctd_seg = self._load_ctd_seg(page_id)

            t0 = time.perf_counter()
            text_masks = self._recompute_masks(image, page.regions, ctd_seg, preserve_kind=preserve_kind)
            needs_lama = any(r.clean_method == "lama" and text_masks.get(r.id) is not None for r in page.regions)
            lama = self.lama if needs_lama else None
            cleaned = clean_page(
                image,
                page.regions,
                text_masks,
                lama=lama,
                procedural=self._procedural,
                telea=self._telea,
            )
            page.timings["clean"] = round(time.perf_counter() - t0, 3)

            cv2.imwrite(str(pdir / "kinds.png"), render_kinds_overlay(image, page.regions, text_masks))
            cv2.imwrite(str(pdir / "cleaned.png"), cleaned)
            cv2.imwrite(str(pdir / "marks.jpg"), draw_set_of_mark(image, page.regions), [cv2.IMWRITE_JPEG_QUALITY, 90])
            return self.retypeset_page(page_id)

    def reocr_region(self, page_id: str, region_id: int) -> Region:
        """Re-run manga-ocr on a single region (e.g. after polygon adjustment or manual creation)."""
        with self.lock:
            page = self.project.get_page(page_id)
            if page is None:
                raise KeyError(f"Unknown page: {page_id}")
            region = next((r for r in page.regions if r.id == region_id), None)
            if region is None:
                raise KeyError(f"Unknown region {region_id} on page {page_id}")
            image = self._load_original(page_id)
            ctd_seg = self._load_ctd_seg(page_id)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            info = extract_text_mask_and_classify(
                gray,
                np.asarray(region.polygon, dtype=np.int32),
                source=region.source,
                ctd_seg_mask=ctd_seg,
                kind_override=region.kind,
            )
            region.ocr_text = self.ocr.recognize_region(
                image,
                np.asarray(region.polygon, dtype=np.int32),
                text_mask=info["text_mask"],
            )
            self.save()
            return region

    def retranslate_page(
        self,
        page_id: str,
        use_image: bool = True,
        use_summary: bool = True,
    ) -> PageState:
        """Re-run LLM translation on a page (preserving manually edited translations unless overwritten)."""
        with self.lock:
            page = self.project.get_page(page_id)
            if page is None:
                raise KeyError(f"Unknown page: {page_id}")
            pdir = self.page_dir(page_id)
            image = self._load_original(page_id)
            marked = draw_set_of_mark(image, page.regions)
            cv2.imwrite(str(pdir / "marks.jpg"), marked, [cv2.IMWRITE_JPEG_QUALITY, 90])

            summary_was_auto = self._summary_is_auto_managed()
            prior_summary = self._story_summary_before(page_id)

            t0 = time.perf_counter()
            res = self.translator.translate_page(
                marked,
                page.regions,
                story_summary=prior_summary,
                use_image=use_image,
                use_summary=use_summary,
            )
            page.timings["llm"] = round(time.perf_counter() - t0, 3)
            issue_set = set(res.ocr_issues)
            for r in page.regions:
                if not r.human_edited_translation:
                    r.translation = res.translations.get(str(r.id), r.translation)
                r.ocr_issue = r.id in issue_set
            if res.page_summary:
                page.page_summary = res.page_summary
                if summary_was_auto:
                    self.project.story_summary = self._auto_joined_summaries()
            self.save()
            return self.retypeset_page(page_id)

    def retypeset_page(self, page_id: str, consistent_font_size: bool = True) -> PageState:
        """Re-render final page and overlay from current `cleaned.png` and region translations/polygons."""
        with self.lock:
            page = self.project.get_page(page_id)
            if page is None:
                raise KeyError(f"Unknown page: {page_id}")
            pdir = self.page_dir(page_id)
            cleaned = cv2.imread(str(pdir / "cleaned.png"))
            if cleaned is None:
                cleaned = self._load_original(page_id)
            t0 = time.perf_counter()
            font_path, font_idx = self.font
            final, geom = typeset_page(
                cleaned,
                page.regions,
                font_path=font_path,
                font_index=font_idx,
                consistent_size=consistent_font_size,
            )
            page.timings["typeset"] = round(time.perf_counter() - t0, 3)
            cv2.imwrite(str(pdir / "final.png"), final)
            cv2.imwrite(str(pdir / "overlay.png"), render_final_overlay(final, page.regions, geom))
            self.save()
            return page
