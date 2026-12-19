"""FastAPI backend for the human-in-the-loop manga translation review studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..models import BackgroundKind, CleanMethod, Orientation, Region, default_clean_method
from ..pipeline import MangaPipeline

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
ALLOWED_LAYERS = {
    "original": "original.png",
    "cleaned": "cleaned.png",
    "final": "final.png",
    "overlay": "overlay.png",
    "kinds": "kinds.png",
    "marks": "marks.jpg",
}


class RegionCreateRequest(BaseModel):
    polygon: list[list[int]] = Field(..., min_length=3)
    source: str = "manual"
    kind: BackgroundKind = "solid"
    clean_method: CleanMethod | None = None
    translation: str = ""
    ocr_text: str = ""
    orientation: Orientation = "auto"


class RegionPatchRequest(BaseModel):
    polygon: list[list[int]] | None = None
    kind: BackgroundKind | None = None
    clean_method: CleanMethod | None = None
    ocr_text: str | None = None
    ocr_issue: bool | None = None
    translation: str | None = None
    orientation: Orientation | None = None
    bg_color: int | None = Field(default=None, ge=0, le=255)


class StorySummaryPatch(BaseModel):
    story_summary: str


class RetranslateRequest(BaseModel):
    use_image: bool = True
    use_summary: bool = True


def create_app(
    project_dir: Path,
    use_frameless: bool = True,
    llm_model: str | None = None,
    local_files_only: bool = False,
) -> FastAPI:
    pipeline = MangaPipeline(
        project_dir=project_dir,
        use_frameless=use_frameless,
        llm_model=llm_model,
        local_files_only=local_files_only,
    )

    app = FastAPI(title="Manga Translate Review Studio", version="0.1.0")
    app.state.pipeline = pipeline
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/project")
    def get_project() -> dict[str, Any]:
        with pipeline.lock:
            return pipeline.project.to_dict()

    @app.patch("/api/project/summary")
    def update_summary(body: StorySummaryPatch) -> dict[str, Any]:
        with pipeline.lock:
            pipeline.project.story_summary = body.story_summary
            pipeline.save()
            return {"story_summary": pipeline.project.story_summary}

    @app.get("/api/pages/{page_id}")
    def get_page(page_id: str) -> dict[str, Any]:
        with pipeline.lock:
            page = pipeline.project.get_page(page_id)
            if page is None:
                raise HTTPException(status_code=404, detail=f"Page {page_id} not found")
            return page.to_dict()

    @app.get("/api/pages/{page_id}/image/{layer}")
    def get_page_image(page_id: str, layer: str) -> FileResponse:
        if layer not in ALLOWED_LAYERS:
            raise HTTPException(status_code=400, detail=f"Invalid layer: {layer}")
        with pipeline.lock:
            if pipeline.project.get_page(page_id) is None:
                raise HTTPException(status_code=404, detail=f"Page {page_id} not found")
        try:
            pdir = pipeline.resolve_page_dir(page_id, create=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        path = (pdir / ALLOWED_LAYERS[layer]).resolve()
        if not path.is_relative_to(pipeline.pages_dir.resolve()):
            raise HTTPException(status_code=400, detail="Invalid image path")
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Image layer {layer} not found for page {page_id}")
        media = "image/jpeg" if path.suffix == ".jpg" else "image/png"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "no-store"})

    @app.post("/api/pages/upload")
    async def upload_page(
        file: UploadFile = File(...),
        run_ocr: bool = Form(True),
        run_llm: bool = Form(False),
    ) -> dict[str, Any]:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 30 MB limit")

        decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

        uploads_dir = pipeline.project_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        raw_name = Path(file.filename or "page.png").name
        suffix = Path(raw_name).suffix.lower()
        if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
            suffix = ".png"
        try:
            base_id = pipeline.sanitize_page_id(Path(raw_name).stem)
        except ValueError:
            base_id = "page"

        with pipeline.lock:
            page_id = base_id
            counter = 2
            while pipeline.project.get_page(page_id) is not None:
                page_id = f"{base_id}_{counter}"
                counter += 1
        dest = uploads_dir / f"{page_id}{suffix}"
        dest.write_bytes(data)

        state = await run_in_threadpool(
            pipeline.process_page,
            dest,
            page_id=page_id,
            run_ocr=run_ocr,
            run_llm=run_llm,
        )
        return state.to_dict()

    @app.post("/api/pages/{page_id}/regions")
    def create_region(page_id: str, body: RegionCreateRequest) -> dict[str, Any]:
        with pipeline.lock:
            page = pipeline.project.get_page(page_id)
            if page is None:
                raise HTTPException(status_code=404, detail=f"Page {page_id} not found")
            next_id = max((r.id for r in page.regions), default=0) + 1
            region = Region(
                id=next_id,
                polygon=[[int(p[0]), int(p[1])] for p in body.polygon],
                source="manual",
                score=1.0,
                kind=body.kind,
                clean_method=body.clean_method or default_clean_method(body.kind),
                ocr_text=body.ocr_text,
                translation=body.translation,
                orientation=body.orientation,
                human_edited_polygon=True,
            )
            page.regions.append(region)
            page.human_edits["polygon"] = page.human_edits.get("polygon", 0) + 1
            pipeline.save()
            return region.to_dict()

    @app.patch("/api/pages/{page_id}/regions/{region_id}")
    def patch_region(page_id: str, region_id: int, body: RegionPatchRequest) -> dict[str, Any]:
        with pipeline.lock:
            page = pipeline.project.get_page(page_id)
            if page is None:
                raise HTTPException(status_code=404, detail=f"Page {page_id} not found")
            region = next((r for r in page.regions if r.id == region_id), None)
            if region is None:
                raise HTTPException(status_code=404, detail=f"Region {region_id} not found")

            if body.polygon is not None:
                if len(body.polygon) < 3:
                    raise HTTPException(status_code=400, detail="Polygon must have at least 3 vertices")
                new_poly = [[int(p[0]), int(p[1])] for p in body.polygon]
                if new_poly != region.polygon:
                    region.polygon = new_poly
                    region.human_edited_polygon = True
                    page.human_edits["polygon"] = page.human_edits.get("polygon", 0) + 1

            if body.kind is not None and body.kind != region.kind:
                region.kind = body.kind
                region.human_edited_kind = True
                page.human_edits["kind"] = page.human_edits.get("kind", 0) + 1
                if body.clean_method is None:
                    region.clean_method = default_clean_method(body.kind)

            if body.clean_method is not None and body.clean_method != region.clean_method:
                region.clean_method = body.clean_method
                region.human_edited_clean = True
                page.human_edits["clean"] = page.human_edits.get("clean", 0) + 1

            if body.ocr_text is not None:
                region.ocr_text = body.ocr_text

            if body.ocr_issue is not None:
                region.ocr_issue = body.ocr_issue

            if body.translation is not None and body.translation != region.translation:
                region.translation = body.translation
                region.human_edited_translation = True
                page.human_edits["translation"] = page.human_edits.get("translation", 0) + 1

            if body.orientation is not None and body.orientation != region.orientation:
                region.orientation = body.orientation
                page.human_edits["typeset"] = page.human_edits.get("typeset", 0) + 1

            if body.bg_color is not None and int(body.bg_color) != region.bg_color:
                region.bg_color = int(body.bg_color)
                region.human_edited_bg_color = True

            pipeline.save()
            return region.to_dict()

    @app.delete("/api/pages/{page_id}/regions/{region_id}")
    def delete_region(page_id: str, region_id: int) -> dict[str, Any]:
        with pipeline.lock:
            page = pipeline.project.get_page(page_id)
            if page is None:
                raise HTTPException(status_code=404, detail=f"Page {page_id} not found")
            before = len(page.regions)
            page.regions = [r for r in page.regions if r.id != region_id]
            if len(page.regions) == before:
                raise HTTPException(status_code=404, detail=f"Region {region_id} not found")
            page.human_edits["polygon"] = page.human_edits.get("polygon", 0) + 1
            pipeline.save()
            return {"deleted": region_id, "remaining": len(page.regions)}

    @app.post("/api/pages/{page_id}/reclean")
    def reclean_page(page_id: str) -> dict[str, Any]:
        try:
            state = pipeline.reclean_page(page_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.to_dict()

    @app.post("/api/pages/{page_id}/retypeset")
    def retypeset_page(page_id: str) -> dict[str, Any]:
        try:
            state = pipeline.retypeset_page(page_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return state.to_dict()

    @app.post("/api/pages/{page_id}/regions/{region_id}/reocr")
    def reocr_region(page_id: str, region_id: int) -> dict[str, Any]:
        try:
            region = pipeline.reocr_region(page_id, region_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return region.to_dict()

    @app.post("/api/pages/{page_id}/retranslate")
    def retranslate_page(page_id: str, body: RetranslateRequest | None = None) -> dict[str, Any]:
        req = body or RetranslateRequest()
        try:
            state = pipeline.retranslate_page(
                page_id,
                use_image=req.use_image,
                use_summary=req.use_summary,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return state.to_dict()

    return app
