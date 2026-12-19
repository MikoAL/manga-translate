"""API & end-to-end integration tests for the FastAPI human-in-the-loop review UI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from manga_translate.models import PageState, Region
from manga_translate.web.app import create_app


def _seed_project(tmp_path: Path) -> Path:
    project_dir = tmp_path / "proj"
    app = create_app(project_dir=project_dir, use_frameless=False, local_files_only=True)
    pipeline = app.state.pipeline

    img = np.full((400, 400, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (180, 300), (255, 255, 255), -1)
    cv2.rectangle(img, (40, 40), (180, 300), (0, 0, 0), 3)
    cv2.line(img, (110, 90), (110, 230), (15, 15, 15), 6)

    pdir = pipeline.page_dir("demo_001")
    cv2.imwrite(str(pdir / "original.png"), img)
    cv2.imwrite(str(pdir / "cleaned.png"), img)
    cv2.imwrite(str(pdir / "final.png"), img)
    cv2.imwrite(str(pdir / "overlay.png"), img)

    page = PageState(
        page_id="demo_001",
        image_path=str(pdir / "original.png"),
        width=400,
        height=400,
        regions=[
            Region(
                id=1,
                polygon=[[45, 45], [175, 45], [175, 295], [45, 295]],
                kind="solid",
                clean_method="fill",
                bg_color=255,
                ocr_text="テスト",
                ocr_issue=True,
                translation="測試文字",
            )
        ],
    )
    pipeline.project.pages.append(page)
    pipeline.save()
    return project_dir


def test_review_studio_full_edit_flow(tmp_path: Path) -> None:
    project_dir = _seed_project(tmp_path)
    app = create_app(project_dir=project_dir, use_frameless=False, local_files_only=True)
    client = TestClient(app)

    # 1. Serve UI shell & project state
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Manga Translate Studio" in r_idx.text

    proj = client.get("/api/project").json()
    assert len(proj["pages"]) == 1
    assert proj["pages"][0]["page_id"] == "demo_001"

    # 2. Fetch page image layers
    r_img = client.get("/api/pages/demo_001/image/original")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/png"

    # 3. Patch region translation, kind, orientation -> tracks human_edits
    r_patch = client.patch(
        "/api/pages/demo_001/regions/1",
        json={
            "translation": "修正後的繁體中文譯文！",
            "ocr_issue": False,
            "orientation": "vertical",
            "polygon": [[48, 48], [172, 48], [172, 292], [48, 292]],
        },
    )
    assert r_patch.status_code == 200
    updated = r_patch.json()
    assert updated["translation"] == "修正後的繁體中文譯文！"
    assert updated["human_edited_translation"] is True
    assert updated["human_edited_polygon"] is True

    # 4. Create a manual region
    r_create = client.post(
        "/api/pages/demo_001/regions",
        json={
            "polygon": [[220, 60], [360, 60], [360, 160], [220, 160]],
            "kind": "solid",
            "translation": "手動新增的框",
        },
    )
    assert r_create.status_code == 200
    new_id = r_create.json()["id"]
    assert new_id == 2

    # 5. Re-clean & re-typeset live
    r_reclean = client.post("/api/pages/demo_001/reclean")
    assert r_reclean.status_code == 200
    page_after = r_reclean.json()
    assert len(page_after["regions"]) == 2
    assert page_after["human_edits"]["polygon"] >= 2
    assert page_after["human_edits"]["translation"] >= 1
    assert (project_dir / "pages" / "demo_001" / "final.png").exists()
    assert (project_dir / "pages" / "demo_001" / "cleaned.png").exists()

    # 6. Delete manual region & update story summary
    r_del = client.delete(f"/api/pages/demo_001/regions/{new_id}")
    assert r_del.status_code == 200
    assert r_del.json()["remaining"] == 1

    r_sum = client.patch("/api/project/summary", json={"story_summary": "第一章：測試劇情"})
    assert r_sum.status_code == 200
    assert r_sum.json()["story_summary"] == "第一章：測試劇情"


def test_web_security_path_traversal_and_no_dir_creation(tmp_path: Path) -> None:
    project_dir = _seed_project(tmp_path)
    app = create_app(project_dir=project_dir, use_frameless=False, local_files_only=True)
    client = TestClient(app)

    # Unknown page must return 404 and MUST NOT create a directory under pages/.
    r_missing = client.get("/api/pages/does_not_exist/image/final")
    assert r_missing.status_code == 404
    assert not (project_dir / "pages" / "does_not_exist").exists()

    # Path traversal attempt must fail cleanly.
    r_trav = client.get("/api/pages/..%2Fuploads/image/final")
    assert r_trav.status_code in (400, 404)

    # Invalid layer returns 400; overlay layer is served properly.
    assert client.get("/api/pages/demo_001/image/secret").status_code == 400
    assert client.get("/api/pages/demo_001/image/overlay").status_code == 200


def test_patch_unchanged_polygon_and_bg_color_persistence(tmp_path: Path) -> None:
    project_dir = _seed_project(tmp_path)
    app = create_app(project_dir=project_dir, use_frameless=False, local_files_only=True)
    client = TestClient(app)

    orig_poly = [[45, 45], [175, 45], [175, 295], [45, 295]]
    r_patch = client.patch(
        "/api/pages/demo_001/regions/1",
        json={"polygon": orig_poly, "translation": "僅修改譯文", "bg_color": 230},
    )
    assert r_patch.status_code == 200
    data = r_patch.json()
    assert data["human_edited_polygon"] is False
    assert data["human_edited_translation"] is True
    assert data["human_edited_bg_color"] is True

    page = client.get("/api/pages/demo_001").json()
    assert page["human_edits"]["polygon"] == 0
    assert page["human_edits"]["translation"] == 1

    # Re-clean should preserve the manually edited bg_color.
    after_reclean = client.post("/api/pages/demo_001/reclean").json()
    assert after_reclean["regions"][0]["bg_color"] == 230

    # Changing kind without clean_method auto-updates clean_method.
    r_kind = client.patch("/api/pages/demo_001/regions/1", json={"kind": "screentone"})
    assert r_kind.status_code == 200
    assert r_kind.json()["clean_method"] == "lama"

    # Out-of-range bg_color is rejected with 422.
    assert client.patch("/api/pages/demo_001/regions/1", json={"bg_color": 300}).status_code == 422


def test_upload_validation_and_unique_page_id(tmp_path: Path) -> None:
    project_dir = _seed_project(tmp_path)
    app = create_app(project_dir=project_dir, use_frameless=False, local_files_only=True)
    client = TestClient(app)

    # Non-image payload must return 400.
    r_bad = client.post(
        "/api/pages/upload",
        files={"file": ("bad.png", b"not an image", "image/png")},
        data={"run_ocr": "false", "run_llm": "false"},
    )
    assert r_bad.status_code == 400

    # Mock process_page so upload test runs without downloading/invoking YOLO.
    pipeline = app.state.pipeline

    def _fake_process(dest: Path, page_id: str | None = None, **_kwargs) -> PageState:
        pid = page_id or dest.stem
        st = PageState(page_id=pid, image_path=str(dest), width=32, height=32)
        pipeline.project.pages.append(st)
        pipeline.save()
        return st

    pipeline.process_page = _fake_process  # type: ignore[method-assign]

    ok, encoded = cv2.imencode(".png", np.full((32, 32, 3), 255, dtype=np.uint8))
    assert ok
    png_bytes = encoded.tobytes()

    r1 = client.post("/api/pages/upload", files={"file": ("sample.png", png_bytes, "image/png")})
    r2 = client.post("/api/pages/upload", files={"file": ("sample.png", png_bytes, "image/png")})
    assert r1.status_code == 200 and r1.json()["page_id"] == "sample"
    assert r2.status_code == 200 and r2.json()["page_id"] == "sample_2"
