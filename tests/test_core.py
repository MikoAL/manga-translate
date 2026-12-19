"""Unit tests for detection, procedural background fitting, typesetting, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from manga_translate.cleaning import LamaInpainter, ProceduralBackgroundFitter, TeleaInpainter, clean_region
from manga_translate.cli import _collect_pages
from manga_translate.detection import (
    TextDetectionResult,
    _nms_xyxy,
    extract_frameless_regions,
    extract_text_mask_and_classify,
    simplify_polygon,
    sort_reading_order,
)
from manga_translate.evaluation import compute_cer, compute_chrf
from manga_translate.models import PageState, Region
from manga_translate.pipeline import MangaPipeline
from manga_translate.translation import LLMTranslator, TranslationResult, _parse_json_response, draw_set_of_mark
from manga_translate.typesetting import _normalize_text, compute_text_area, find_cjk_font, fit_vertical, typeset_page


def test_simplify_polygon_respects_max_vertices() -> None:
    angles = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    circle = np.stack([100 + 50 * np.cos(angles), 100 + 50 * np.sin(angles)], axis=1)
    simp = simplify_polygon(circle, max_vertices=12)
    assert 3 <= len(simp) <= 12
    assert simp.shape[1] == 2


def test_sort_reading_order_panel_aware() -> None:
    # Two side-by-side panels: right panel (x=500..900) should come before left panel (x=50..450).
    frames = [[50, 50, 400, 400], [500, 50, 400, 400]]
    items = [
        {"name": "left_panel", "polygon": np.array([[100, 100], [200, 100], [200, 200], [100, 200]])},
        {"name": "right_panel_bottom", "polygon": np.array([[600, 300], [700, 300], [700, 380], [600, 380]])},
        {"name": "right_panel_top", "polygon": np.array([[750, 80], [850, 80], [850, 150], [750, 150]])},
    ]
    ordered = sort_reading_order(items, (1000, 1000), frames=frames)
    assert [x["name"] for x in ordered] == ["right_panel_top", "right_panel_bottom", "left_panel"]


def test_classify_solid_bubble_and_extract_mask() -> None:
    img = np.full((240, 240), 250, dtype=np.uint8)
    poly = np.array([[30, 30], [210, 30], [210, 210], [30, 210]], dtype=np.int32)
    # Draw black text strokes inside.
    cv2.line(img, (110, 70), (110, 170), 10, 5)
    cv2.line(img, (130, 80), (130, 160), 10, 5)

    info = extract_text_mask_and_classify(img, poly, source="bubble")
    assert info["kind"] == "solid"
    assert info["bg_color"] >= 240
    assert info["uniformity"] >= 0.95
    assert info["text_mask"] is not None
    assert info["text_mask"][120, 110] > 0


def test_procedural_fitter_reconstructs_gradient() -> None:
    h, w = 180, 180
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gt_gray = np.clip(120.0 + 0.45 * xx + 0.30 * yy, 0, 255).astype(np.uint8)
    gt_bgr = cv2.cvtColor(gt_gray, cv2.COLOR_GRAY2BGR)
    poly = np.array([[10, 10], [170, 10], [170, 170], [10, 170]], dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(mask, (75, 65), (105, 115), 255, -1)
    corrupted = gt_bgr.copy()
    corrupted[mask > 0] = (0, 0, 0)

    fitter = ProceduralBackgroundFitter()
    res = fitter.fit_and_inpaint(corrupted, poly, mask)
    mae = float(np.mean(np.abs(gt_bgr[mask > 0].astype(np.float32) - res.image[mask > 0].astype(np.float32))))
    assert res.model_type == "gradient"
    assert mae < 2.0


def test_procedural_fitter_reconstructs_screentone() -> None:
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Periodic 45-degree halftone dots with period 6px.
    dot = ProceduralBackgroundFitter._dot_pattern(xx, yy, np.pi / 4.0, 6.0, 0.2, 0.3, 0.32, 0.07)
    gt_gray = np.clip(235.0 - 110.0 * dot, 0, 255).astype(np.uint8)
    gt_bgr = cv2.cvtColor(gt_gray, cv2.COLOR_GRAY2BGR)
    poly = np.array([[8, 8], [152, 8], [152, 152], [8, 152]], dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(mask, (70, 50), (70, 110), 255, 8)
    cv2.line(mask, (90, 50), (90, 110), 255, 8)
    corrupted = gt_bgr.copy()
    corrupted[mask > 0] = (0, 0, 0)

    fitter = ProceduralBackgroundFitter(nelder_mead_iters=140)
    res = fitter.fit_and_inpaint(corrupted, poly, mask)
    mse = float(np.mean((gt_bgr[mask > 0].astype(np.float32) - res.image[mask > 0].astype(np.float32)) ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6))
    assert res.model_type == "screentone"
    assert psnr > 20.0


def test_clean_region_telea_and_fill() -> None:
    img = np.full((100, 100, 3), 240, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[40:60, 45:55] = 255
    img[mask > 0] = (10, 10, 10)
    r = Region(id=1, polygon=[[10, 10], [90, 10], [90, 90], [10, 90]], bg_color=240, clean_method="fill")

    out_fill = clean_region(img, r, mask)
    assert int(out_fill[50, 50, 0]) == 240

    out_telea = clean_region(img, r, mask, telea=TeleaInpainter(), method_override="telea")
    assert int(out_telea[50, 50, 0]) > 220


def test_typesetting_vertical_horizontal_and_consistency() -> None:
    font_path, font_idx = find_cjk_font()
    canvas = np.full((600, 600, 3), 255, dtype=np.uint8)
    regions = [
        # Tall vertical dialogue bubble
        Region(id=1, polygon=[[40, 40], [160, 40], [160, 320], [40, 320]], translation="你說什麼？這怎麼可能！", orientation="auto"),
        # Very wide flat bubble -> should auto-select horizontal
        Region(id=2, polygon=[[200, 40], [560, 40], [560, 130], [200, 130]], translation="請往這邊走，小心台階。", orientation="auto"),
        # Short exclamation bubble that would blow up in size without page consistency
        Region(id=3, polygon=[[200, 200], [360, 200], [360, 380], [200, 380]], translation="啊！", orientation="auto"),
        # Another regular bubble so median is established
        Region(id=4, polygon=[[400, 200], [540, 200], [540, 460], [400, 460]], translation="我們必須趕在天黑之前回到鎮上才行。", orientation="auto"),
    ]

    final_c, _ = typeset_page(canvas, regions, font_path=font_path, font_index=font_idx, consistent_size=True)
    assert final_c.shape == canvas.shape
    assert all(not r.typeset_failed for r in regions)
    assert regions[0].rendered_orientation == "vertical"
    assert regions[1].rendered_orientation == "horizontal"
    # Consistency should cap the 2-char exclamation bubble below max_size=44.
    assert regions[2].font_size < 44


def test_metrics_cer_and_chrf() -> None:
    assert compute_cer("だからっ", "だからっ") == 0.0
    assert compute_cer("だから", "だからっ") == pytest.approx(0.25)
    assert compute_chrf(["這是不可能的！"], ["這是不可能的！"]) == 100.0
    assert compute_chrf(["完全不同的句子"], ["今天天氣真好"]) < 20.0


def test_sort_reading_order_interleaves_unframed_and_tall_panels() -> None:
    # Top-of-page frameless banner above a tall right panel and two stacked left panels.
    frames = [
        [500, 100, 400, 800],  # tall right panel
        [50, 100, 400, 380],   # top-left panel
        [50, 520, 400, 380],   # bottom-left panel
    ]
    items = [
        {"name": "left_bottom", "polygon": np.array([[100, 600], [200, 600], [200, 700], [100, 700]])},
        {"name": "left_top", "polygon": np.array([[100, 150], [200, 150], [200, 250], [100, 250]])},
        {"name": "right_tall", "polygon": np.array([[650, 400], [750, 400], [750, 550], [650, 550]])},
        {"name": "top_frameless", "polygon": np.array([[700, 10], [880, 10], [880, 70], [700, 70]])},
    ]
    ordered = sort_reading_order(items, (1000, 1000), frames=frames)
    assert [x["name"] for x in ordered] == ["top_frameless", "right_tall", "left_top", "left_bottom"]


def test_nms_and_extract_frameless_regions() -> None:
    boxes = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [200, 200, 260, 260]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.85], dtype=np.float32)
    assert _nms_xyxy(boxes, scores, iou_thresh=0.45) == [0, 2]

    bubbles = [{"polygon": np.array([[10, 10], [100, 10], [100, 100], [10, 100]], dtype=np.int32)}]
    seg = np.zeros((300, 300), dtype=np.uint8)
    seg[20:80, 20:80] = 255
    seg[180:220, 180:220] = 255
    ctd_res = TextDetectionResult(
        blocks=[
            {"bbox": [20, 20, 60, 60], "score": 0.9},     # inside bubble -> skip
            {"bbox": [175, 175, 50, 50], "score": 0.88},  # outside bubble -> keep
        ],
        seg_mask=seg,
        seg_prob=seg.astype(np.float32) / 255.0,
    )
    frameless = extract_frameless_regions((300, 300), bubbles, ctd_res)
    assert len(frameless) == 1
    assert frameless[0]["source"] == "frameless"


def test_manual_frameless_kind_override_uses_ctd_mask() -> None:
    gray = np.full((120, 120), 180, dtype=np.uint8)
    ctd_seg = np.zeros((120, 120), dtype=np.uint8)
    ctd_seg[45:75, 55:65] = 255
    poly = np.array([[20, 20], [100, 20], [100, 100], [20, 100]], dtype=np.int32)

    info = extract_text_mask_and_classify(
        gray,
        poly,
        source="manual",
        ctd_seg_mask=ctd_seg,
        kind_override="frameless",
    )
    assert info["kind"] == "frameless"
    assert info["text_mask"] is not None
    assert info["text_mask"][60, 60] > 0


def test_lama_inpainter_pads_nonsquare_edge_crop() -> None:
    class _FakeSession:
        def __init__(self) -> None:
            self.last_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None

        def run(self, _outputs, inputs):
            img_in = inputs["image"]
            mask_in = inputs["mask"]
            self.last_shapes = (img_in.shape, mask_in.shape)
            # Return constant light-gray RGB image in [0, 255]
            return [np.full_like(img_in, 200.0)]

    inp = LamaInpainter.__new__(LamaInpainter)
    fake = _FakeSession()
    inp.session = fake  # type: ignore[assignment]

    # Tall narrow image where pad_scale * bh > image width, forcing square padding.
    img = np.full((240, 80, 3), 255, dtype=np.uint8)
    mask = np.zeros((240, 80), dtype=np.uint8)
    mask[80:160, 25:55] = 255
    img[mask > 0] = (0, 0, 0)

    out = inp.inpaint(img, mask, (10, 40, 60, 160))
    assert fake.last_shapes == ((1, 3, 512, 512), (1, 1, 512, 512))
    assert int(out[120, 40, 0]) == 200
    assert int(out[10, 10, 0]) == 255


def test_color_preserving_fill_and_procedural() -> None:
    # Light yellow BGR bubble (B=190, G=245, R=250)
    img = np.full((140, 140, 3), (190, 245, 250), dtype=np.uint8)
    poly = [[10, 10], [130, 10], [130, 130], [10, 130]]
    mask = np.zeros((140, 140), dtype=np.uint8)
    mask[55:85, 60:80] = 255
    img[mask > 0] = (10, 10, 10)

    r = Region(id=1, polygon=poly, bg_color=240, clean_method="fill")
    out_fill = clean_region(img, r, mask)
    assert tuple(int(v) for v in out_fill[70, 70]) == (190, 245, 250)

    # Procedural should also preserve the yellow chroma tint.
    out_proc = clean_region(img, r, mask, procedural=ProceduralBackgroundFitter(), method_override="procedural")
    b, g, red = (int(v) for v in out_proc[70, 70])
    assert red - b >= 45 and g - b >= 40

    # Explicit manual bg_color override should be respected.
    r_override = Region(id=2, polygon=poly, bg_color=210, clean_method="fill", human_edited_bg_color=True)
    out_manual = clean_region(img, r_override, mask)
    assert tuple(int(v) for v in out_manual[70, 70]) == (210, 210, 210)


def test_parse_json_and_llm_retry_and_vision_fallback() -> None:
    assert _parse_json_response('{"translations": {"1": "你好"}}')["translations"]["1"] == "你好"
    assert _parse_json_response('```json\n{"translations": {"1": "測試"}}\n```')["translations"]["1"] == "測試"
    assert _parse_json_response('Here is the JSON:\n{"translations": {"1": "成功"}}\nThanks!')["translations"]["1"] == "成功"

    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            n = len(calls)
            if n == 1:
                raise RuntimeError("This model does not support image_url vision inputs")
            if n == 2:
                raise RuntimeError("Transient 503 error on fallback")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"translations": {"1": "測試成功"}, "page_summary": "本頁摘要", "ocr_issues": [1]}'
                        ),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40),
            )

    tr = LLMTranslator.__new__(LLMTranslator)
    tr.model = "fake-model"
    tr.retry_backoff = 0.0
    tr.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))  # type: ignore[assignment]

    marked = np.full((100, 100, 3), 255, dtype=np.uint8)
    regions = [Region(id=1, polygon=[[10, 10], [90, 10], [90, 90], [10, 90]], ocr_text="テスト")]
    res = tr.translate_page(marked, regions, story_summary="前情", use_image=True, use_summary=True)

    assert res.used_image is False
    assert res.translations == {"1": "測試成功"}
    assert res.page_summary == "本頁摘要"
    assert res.ocr_issues == [1]
    assert len(calls) == 3


def test_typesetting_preserves_latin_spaces_manual_breaks_and_vertical_punct() -> None:
    assert _normalize_text("Mr. Smith 說《你好》─世界", vertical=True) == "Mr. Smith說︽你好︾︱世界"
    assert _normalize_text("第一行\n第二行", vertical=True) == "第一行\n第二行"

    poly = np.array([[20, 20], [180, 20], [180, 260], [20, 260]], dtype=np.int32)
    area, center = compute_text_area((300, 300), poly)
    assert area is not None and center is not None
    fit = fit_vertical(area, center, "甲乙\n丙丁戊")
    assert fit is not None
    assert fit.chunks == ["甲乙", "丙丁戊"]


def test_pipeline_page_id_atomic_save_and_story_summary_integrity(tmp_path: Path) -> None:
    assert MangaPipeline.make_page_id(Path("data/open-mantra/images/rasetugari/ja/038.jpg")) == "rasetugari_038"
    assert MangaPipeline.make_page_id(Path("manga/ch1/001.jpg")) == "ch1_001"
    assert MangaPipeline.make_page_id(Path("manga/ch2/001.jpg")) == "ch2_001"

    pipe = MangaPipeline(project_dir=tmp_path / "proj", use_frameless=False, local_files_only=True)
    with pytest.raises(ValueError):
        pipe.resolve_page_dir("../escape", create=False)

    # Seed two pages and verify retranslate_page on page 1 does NOT leak page 2's summary and preserves human edits.
    img = np.full((200, 200, 3), 255, dtype=np.uint8)
    for pid, summ in (("p1", "第一頁劇情"), ("p2", "第二頁劇情")):
        pdir = pipe.page_dir(pid)
        cv2.imwrite(str(pdir / "original.png"), img)
        cv2.imwrite(str(pdir / "cleaned.png"), img)
        pipe.project.pages.append(
            PageState(
                page_id=pid,
                image_path=str(pdir / "original.png"),
                width=200,
                height=200,
                page_summary=summ,
                regions=[
                    Region(id=1, polygon=[[20, 20], [100, 20], [100, 180], [20, 180]], ocr_text="あ", translation="人工譯文", human_edited_translation=True),
                    Region(id=2, polygon=[[110, 20], [180, 20], [180, 180], [110, 180]], ocr_text="い", translation="舊譯文"),
                ],
            )
        )
    pipe.project.story_summary = "第一頁劇情\n第二頁劇情"
    pipe.save()

    seen_summaries: list[str] = []

    class _FakeTranslator:
        def translate_page(self, _marked, _regions, story_summary="", **_kwargs):
            seen_summaries.append(story_summary)
            return TranslationResult(
                translations={"1": "不應覆蓋", "2": "新譯文"},
                page_summary="更新後第一頁",
                ocr_issues=[],
                used_image=True,
                model="fake",
            )

    pipe._translator = _FakeTranslator()  # type: ignore[assignment]
    pipe.retranslate_page("p1")

    assert seen_summaries == [""]
    p1 = pipe.project.get_page("p1")
    assert p1 is not None
    assert p1.regions[0].translation == "人工譯文"
    assert p1.regions[1].translation == "新譯文"
    assert pipe.project.story_summary == "更新後第一頁\n第二頁劇情"


def test_cli_collect_pages(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"1")
    (tmp_path / "b.png").write_bytes(b"2")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    collected = _collect_pages([tmp_path])
    assert [p.name for p in collected] == ["a.jpg", "b.png"]
