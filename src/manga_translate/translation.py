"""Stage 2B: Manga OCR, Set-of-Mark visual prompting, and multimodal LLM translation."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from manga_ocr import MangaOcr
from openai import OpenAI
from PIL import Image

from .detection import PALETTE
from .models import Region

DEFAULT_LLM_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = """You are a professional manga translator. Translate Japanese manga dialogue into natural Traditional Chinese as used in Taiwan (繁體中文，台灣用語). Never use Simplified Chinese or Mainland-specific wording.
Keep each line concise enough to fit its speech bubble, keep character names and tone consistent with the story summary, and respect who is speaking in the scene."""

USER_PROMPT_MULTIMODAL = """The image is one manga page. Every text region is outlined in a distinct colour and labelled with a number.
OCR text for each region (it may contain mistakes; use the image to verify and correct them):
{ocr}

Story so far:
{summary}

Return valid JSON in exactly this shape:
{{"translations": {{"1": "譯文", "2": "譯文"}}, "page_summary": "一到兩句話描述本頁劇情（繁體中文）", "ocr_issues": [3]}}
"translations" must have one entry per region number. "ocr_issues" lists integer region numbers whose OCR looked wrong (empty list if none)."""

USER_PROMPT_TEXT_ONLY = """Translate the following Japanese manga dialogue regions from one page into natural Traditional Chinese (Taiwan usage).
OCR text for each region (in reading order; may contain minor OCR noise):
{ocr}

Story so far:
{summary}

Return valid JSON in exactly this shape:
{{"translations": {{"1": "譯文", "2": "譯文"}}, "page_summary": "一到兩句話描述本頁劇情（繁體中文）", "ocr_issues": [3]}}
"translations" must have one entry per region number. "ocr_issues" lists integer region numbers whose OCR looked garbled or wrong (empty list if none)."""


class MangaOcrEngine:
    """Thin wrapper around manga-ocr with clean region cropping."""

    def __init__(self) -> None:
        self.engine = MangaOcr()

    def recognize_region(
        self,
        image: np.ndarray,
        polygon: np.ndarray,
        text_mask: np.ndarray | None = None,
        pad: int = 4,
    ) -> str:
        h, w = image.shape[:2]
        x, y, bw, bh = cv2.boundingRect(np.asarray(polygon, dtype=np.int32))
        if text_mask is not None and (text_mask > 0).any():
            ys, xs = np.nonzero(text_mask > 0)
            tx0, ty0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            tx1, ty1 = min(w, int(xs.max()) + 1 + pad), min(h, int(ys.max()) + 1 + pad)
            if (tx1 - tx0) >= 8 and (ty1 - ty0) >= 8:
                crop = image[ty0:ty1, tx0:tx1]
                return str(self.engine(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))).strip()

        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            return ""
        return str(self.engine(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))).strip()

    def recognize_page(
        self,
        image: np.ndarray,
        regions: list[Region],
        text_masks: dict[int, np.ndarray | None] | None = None,
    ) -> None:
        for region in regions:
            mask = text_masks.get(region.id) if text_masks else None
            region.ocr_text = self.recognize_region(image, np.asarray(region.polygon, dtype=np.int32), mask)


def draw_set_of_mark(image: np.ndarray, regions: list[Region]) -> np.ndarray:
    """Render Set-of-Mark annotations: distinct colour polygon borders + high-contrast numbered badges."""
    out = image.copy()
    for r in regions:
        poly = np.asarray(r.polygon, dtype=np.int32)
        color = PALETTE[(r.id - 1) % len(PALETTE)]
        cv2.polylines(out, [poly], True, color, 4)
        x, y, _w, _h = cv2.boundingRect(poly)
        label = str(r.id)
        pos = (max(4, x + 2), max(28, y + 28))
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 7)
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    return out


def _parse_json_response(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Recover JSON object if the model wrapped it in explanatory prose.
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be a JSON object")
    return parsed


@dataclass
class TranslationResult:
    translations: dict[str, str]
    page_summary: str
    ocr_issues: list[int]
    used_image: bool
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMTranslator:
    """OpenAI-compatible multimodal/text LLM translator (defaults to DeepSeek API)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        retry_backoff: float = 1.0,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Missing API key: set DEEPSEEK_API_KEY or OPENAI_API_KEY in .env or environment")
        self.base_url = base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
        self.model = model or os.environ.get("MANGA_LLM_MODEL") or DEFAULT_LLM_MODEL
        self.timeout = timeout
        self.retry_backoff = retry_backoff
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout)

    def translate_page(
        self,
        marked_image: np.ndarray | None,
        regions: list[Region],
        story_summary: str = "",
        use_image: bool = True,
        use_summary: bool = True,
        max_image_dim: int = 1400,
    ) -> TranslationResult:
        if not regions:
            return TranslationResult(
                translations={},
                page_summary="",
                ocr_issues=[],
                used_image=False,
                model=self.model,
            )

        ocr_lines = "\n".join(f"{r.id}: {r.ocr_text}" for r in regions)
        summary_text = (story_summary or "（故事開頭）") if use_summary else "（無提供前情摘要）"

        send_image = use_image and marked_image is not None
        if send_image:
            scale = max_image_dim / max(marked_image.shape[:2])
            small = (
                cv2.resize(marked_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else marked_image
            )
            ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise RuntimeError("Failed to JPEG-encode Set-of-Mark image")
            b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": USER_PROMPT_MULTIMODAL.format(ocr=ocr_lines, summary=summary_text)},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]
        else:
            user_content = USER_PROMPT_TEXT_ONLY.format(ocr=ocr_lines, summary=summary_text)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        last_err: Exception | None = None
        max_attempts = 3
        for attempt in range(max_attempts):
            token_budget = 8192 if attempt == 0 else 16384
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    response_format={"type": "json_object"},
                    max_tokens=token_budget,
                    messages=messages,
                )
            except Exception as exc:
                err_msg = str(exc).lower()
                if send_image and ("image_url" in err_msg or "vision" in err_msg or "multimodal" in err_msg):
                    send_image = False
                    messages[1]["content"] = USER_PROMPT_TEXT_ONLY.format(ocr=ocr_lines, summary=summary_text)
                    try:
                        resp = self.client.chat.completions.create(
                            model=self.model,
                            response_format={"type": "json_object"},
                            max_tokens=token_budget,
                            messages=messages,
                        )
                    except Exception as fallback_exc:
                        last_err = fallback_exc
                        if attempt < max_attempts - 1 and self.retry_backoff > 0:
                            time.sleep(min(self.retry_backoff * (2**attempt), 4.0))
                        continue
                else:
                    last_err = exc
                    if attempt < max_attempts - 1 and self.retry_backoff > 0:
                        time.sleep(min(self.retry_backoff * (2**attempt), 4.0))
                    continue

            content = resp.choices[0].message.content or ""
            if not content.strip():
                last_err = RuntimeError(f"Empty LLM response (finish_reason={resp.choices[0].finish_reason})")
                if attempt < max_attempts - 1 and self.retry_backoff > 0:
                    time.sleep(min(self.retry_backoff * (2**attempt), 4.0))
                continue
            try:
                data = _parse_json_response(content)
                break
            except Exception as exc:
                last_err = exc
                if attempt < max_attempts - 1 and self.retry_backoff > 0:
                    time.sleep(min(self.retry_backoff * (2**attempt), 4.0))
                continue
        else:
            raise RuntimeError(f"LLM translation failed after {max_attempts} attempts: {last_err}")

        translations = {str(k): str(v) for k, v in (data.get("translations") or {}).items()}
        issues: list[int] = []
        for item in data.get("ocr_issues") or []:
            try:
                issues.append(int(item))
            except (TypeError, ValueError):
                pass

        usage = getattr(resp, "usage", None)
        return TranslationResult(
            translations=translations,
            page_summary=str(data.get("page_summary") or "").strip(),
            ocr_issues=issues,
            used_image=send_image,
            model=self.model,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )
