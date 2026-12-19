"""Stage 2A: Text removal (solid fill, LaMa ONNX inpainting, OpenCV Telea, and procedural background fitting)."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize

from .models import CleanMethod, Region

logger = logging.getLogger(__name__)

LAMA_REPO = "Carve/LaMa-ONNX"
LAMA_FILE = "lama_fp32.onnx"


class LamaInpainter:
    """CPU ONNX wrapper for LaMa large-mask inpainting (512x512 square crops)."""

    def __init__(self, local_files_only: bool = False) -> None:
        try:
            path = hf_hub_download(LAMA_REPO, LAMA_FILE, local_files_only=True)
        except Exception:
            if local_files_only:
                raise
            path = hf_hub_download(LAMA_REPO, LAMA_FILE)
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        box: tuple[int, int, int, int],
        pad_scale: float = 1.5,
    ) -> np.ndarray:
        """Inpaint `mask > 0` inside a square crop around `box` and paste strictly on masked pixels."""
        h, w = mask.shape[:2]
        x, y, bw, bh = box
        side = max(64, int(max(bw, bh) * pad_scale))
        cx, cy = x + bw // 2, y + bh // 2
        x0 = max(0, cx - side // 2)
        y0 = max(0, cy - side // 2)
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        # Re-adjust origin if clipped against bottom/right edge.
        x0 = max(0, x1 - side)
        y0 = max(0, y1 - side)

        crop = image[y0:y1, x0:x1]
        mcrop = mask[y0:y1, x0:x1]
        if crop.size == 0 or not (mcrop > 0).any():
            return image.copy()

        # Pad non-square edge crops to a square before resizing to 512x512 so halftone
        # aspect ratios are preserved instead of stretched.
        ch, cw = crop.shape[:2]
        sq = max(ch, cw)
        pad_b = sq - ch
        pad_r = sq - cw
        if pad_b > 0 or pad_r > 0:
            crop_sq = cv2.copyMakeBorder(crop, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)
            mcrop_sq = cv2.copyMakeBorder(mcrop, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
        else:
            crop_sq = crop
            mcrop_sq = mcrop

        rgb = cv2.cvtColor(cv2.resize(crop_sq, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        # Use linear resize + slight dilation at 512x512 so anti-aliased stroke edges from
        # crop resizing never leak outside the mask and bias LaMa toward dark ink.
        m_resized = (cv2.resize(mcrop_sq, (512, 512), interpolation=cv2.INTER_LINEAR) > 10).astype(np.uint8)
        m = cv2.dilate(m_resized, np.ones((5, 5), np.uint8), iterations=1).astype(np.float32)
        out = self.session.run(
            None,
            {
                "image": (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None],
                "mask": m[None, None],
            },
        )[0][0].transpose(1, 2, 0)
        out_bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        out_bgr = cv2.resize(out_bgr, (sq, sq), interpolation=cv2.INTER_CUBIC)[:ch, :cw]

        result = image.copy()
        sel = mcrop > 0
        result[y0:y1, x0:x1][sel] = out_bgr[sel]
        return result


class TeleaInpainter:
    """Fast classical OpenCV Telea inpainting baseline."""

    def __init__(self, radius: int = 5) -> None:
        self.radius = radius

    def inpaint(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        box: tuple[int, int, int, int],
        pad: int = 24,
    ) -> np.ndarray:
        h, w = mask.shape[:2]
        x, y, bw, bh = box
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = image[y0:y1, x0:x1]
        mcrop = (mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
        if crop.size == 0 or not mcrop.any():
            return image.copy()
        restored = cv2.inpaint(crop, mcrop, self.radius, cv2.INPAINT_TELEA)
        result = image.copy()
        sel = mcrop > 0
        result[y0:y1, x0:x1][sel] = restored[sel]
        return result


@dataclass
class ProceduralFitResult:
    """Output of procedural background (gradient + halftone screentone) fitting."""

    image: np.ndarray
    model_type: str  # "gradient" or "screentone"
    params: dict[str, Any]
    obs_mae: float
    obs_psnr: float


class ProceduralBackgroundFitter:
    """Parametric background generator + grid-search / Nelder-Mead optimizer for gradients and screentones.

    Models a manga bubble background as:
      I(x, y) = c0 + gx * x_n + gy * y_n + amp * dot_grid(x, y; theta, period, px, py, radius, sharpness)

    1. Fits a planar luminance gradient in closed form on observed (non-text) interior pixels.
    2. Detects candidate halftone periods & angles via 2D FFT on gradient residuals.
    3. Runs a coarse phase grid search followed by Nelder-Mead optimization minimizing MAE on observed pixels.
    4. Selects halftone model only when it improves fit over pure gradient by a meaningful margin.
    """

    def __init__(self, max_opt_pixels: int = 2500, nelder_mead_iters: int = 120) -> None:
        self.max_opt_pixels = max_opt_pixels
        self.nelder_mead_iters = nelder_mead_iters

    @staticmethod
    def _dot_pattern(
        xs: np.ndarray,
        ys: np.ndarray,
        theta: float,
        period: float,
        px: float,
        py: float,
        radius: float,
        sharpness: float,
    ) -> np.ndarray:
        c, s = np.cos(theta), np.sin(theta)
        inv_p = 1.0 / max(1.5, period)
        u = (xs * c + ys * s) * inv_p + px
        v = (-xs * s + ys * c) * inv_p + py
        du = u - np.round(u)
        dv = v - np.round(v)
        dist = np.sqrt(du * du + dv * dv)
        # Smooth circular dot kernel in (0, 1).
        z = np.clip((dist - radius) / max(0.02, sharpness), -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(z))

    @staticmethod
    def _find_fft_candidates(
        residual_patch: np.ndarray,
        obs_patch: np.ndarray,
        top_k: int = 3,
    ) -> list[tuple[float, float]]:
        """Extract top candidate (theta, period) pairs from 2D FFT of observed residuals."""
        ph, pw = residual_patch.shape
        if min(ph, pw) < 16:
            return [(np.pi / 4.0, 4.0), (0.0, 4.0)]

        work = np.zeros_like(residual_patch, dtype=np.float32)
        work[obs_patch] = residual_patch[obs_patch]
        wy = np.hanning(ph)[:, None]
        wx = np.hanning(pw)[None, :]
        spec = np.abs(np.fft.fftshift(np.fft.fft2(work * wy * wx)))

        cy, cx = ph // 2, pw // 2
        fy = (np.arange(ph) - cy)[:, None] / float(ph)
        fx = (np.arange(pw) - cx)[None, :] / float(pw)
        freq = np.hypot(fx, fy)
        # Valid manga screentone period range: 2.2 .. 14.0 pixels.
        valid = (freq >= 1.0 / 14.0) & (freq <= 1.0 / 2.2)
        if not valid.any():
            return [(np.pi / 4.0, 4.0), (0.0, 4.0)]

        masked_spec = np.where(valid, spec, 0.0)
        flat_idx = np.argsort(masked_spec.ravel())[::-1]
        candidates: list[tuple[float, float]] = []
        for idx in flat_idx[:200]:
            if masked_spec.ravel()[idx] <= 0:
                break
            iy, ix = divmod(int(idx), pw)
            f_val = float(freq[iy, ix])
            period = 1.0 / f_val
            theta = float(np.arctan2(fy[iy, 0], fx[0, ix]) % (np.pi / 2.0))
            # De-duplicate nearby candidates.
            if all(abs(period - p0) > 0.6 or abs(theta - t0) > 0.12 for t0, p0 in candidates):
                candidates.append((theta, period))
                if len(candidates) >= top_k:
                    break
        if not candidates:
            candidates = [(np.pi / 4.0, 4.0), (0.0, 4.0)]
        return candidates

    def fit_and_inpaint(
        self,
        image: np.ndarray,
        polygon: np.ndarray,
        text_mask: np.ndarray,
    ) -> ProceduralFitResult:
        """Fit a parametric background to non-text interior pixels and synthesize text pixels."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) if image.ndim == 3 else image.astype(np.float32)
        h, w = gray.shape[:2]
        poly = np.asarray(polygon, dtype=np.int32)
        x, y, bw, bh = cv2.boundingRect(poly)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly], 255)
        k = max(3, int(0.05 * min(bw, bh)))
        inner = cv2.erode(poly_mask, np.ones((k, k), np.uint8))

        tm_crop = text_mask[y0:y1, x0:x1] > 0
        inner_crop = inner[y0:y1, x0:x1] > 0
        near_text = cv2.dilate(tm_crop.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2) > 0
        obs_crop = inner_crop & (~near_text)
        if int(obs_crop.sum()) < 40:
            obs_crop = inner_crop & (~tm_crop)
        if int(obs_crop.sum()) < 20 or not tm_crop.any():
            return ProceduralFitResult(
                image=image.copy(),
                model_type="gradient",
                params={"fallback": True},
                obs_mae=0.0,
                obs_psnr=40.0,
            )

        patch = gray[y0:y1, x0:x1]
        ph, pw = patch.shape
        oy, ox = np.nonzero(obs_crop)
        ovals = patch[oy, ox]

        # Normalized coordinates for linear gradient.
        ox_n = (ox - pw / 2.0) / max(1.0, pw / 2.0)
        oy_n = (oy - ph / 2.0) / max(1.0, ph / 2.0)
        design_g = np.column_stack([np.ones_like(ox_n), ox_n, oy_n])
        g_coef, *_ = np.linalg.lstsq(design_g, ovals, rcond=None)
        g_pred_obs = np.clip(design_g @ g_coef, 0.0, 255.0)
        grad_mae = float(np.mean(np.abs(ovals - g_pred_obs)))
        grad_mse = float(np.mean((ovals - g_pred_obs) ** 2))
        grad_psnr = float(10.0 * np.log10((255.0 ** 2) / max(grad_mse, 1e-6)))

        # Compute full-patch gradient prediction and observed residual.
        yy_all, xx_all = np.mgrid[0:ph, 0:pw].astype(np.float32)
        xx_n = (xx_all - pw / 2.0) / max(1.0, pw / 2.0)
        yy_n = (yy_all - ph / 2.0) / max(1.0, ph / 2.0)
        grad_patch = np.clip(g_coef[0] + g_coef[1] * xx_n + g_coef[2] * yy_n, 0.0, 255.0)

        best_patch = grad_patch
        best_type = "gradient"
        best_mae = grad_mae
        best_psnr = grad_psnr
        best_params: dict[str, Any] = {
            "c0": round(float(g_coef[0]), 2),
            "gx": round(float(g_coef[1]), 2),
            "gy": round(float(g_coef[2]), 2),
        }

        # Only attempt halftone screentone fitting if gradient residual is noticeable.
        if grad_mae >= 4.0 and oy.size >= 80:
            res_patch = patch - grad_patch
            candidates = self._find_fft_candidates(res_patch, obs_crop, top_k=3)

            # Subsample observed pixels deterministically for fast optimization.
            if oy.size > self.max_opt_pixels:
                step = max(1, oy.size // self.max_opt_pixels)
                sx, sy, sv = ox[::step].astype(np.float32), oy[::step].astype(np.float32), ovals[::step]
                sx_n, sy_n = ox_n[::step], oy_n[::step]
            else:
                sx, sy, sv = ox.astype(np.float32), oy.astype(np.float32), ovals
                sx_n, sy_n = ox_n, oy_n

            base_design = np.column_stack([np.ones_like(sx_n), sx_n, sy_n])

            def eval_params(theta: float, period: float, px: float, py: float, radius: float, sharp: float):
                if period < 1.8 or period > 18.0 or radius < 0.08 or radius > 0.65 or sharp < 0.02 or sharp > 0.25:
                    return 1e6, None
                dot = self._dot_pattern(sx, sy, theta, period, px, py, radius, sharp)
                design = np.column_stack([base_design, dot])
                coef, *_ = np.linalg.lstsq(design, sv, rcond=None)
                pred = np.clip(design @ coef, 0.0, 255.0)
                return float(np.mean(np.abs(sv - pred))), coef

            # Coarse grid search over FFT candidates + phases + dot radii.
            best_init_loss = 1e9
            best_init_vec = None
            for theta0, period0 in candidates:
                for px0 in np.linspace(0.0, 0.8, 5):
                    for py0 in np.linspace(0.0, 0.8, 5):
                        for r0 in (0.25, 0.38):
                            loss, _ = eval_params(theta0, period0, float(px0), float(py0), r0, 0.08)
                            if loss < best_init_loss:
                                best_init_loss = loss
                                best_init_vec = np.array([theta0, period0, px0, py0, r0, 0.08], dtype=np.float64)

            if best_init_vec is not None:
                res = minimize(
                    lambda v: eval_params(float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), float(v[5]))[0],
                    best_init_vec,
                    method="Nelder-Mead",
                    options={"maxiter": self.nelder_mead_iters, "xatol": 1e-3, "fatol": 0.05},
                )
                theta_f, period_f, px_f, py_f, r_f, sharp_f = (float(v) for v in res.x)
                _, coef_f = eval_params(theta_f, period_f, px_f, py_f, r_f, sharp_f)
                if coef_f is not None:
                    # Evaluate on ALL observed interior pixels.
                    dot_obs = self._dot_pattern(ox.astype(np.float32), oy.astype(np.float32), theta_f, period_f, px_f, py_f, r_f, sharp_f)
                    full_design_obs = np.column_stack([design_g, dot_obs])
                    pred_obs = np.clip(full_design_obs @ coef_f, 0.0, 255.0)
                    tone_mae = float(np.mean(np.abs(ovals - pred_obs)))
                    tone_mse = float(np.mean((ovals - pred_obs) ** 2))
                    tone_psnr = float(10.0 * np.log10((255.0 ** 2) / max(tone_mse, 1e-6)))

                    # Require at least 10% MAE reduction to prefer halftone over simpler gradient.
                    if tone_mae < grad_mae * 0.90:
                        dot_all = self._dot_pattern(xx_all, yy_all, theta_f, period_f, px_f, py_f, r_f, sharp_f)
                        best_patch = np.clip(
                            coef_f[0] + coef_f[1] * xx_n + coef_f[2] * yy_n + coef_f[3] * dot_all,
                            0.0,
                            255.0,
                        )
                        best_type = "screentone"
                        best_mae = tone_mae
                        best_psnr = tone_psnr
                        best_params = {
                            "c0": round(float(coef_f[0]), 2),
                            "gx": round(float(coef_f[1]), 2),
                            "gy": round(float(coef_f[2]), 2),
                            "amp": round(float(coef_f[3]), 2),
                            "angle_deg": round(float(np.degrees(theta_f) % 90.0), 2),
                            "period_px": round(period_f, 2),
                            "phase_x": round(px_f % 1.0, 3),
                            "phase_y": round(py_f % 1.0, 3),
                            "dot_radius": round(r_f, 3),
                            "sharpness": round(sharp_f, 3),
                        }

        # Paste synthesized pixels strictly inside text_mask, preserving color tint on color pages.
        result = image.copy()
        if result.ndim == 3:
            obs_bgr = image[y0:y1, x0:x1][obs_crop].astype(np.float32)
            obs_gray = ovals[:, None]
            chroma_offset = np.median(obs_bgr - obs_gray, axis=0)
            if float(np.max(np.abs(chroma_offset))) > 3.0:
                synth_bgr = np.clip(np.round(best_patch[:, :, None] + chroma_offset[None, None, :]), 0, 255).astype(np.uint8)
            else:
                synth_u8 = np.clip(np.round(best_patch), 0, 255).astype(np.uint8)
                synth_bgr = cv2.cvtColor(synth_u8, cv2.COLOR_GRAY2BGR)
            result[y0:y1, x0:x1][tm_crop] = synth_bgr[tm_crop]
        else:
            synth_u8 = np.clip(np.round(best_patch), 0, 255).astype(np.uint8)
            result[y0:y1, x0:x1][tm_crop] = synth_u8[tm_crop]

        return ProceduralFitResult(
            image=result,
            model_type=best_type,
            params=best_params,
            obs_mae=round(best_mae, 3),
            obs_psnr=round(best_psnr, 2),
        )


def clean_region(
    image: np.ndarray,
    region: Region,
    text_mask: np.ndarray | None,
    lama: LamaInpainter | None = None,
    procedural: ProceduralBackgroundFitter | None = None,
    telea: TeleaInpainter | None = None,
    method_override: CleanMethod | None = None,
) -> np.ndarray:
    """Clean a single region according to its `clean_method` (or override)."""
    method: CleanMethod = method_override or region.clean_method
    if text_mask is None or not (text_mask > 0).any() or method == "skip":
        return image.copy()

    poly = np.asarray(region.polygon, dtype=np.int32)
    box = cv2.boundingRect(poly)

    if method == "fill":
        out = image.copy()
        c = int(np.clip(region.bg_color, 0, 255))
        if out.ndim == 3:
            fill_bgr: tuple[int, int, int] = (c, c, c)
            if not getattr(region, "human_edited_bg_color", False):
                pmask = np.zeros(out.shape[:2], dtype=np.uint8)
                cv2.fillPoly(pmask, [poly], 255)
                bg_px = out[(pmask > 0) & (text_mask == 0)]
                if bg_px.size > 0:
                    med = np.median(bg_px, axis=0)
                    # Only deviate from scalar bg_color on genuinely colored bubbles.
                    if float(med.max() - med.min()) > 6.0:
                        fill_bgr = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
            out[text_mask > 0] = fill_bgr
        else:
            out[text_mask > 0] = c
        return out

    if method == "procedural":
        fitter = procedural or ProceduralBackgroundFitter()
        res = fitter.fit_and_inpaint(image, poly, text_mask)
        region.procedural_params = {
            "model_type": res.model_type,
            "obs_mae": res.obs_mae,
            "obs_psnr": res.obs_psnr,
            **res.params,
        }
        return res.image

    if method == "telea":
        inp = telea or TeleaInpainter()
        return inp.inpaint(image, text_mask, box)

    # Default complex method: LaMa inpainting.
    if lama is not None:
        return lama.inpaint(image, text_mask, box)
    # Fallback to Telea if LaMa wasn't loaded.
    logger.warning("LaMa inpainter not loaded for region #%d; falling back to OpenCV Telea.", region.id)
    return (telea or TeleaInpainter()).inpaint(image, text_mask, box)


def clean_page(
    image: np.ndarray,
    regions: list[Region],
    text_masks: dict[int, np.ndarray | None],
    lama: LamaInpainter | None = None,
    procedural: ProceduralBackgroundFitter | None = None,
    telea: TeleaInpainter | None = None,
    method_override: CleanMethod | None = None,
) -> np.ndarray:
    """Clean all regions on a manga page."""
    out = image.copy()
    for region in regions:
        mask = text_masks.get(region.id)
        out = clean_region(
            out,
            region,
            mask,
            lama=lama,
            procedural=procedural,
            telea=telea,
            method_override=method_override,
        )
    return out
