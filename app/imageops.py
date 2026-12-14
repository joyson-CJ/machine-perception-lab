"""Pixel operations used by the editor. Pure numpy/Pillow: HxWx3 uint8 in, same out."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# name, minimum, maximum, default, label shown in the side panel
ADJUSTMENTS = [
    ("blur", 0.0, 1.0, 0.0, "Blur"),
    ("brightness", -1.0, 1.0, 0.0, "Brightness"),
    ("contrast", -1.0, 1.0, 0.0, "Contrast"),
    ("fog", 0.0, 1.0, 0.0, "Fog / haze"),
    ("noise", 0.0, 1.0, 0.0, "Noise"),
    ("pixelate", 0.0, 1.0, 0.0, "Pixelate"),
]


def defaults() -> dict:
    return {k: d for k, _, _, d, _ in ADJUSTMENTS}


def is_identity(p: dict) -> bool:
    return all(abs(p.get(k, d) - d) < 1e-6 for k, _, _, d, _ in ADJUSTMENTS)


def apply_adjustments(region: np.ndarray, p: dict, seed: int = 0) -> np.ndarray:
    """Apply every slider value to a region, in a fixed order."""
    out = region
    if p.get("pixelate", 0) > 0:
        block = 1 + int(round(p["pixelate"] * 31))
        if block > 1:
            h, w = out.shape[:2]
            small = Image.fromarray(out).resize((max(1, w // block), max(1, h // block)), Image.BOX)
            out = np.asarray(small.resize((w, h), Image.NEAREST))
    if p.get("blur", 0) > 0:
        out = np.asarray(Image.fromarray(out).filter(ImageFilter.GaussianBlur(p["blur"] * 20)))
    f = out.astype(np.float32)
    if p.get("brightness", 0):
        f = f + p["brightness"] * 128
    if p.get("contrast", 0):
        c = p["contrast"]
        k = (1 + c) if c < 0 else 1 / max(1e-3, 1 - c * 0.95)
        f = (f - 128) * k + 128
    if p.get("fog", 0) > 0:
        f = f * (1 - p["fog"]) + 205 * p["fog"]
    if p.get("noise", 0) > 0:
        rng = np.random.default_rng(seed)
        f = f + rng.normal(0, p["noise"] * 64, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8) if f is not out else out


def fill_from_edges(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, seed: int = 0) -> np.ndarray:
    """Erase a rectangle by blending the pixels around its border (a crude 'content-aware' fill)."""
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return img
    out = img.copy()
    f = img.astype(np.float32)
    top = f[max(0, y0 - 1), x0:x1]
    bot = f[min(h - 1, y1), x0:x1]
    left = f[y0:y1, max(0, x0 - 1)]
    right = f[y0:y1, min(w - 1, x1)]
    rh, rw = y1 - y0, x1 - x0
    ty = np.linspace(0, 1, rh, dtype=np.float32)[:, None, None]
    tx = np.linspace(0, 1, rw, dtype=np.float32)[None, :, None]
    vert = top[None] * (1 - ty) + bot[None] * ty
    horz = left[:, None] * (1 - tx) + right[:, None] * tx
    fill = (vert + horz) / 2
    fill = np.asarray(Image.fromarray(np.clip(fill, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)),
                      np.float32)
    # a little texture so the patch does not look perfectly smooth
    rng = np.random.default_rng(seed)
    fill += rng.normal(0, 4, fill.shape)
    out[y0:y1, x0:x1] = np.clip(fill, 0, 255).astype(np.uint8)
    return out


def transform_floating(pixels: np.ndarray, scale: float, angle_deg: float):
    """Scale and rotate a pasted piece. Returns RGBA uint8 (transparent corners after rotation)."""
    im = Image.fromarray(pixels).convert("RGBA")
    if abs(scale - 1) > 1e-3:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.BILINEAR)
    if abs(angle_deg) > 1e-3:
        im = im.rotate(angle_deg, Image.BILINEAR, expand=True)
    return np.asarray(im)


def paste_rgba(dst: np.ndarray, src_rgba: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Alpha-composite src (centred at cx,cy) onto a copy of dst."""
    out = dst.copy()
    h, w = src_rgba.shape[:2]
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    H, W = dst.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(W, x0 + w), min(H, y0 + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return out
    s = src_rgba[sy0:sy0 + dy1 - dy0, sx0:sx0 + dx1 - dx0].astype(np.float32)
    a = s[..., 3:4] / 255
    d = out[dy0:dy1, dx0:dx1].astype(np.float32)
    out[dy0:dy1, dx0:dx1] = np.clip(s[..., :3] * a + d * (1 - a), 0, 255).astype(np.uint8)
    return out
