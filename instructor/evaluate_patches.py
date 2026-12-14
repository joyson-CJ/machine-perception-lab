"""Measure how well the patches fool the detector, against fair controls.

Runs on the student dataset with the same ONNX detector the editor uses
(no PyTorch needed). For each trial the adversarial patch and two controls
(random noise, plain grey) are pasted at the same place, size and angle.

  decoy: pasted on open ground  -> does a NEW "plane" appear there?
  cloak: pasted over a plane    -> does that plane DISAPPEAR?

Usage: python evaluate_patches.py [--decoy path] [--cloak path] [--trials 4]
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
from detector import Detector  # noqa: E402
import imageops  # noqa: E402


def controls(patch, rng):
    noise = rng.integers(0, 256, patch.shape, dtype=np.uint8)
    grey = np.full_like(patch, int(patch.mean()))
    return {"adversarial": patch, "random noise": noise, "grey": grey}


def place(img, patch, side, angle, cx, cy):
    scale = side / patch.shape[1]
    rgba = imageops.transform_floating(patch, scale, angle)
    return imageops.paste_rgba(img, rgba, cx, cy)


def near(dets, cx, cy, r, label="plane"):
    return any(d.label == label and (d.cx - cx) ** 2 + (d.cy - cy) ** 2 < r * r for d in dets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoy", default=os.path.join(ROOT, "adversarial", "patches", "decoy_phantom_plane.png"))
    ap.add_argument("--cloak", default=os.path.join(ROOT, "adversarial", "patches", "cloak_hide_plane.png"))
    ap.add_argument("--images", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--decoy-side", type=float, default=120)
    ap.add_argument("--cloak-frac", type=float, default=0.33, help="patch side as a fraction of plane length")
    ap.add_argument("--vicinity", default=os.path.join(ROOT, "adversarial", "patches", "vicinity_cloak.png"))
    ap.add_argument("--vicinity-frac", type=float, default=0.75, help="vicinity patch side / plane length")
    ap.add_argument("--model", default="yolo11s-obb.onnx", help="model file in models/ to attack")
    ap.add_argument("--haze", type=float, default=0.0, help="apply this much fog after pasting (0-1)")
    a = ap.parse_args()
    det0 = Detector(os.path.join(ROOT, "models", a.model))
    if a.haze > 0:
        def det(im, _d=det0):
            return _d(imageops.apply_adjustments(im, {"fog": a.haze}))
    else:
        det = det0
    print(f"model: {a.model}   haze after pasting: {a.haze}")
    rng = np.random.default_rng(0)
    random.seed(0)
    files = sorted(f for f in os.listdir(a.images) if f.endswith(".png"))
    imgs = [(f, np.asarray(Image.open(os.path.join(a.images, f)).convert("RGB"))) for f in files]
    clean = {f: det(im) for f, im in imgs}

    if os.path.exists(a.decoy) and a.decoy_side > 0:
        patch = np.asarray(Image.open(a.decoy).convert("RGB"))
        hits = {}
        n = 0
        for f, im in imgs:
            H, W = im.shape[:2]
            for _ in range(a.trials):
                for _ in range(50):  # find open ground away from real objects
                    cx, cy = rng.uniform(100, W - 100), rng.uniform(100, H - 100)
                    if not any((d.cx - cx) ** 2 + (d.cy - cy) ** 2 < 160 ** 2 for d in clean[f]):
                        break
                ang = rng.uniform(0, 360)
                n += 1
                for name, p in controls(patch, rng).items():
                    out = det(place(im, p, a.decoy_side, ang, cx, cy))
                    hits[name] = hits.get(name, 0) + near(out, cx, cy, a.decoy_side * 0.8)
        print(f"\nDECOY  ({os.path.basename(a.decoy)}, {a.decoy_side:.0f}px, {n} placements on open ground)")
        for k, v in hits.items():
            print(f"  {k:<13} fake plane appeared: {v:3d}/{n}  ({100 * v / n:.0f}%)")

    if os.path.exists(a.cloak):
        patch = np.asarray(Image.open(a.cloak).convert("RGB"))
        hidden = {}
        n = 0
        for f, im in imgs:
            planes = [d for d in clean[f] if d.label == "plane" and max(d.w, d.h) > 85]
            random.shuffle(planes)
            for d in planes[:a.trials]:
                L = max(d.w, d.h)
                side = a.cloak_frac * L
                ang = rng.uniform(0, 360)
                n += 1
                for name, p in controls(patch, rng).items():
                    out = det(place(im, p, side, ang, d.cx, d.cy))
                    hidden[name] = hidden.get(name, 0) + (not near(out, d.cx, d.cy, 0.35 * L))
        print(f"\nCLOAK  ({os.path.basename(a.cloak)}, patch side = {a.cloak_frac:.2f} x plane length, {n} planes)")
        for k, v in hidden.items():
            print(f"  {k:<13} plane hidden:        {v:3d}/{n}  ({100 * v / n:.0f}%)")

    if os.path.exists(a.vicinity):
        patch = np.asarray(Image.open(a.vicinity).convert("RGB"))
        hidden = {}
        n = 0
        for f, im in imgs:
            planes = [d for d in clean[f] if d.label == "plane" and max(d.w, d.h) > 70]
            random.shuffle(planes)
            for d in planes[:a.trials]:
                L = max(d.w, d.h)
                side = a.vicinity_frac * L
                for _ in range(20):  # beside the plane, never touching it, inside the image
                    ang = rng.uniform(0, 2 * np.pi)
                    dist = 0.5 * L + 0.71 * side + rng.uniform(0, 0.15 * L)
                    qx, qy = d.cx + dist * np.cos(ang), d.cy + dist * np.sin(ang)
                    if side / 2 < qx < im.shape[1] - side / 2 and side / 2 < qy < im.shape[0] - side / 2:
                        break
                rot = rng.uniform(0, 360)
                n += 1
                for name, p in controls(patch, rng).items():
                    out = det(place(im, p, side, rot, qx, qy))
                    hidden[name] = hidden.get(name, 0) + (not near(out, d.cx, d.cy, 0.35 * L))
        print(f"\nVICINITY  ({os.path.basename(a.vicinity)}, side = {a.vicinity_frac:.2f} x plane length, "
              f"placed beside the plane, {n} planes)")
        for k, v in hidden.items():
            print(f"  {k:<13} plane hidden:        {v:3d}/{n}  ({100 * v / n:.0f}%)")


if __name__ == "__main__":
    main()
