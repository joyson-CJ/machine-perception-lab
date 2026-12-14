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
    a = ap.parse_args()
    det = Detector()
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


if __name__ == "__main__":
    main()
