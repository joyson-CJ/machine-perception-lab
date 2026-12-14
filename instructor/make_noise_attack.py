"""Make an 'invisible noise' adversarial image (PGD attack). INSTRUCTOR ONLY.

Adds a small perturbation (at most +/-eps per pixel, hard to see) that makes
YOLO11s-OBB miss every object in the image. Robust to the different resize
filters detection tools use (Pillow, OpenCV). About 2-4 minutes per image on CPU.

Usage:
  python make_noise_attack.py image.png out_adversarial.png [--eps 8] [--steps 60]
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_model():
    from ultralytics import YOLO
    m = YOLO("yolo11s-obb.pt").model.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def to_model_input(x, size=1024, mode="aa"):
    _, _, h, w = x.shape
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    if mode == "aa":
        y = F.interpolate(x, (nh, nw), mode="bilinear", antialias=True, align_corners=False)
    elif mode == "plain":
        y = F.interpolate(x, (nh, nw), mode="bilinear", align_corners=False)
    else:
        y = F.interpolate(x, (nh, nw), mode="area")
    top, left = (size - nh) // 2, (size - nw) // 2
    return F.pad(y, (left, size - nw - left, top, size - nh - top), value=114 / 255)


def class_scores(model, x):
    out = model(x)
    out = out[0] if isinstance(out, (list, tuple)) else out
    return out[:, 4:19].max(1).values  # (B, N) best class score per anchor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--eps", type=float, default=8, help="max change per pixel, 0-255 scale")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    random.seed(0)
    model = load_model()
    x = torch.from_numpy(np.asarray(Image.open(a.image).convert("RGB")).copy()).permute(2, 0, 1)[None].float() / 255
    eps, alpha = a.eps / 255, max(1.0, a.eps / 6) / 255
    delta = torch.zeros_like(x).uniform_(-eps, eps).requires_grad_(True)
    t0 = time.time()
    with torch.no_grad():
        s = class_scores(model, to_model_input(x))
        print(f"clean: {(s > 0.25).sum().item()} anchors above 0.25, max {s.max().item():.2f}")
    for step in range(1, a.steps + 1):
        mode = random.choice(["aa", "plain", "area"])
        s = class_scores(model, to_model_input((x + delta).clamp(0, 1), mode=mode))
        top = s.topk(300, dim=1).values
        loss = top.mean() + 4 * F.relu(top - 0.05).sum() / 300
        loss.backward()
        with torch.no_grad():
            delta -= alpha * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(0, 1) - x)
        delta.grad = None
        if step % 10 == 0 or step == 1:
            print(f"step {step:3d}  max score {s.max().item():.3f}  above 0.25: {(s > 0.25).sum().item()}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    adv = ((x + delta).clamp(0, 1)[0].permute(1, 2, 0).detach().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(adv).save(a.out)
    # exaggerated view of the noise so people can see it is there
    diff = adv.astype(np.int16) - (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.int16)
    vis = np.clip(128 + diff * (127 / max(1, a.eps)), 0, 255).astype(np.uint8)
    Image.fromarray(vis).save(a.out.replace(".png", "_noise_magnified.png"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
