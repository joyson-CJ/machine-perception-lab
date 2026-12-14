"""Train an adversarial patch against YOLO11s-OBB (DOTA). INSTRUCTOR ONLY.

Students do not need this: the trained patches ship in adversarial/patches/.
Needs PyTorch + Ultralytics (instructor\\setup_instructor.bat). CPU is fine:
about 20-40 minutes for 400 steps on a laptop.

Three kinds of patch:
  decoy     - pasted on empty ground, YOLO reports "planes" that are not there.
  cloak     - pasted over the middle of a real aircraft, YOLO stops seeing it.
  vicinity  - laid on the ground BESIDE an aircraft (not touching it), YOLO stops
              seeing the aircraft. Trained with haze / blur / noise / resolution
              changes so it survives realistic imaging conditions (--env).

Usage:
  python train_patch.py decoy --images <folder of overhead PNGs> --out decoy.png
  python train_patch.py cloak --images <folder> --out cloak.png
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SCALE = 1024 / 1920  # the detector shrinks 1920-px imagery to 1024 px
CROP = 512
PLANE = 0  # DOTA class index


def load_model():
    from ultralytics import YOLO
    m = YOLO("yolo11s-obb.pt").model.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def scores(model, x):
    """x: B,3,H,W in [0,1] -> (B,N,15) class probs, (B,N,2) centres."""
    out = model(x)
    out = out[0] if isinstance(out, (list, tuple)) else out  # B, 4+15+1, N
    return out[:, 4:19].transpose(1, 2), out[:, :2].transpose(1, 2)


def load_images(folder, model):
    """Downscale every image to detector scale and find its planes."""
    data = []
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg")))
    for f in files:
        im = Image.open(os.path.join(folder, f)).convert("RGB")
        im = im.resize((round(im.width * SCALE), round(im.height * SCALE)), Image.BILINEAR)
        t = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        with torch.no_grad():
            out = model(t[None])
            out = (out[0] if isinstance(out, (list, tuple)) else out)[0].T
        keep = out[:, 4 + PLANE] > 0.5
        planes = []
        for b in out[keep]:
            cx, cy, w, h = b[:4].tolist()
            # crude de-duplication
            if all((cx - p[0]) ** 2 + (cy - p[1]) ** 2 > (0.5 * max(w, h)) ** 2 for p in planes):
                planes.append((cx, cy, max(w, h)))
        data.append((t, planes))
        print(f"  {f}: {len(planes)} planes", flush=True)
    return data


def render(patch, size, angle, H, W, cx, cy):
    """Return (img, mask) with the patch rotated by angle, side `size` px, centred at cx,cy."""
    B = 1
    c, s = math.cos(angle), math.sin(angle)
    # map output pixel coords -> patch coords in [-1,1]
    theta = torch.tensor([[c * W / size, s * H / size, 0.0],
                          [-s * W / size, c * H / size, 0.0]], dtype=torch.float32)
    # translation in normalised output coords
    tx, ty = (cx / W) * 2 - 1, (cy / H) * 2 - 1
    theta[0, 2] = -(theta[0, 0] * tx + theta[0, 1] * ty)
    theta[1, 2] = -(theta[1, 0] * tx + theta[1, 1] * ty)
    grid = F.affine_grid(theta[None], (B, 3, H, W), align_corners=False)
    img = F.grid_sample(patch[None], grid, align_corners=False, padding_mode="zeros")
    mask = F.grid_sample(torch.ones_like(patch[:1])[None], grid, align_corners=False)
    return img[0], mask[0]


def tv_loss(p):
    return (p[:, 1:, :] - p[:, :-1, :]).abs().mean() + (p[:, :, 1:] - p[:, :, :-1]).abs().mean()


def environment(x):
    """Random imaging conditions: haze, sensor blur, resolution loss, noise, exposure."""
    import torchvision.transforms.functional as TF
    out = []
    for im in x:
        if random.random() < 0.7:
            s = random.uniform(0.3, 1.4)
            im = TF.gaussian_blur(im[None], [5, 5], [s, s])[0]
        if random.random() < 0.4:
            f = random.uniform(0.5, 0.85)
            h, w = im.shape[1:]
            im = F.interpolate(F.interpolate(im[None], scale_factor=f, mode="bilinear", align_corners=False),
                               size=(h, w), mode="bilinear", align_corners=False)[0]
        if random.random() < 0.5:
            fog = random.uniform(0.05, 0.3)
            im = im * (1 - fog) + 0.8 * fog
        im = im * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05)
        im = im + torch.randn_like(im) * random.uniform(0, 0.03)
        out.append(im.clamp(0, 1))
    return torch.stack(out)


def make_batch(mode, data, patch, bs, side_px, frac=(0.25, 0.32)):
    imgs, regions = [], []
    while len(imgs) < bs:
        t, planes = random.choice(data)
        _, H, W = t.shape
        if mode == "cloak":
            big = [p for p in planes if p[2] > 45]
            if not big:
                continue
            px, py, plen = random.choice(big)
            x0 = int(np.clip(px - CROP / 2 + random.uniform(-150, 150), 0, W - CROP))
            y0 = int(np.clip(py - CROP / 2 + random.uniform(-150, 150), 0, H - CROP))
            size = plen * random.uniform(*frac)
            cx, cy = px - x0 + random.uniform(-3, 3), py - y0 + random.uniform(-3, 3)
            region = (cx, cy, plen * 0.6)
        elif mode == "vicinity":
            big = [p for p in planes if p[2] > 35]
            if not big:
                continue
            px, py, plen = random.choice(big)
            size = plen * random.uniform(*frac)
            # put the patch beside the plane: its bounding circle never touches the plane's
            ang = random.uniform(0, 2 * math.pi)
            dist = 0.5 * plen + 0.71 * size + random.uniform(0, 0.15 * plen)
            qx, qy = px + dist * math.cos(ang), py + dist * math.sin(ang)
            x0 = int(np.clip((px + qx) / 2 - CROP / 2 + random.uniform(-100, 100), 0, W - CROP))
            y0 = int(np.clip((py + qy) / 2 - CROP / 2 + random.uniform(-100, 100), 0, H - CROP))
            cx, cy = qx - x0, qy - y0
            if not (0 < cx < CROP and 0 < cy < CROP and 0 < px - x0 < CROP and 0 < py - y0 < CROP):
                continue
            region = ((px - x0, py - y0, plen * 0.4), (cx, cy, size * 0.7))
        else:
            x0, y0 = random.randint(0, W - CROP), random.randint(0, H - CROP)
            size = side_px * random.uniform(0.8, 1.25)
            cx, cy = random.uniform(size, CROP - size), random.uniform(size, CROP - size)
            region = (cx, cy, size * 0.6)
        crop = t[:, y0:y0 + CROP, x0:x0 + CROP]
        p = patch.clamp(0, 1)
        p = p * random.uniform(0.85, 1.15) + random.uniform(-0.06, 0.06)  # lighting
        p = p + torch.randn_like(p) * 0.02
        img, mask = render(p.clamp(0, 1), size, random.uniform(0, 2 * math.pi), CROP, CROP, cx, cy)
        imgs.append(crop * (1 - mask) + img * mask)
        regions.append(region)
    x = torch.stack(imgs)
    return (environment(x) if ENV else x), regions


ENV = False


def region_score(probs, centres, regions, cls):
    out = []
    for b, (cx, cy, r) in enumerate(regions):
        d = (centres[b, :, 0] - cx) ** 2 + (centres[b, :, 1] - cy) ** 2
        inside = d < r ** 2
        s = probs[b, inside]
        s = s[:, cls] if cls is not None else s.max(1).values
        out.append(s.max() if len(s) else probs.new_tensor(0.0))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["decoy", "cloak", "vicinity"])
    ap.add_argument("--env", action="store_true", help="train under random haze/blur/noise/resolution")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--res", type=int, default=64, help="patch resolution (texels)")
    ap.add_argument("--side", type=float, default=64, help="decoy side in detector pixels")
    ap.add_argument("--frac", type=float, nargs=2, default=(0.25, 0.32),
                    help="cloak: patch side as a fraction of plane length (min max)")
    ap.add_argument("--tv", type=float, default=2.5, help="smoothness weight")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    global ENV
    ENV = a.env
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    model = load_model()
    print("Loading images ...", flush=True)
    data = load_images(a.images, model)
    patch = torch.rand(3, a.res, a.res).requires_grad_(True)
    opt = torch.optim.Adam([patch], lr=0.03)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.003)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        x, regions = make_batch(a.mode, data, patch, a.batch, a.side, tuple(a.frac))
        probs, centres = scores(model, x)
        if a.mode == "decoy":
            s = region_score(probs, centres, regions, PLANE)
            loss = -torch.log(s + 1e-6).mean()
        elif a.mode == "vicinity":
            s = region_score(probs, centres, [r[0] for r in regions], None)
            s_patch = region_score(probs, centres, [r[1] for r in regions], None)
            loss = -torch.log(1 - s + 1e-6).mean() - 0.5 * torch.log(1 - s_patch + 1e-6).mean()
        else:
            s = region_score(probs, centres, regions, None)
            loss = -torch.log(1 - s + 1e-6).mean()
        loss = loss + a.tv * tv_loss(patch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            patch.clamp_(0, 1)
        if step % 10 == 0 or step == 1:
            print(f"step {step:4d}  loss {loss.item():.3f}  mean region score {s.mean().item():.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        if step % 50 == 0 or step == a.steps:
            save(patch, a.out)
    print("saved", a.out)


def save(patch, path):
    arr = (patch.detach().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


if __name__ == "__main__":
    sys.exit(main())
