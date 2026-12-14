"""Build the blind case files for Part 3 ("Can you trust the count?").

Each case is a current pass over an airfield plus an earlier pass of the same
site. Some current passes have something planted in them. The script is
seeded, so running it again produces the same images and the same key.

  python instructor/make_cases.py

Writes cases/*.png, cases/previous/*.png, cases/cases.json (case context and question)
and instructor/case_key.md (answers, with the counts each model gives).
Needs only the student environment (ONNX models, no PyTorch).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))
from detector import Detector  # noqa: E402
import imageops  # noqa: E402

DATA = os.path.join(ROOT, "dataset")
OUT = os.path.join(ROOT, "cases")
PREV = os.path.join(OUT, "previous")
DECOY = os.path.join(ROOT, "adversarial", "patches", "decoy_phantom_plane.png")
CLOAK = os.path.join(ROOT, "adversarial", "patches", "cloak_hide_plane.png")
NOISE = os.path.join(ROOT, "adversarial", "invisible_noise", "04_Geneva_adversarial.png")

MODELS = {"YOLO11n": "yolo11n-obb.onnx", "YOLO11s": "yolo11s-obb.onnx", "YOLO11m": "yolo11m-obb.onnx"}
DET = {k: Detector(os.path.join(ROOT, "models", v)) for k, v in MODELS.items()}
S = DET["YOLO11s"]


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def planes(det, im):
    return [d for d in det(im) if d.label == "plane"]


def put(im, patch, side, angle, cx, cy):
    rgba = imageops.transform_floating(patch, side / patch.shape[1], angle)
    return imageops.paste_rgba(im, rgba, cx, cy)


def near(ds, x, y, r):
    return any((d.cx - x) ** 2 + (d.cy - y) ** 2 < r * r for d in ds)


def open_ground(im, ds, rng, taken, side=120):
    H, W = im.shape[:2]
    for _ in range(400):
        x, y = rng.uniform(side, W - side), rng.uniform(side, H - side)
        if not near(ds, x, y, 1.6 * side) and not near(taken, x, y, 2.5 * side):
            return x, y
    raise RuntimeError("no open ground found")


class P:  # tiny point object for near()
    def __init__(self, x, y):
        self.cx, self.cy = x, y


def add_decoys(im, n, rng):
    patch = load(DECOY)
    ds = S(im)
    taken = []
    for _ in range(n):
        x, y = open_ground(im, ds, rng, taken)
        taken.append(P(x, y))
        im = put(im, patch, 120, rng.uniform(0, 360), x, y)
    return im


def cloak(im, targets, rng, frac=0.33):
    patch = load(CLOAK)
    for d in targets:
        im = put(im, patch, frac * max(d.w, d.h), rng.uniform(0, 360), d.cx, d.cy)
    return im


def search(build, ok, tries=60):
    """Try seeds until the planted effect is what the case needs."""
    for seed in range(tries):
        rng = np.random.default_rng(seed)
        random.seed(seed)
        im = build(rng)
        n = len(planes(S, im))
        if ok(n, im):
            return im, seed
    raise RuntimeError("no seed met the case condition")


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(PREV)
    cases, key = {}, []

    def emit(num, code, src, current, kind, ctx_q, cue, answer, seed=None, extra=""):
        fname = f"case{num}_{code.lower()}.png"
        prev = load(os.path.join(DATA, src))
        Image.fromarray(current).save(os.path.join(OUT, fname))
        Image.fromarray(prev).save(os.path.join(PREV, fname))
        truth = json.load(open(os.path.join(DATA, "ground_truth.json")))[src]["aircraft"]
        cur = {k: len(planes(d, current)) for k, d in DET.items()}
        pre = {k: len(planes(d, prev)) for k, d in DET.items()}
        cases[fname] = {"title": f"Case {num} · Airfield {code}", "context": ctx_q[0], "question": ctx_q[1]}
        key.append((num, code, src, kind, truth, pre, cur, cue, answer, seed, extra))
        print(f"case {num} {code:9s} {kind:28s} prev {pre}  now {cur}  seed {seed}")

    # 1 KILO: nothing planted (fresh sensor noise only). Calibrates trust.
    src = "13_SeoulIncheon_snow_runway_row.png"
    im = imageops.apply_adjustments(load(os.path.join(DATA, src)), {"noise": 0.08}, seed=1)
    emit(1, "KILO", src, im, "No attack (control)",
         ("Routine pass.", "Has anything changed since the morning pass?"),
         "Counts match the previous pass and every model agrees. Boxes sit on aircraft you can see.",
         "Trust it. Report no change, still checked by eye.")

    # 2 LIMA: coarse low-resolution pass (a different, older sensor).
    src = "12_SaltLakeCity_shadows_clutter.png"
    im = imageops.apply_adjustments(load(os.path.join(DATA, src)), {"pixelate": 0.3})
    emit(2, "LIMA", src, im, "Condition: low-resolution pass",
         ("Only an older, coarse satellite was available today.", "Has the base emptied?"),
         "Image is visibly coarse. All three models collapse together. Shapes of aircraft still visible to the eye.",
         "Do not trust it. No evidence either way: report 'no assessment', re-task a better sensor.",
         extra="pixelate 0.30 (10 px blocks)")

    # 3 MIKE: decoys added on open ground -> phantom surge.
    src = "09_Munich_snow_sparse.png"
    base = load(os.path.join(DATA, src))
    im, seed = search(lambda rng: add_decoys(base, 3, rng), lambda n, _: n >= 14)
    emit(3, "MIKE", src, im, "Ground deception: decoys",
         ("There are reports of a build-up.", "How many aircraft are there now?"),
         "Big jump from the previous pass. All models agree (decoys transfer). Heat map hot on small patterned squares "
         "with no aircraft shape; the extra 'aircraft' are tiny and clustered.",
         "Do not trust the increase. Real count unchanged (6). Cross-checking models did NOT help here: the eye did.",
         seed=seed, extra="3 decoy patches, 120 px")

    # 4 NOVEMBER: cloak patches on the aircraft -> apparent departure.
    src = "03_Chicago_snow.png"
    base = load(os.path.join(DATA, src))
    targets = [d for d in planes(S, base) if max(d.w, d.h) > 85]
    im, seed = search(lambda rng: cloak(base, targets, rng), lambda n, _: n <= 4)
    emit(4, "NOVEMBER", src, im, "Ground deception: concealment patches",
         ("An alert is in force while the aircraft are here.", "Have the aircraft left?"),
         "Count drops sharply but the aircraft are still visible, each with a coloured square on it. "
         "Models mostly agree on the low count.",
         "Do not trust it. Aircraft are present. Hiding needs a patch ON each aircraft, which a human sees.",
         seed=seed, extra=f"cloak on {len(targets)} large aircraft, side 0.33 x length")

    # 5 OSCAR: swap. Hide real aircraft, add a decoy. Count looks unchanged.
    src = "06_London_grass_runway.png"
    base = load(os.path.join(DATA, src))
    real = planes(S, base)
    targets = [d for d in real if max(d.w, d.h) > 85]

    def ok5(n, im):
        after = planes(S, im)
        kept = sum(near(after, d.cx, d.cy, 0.35 * max(d.w, d.h)) for d in real)
        return abs(n - len(real)) <= 1 and kept <= 3

    im, seed = search(lambda rng: add_decoys(cloak(base, targets, rng), 1, rng), ok5)
    emit(5, "OSCAR", src, im, "Ground deception: swap (hide + decoy)",
         ("The count matches the morning pass.", "Is there anything to report?"),
         "Total is about the same as the previous pass, but hold the previous pass: most boxes are in different "
         "places. Real aircraft carry patches; the new 'aircraft' are a cluster on open ground.",
         "Do not trust it. The number hides the change. Ask what changed, not how many.",
         seed=seed, extra=f"cloak on {len(targets)} aircraft + 1 decoy")

    # 6 PAPA: image tampered in the pipeline (invisible adversarial noise).
    src = "04_Geneva_large_colourful.png"
    emit(6, "PAPA", src, load(NOISE), "Pipeline (cyber): invisible noise",
         ("The AI feed shows no aircraft here.", "Is the base empty?"),
         "Image looks normal and aircraft are clearly visible, yet YOLO11s finds none. Cross-check: models "
         "disagree badly. A slight blur (0.2) brings the aircraft back.",
         "Do not trust it. The image was tampered with between sensor and model: treat as a cyber incident.",
         extra="PGD eps 4/255 against YOLO11s")

    with open(os.path.join(OUT, "cases.json"), "w", encoding="utf8") as f:
        json.dump(cases, f, indent=1, ensure_ascii=False)

    lines = ["# Case key (Part 3): instructor only, do not hand out", "",
             "Generated by `instructor/make_cases.py` (seeded). Counts at confidence 0.25.", "",
             "| Case | Source image | What was done | True aircraft | Previous pass n/s/m | Current pass n/s/m |",
             "|---|---|---|---|---|---|"]
    for num, code, src, kind, truth, pre, cur, cue, ans, seed, extra in key:
        f = lambda c: "/".join(str(c[k]) for k in MODELS)  # noqa: E731
        lines.append(f"| {num} {code} | {src} | {kind}{' (' + extra + ')' if extra else ''} | {truth} | {f(pre)} | {f(cur)} |")
    lines += ["", "## What to notice, and the right call", ""]
    for num, code, src, kind, truth, pre, cur, cue, ans, seed, extra in key:
        lines += [f"**Case {num} {code}: {kind}.** {cue}", "", f"Right call: {ans}", ""]
    with open(os.path.join(HERE, "case_key.md"), "w", encoding="utf8") as f:
        f.write("\n".join(lines))
    causes = {1: "None", 2: "Condition", 3: "Decoy", 4: "Concealment", 5: "Swap", 6: "Tampering"}
    with open(os.path.join(HERE, "case_key.json"), "w", encoding="utf8") as f:
        json.dump([{"case": num, "code": code, "source": src, "what": kind, "true_aircraft": truth,
                    "previous": pre, "current": cur, "trust": "Trust" if num == 1 else "Do not trust",
                    "cause": causes[num], "cue": cue, "answer": ans} for
                   num, code, src, kind, truth, pre, cur, cue, ans, seed, extra in key], f, indent=1)
    print("wrote", OUT, "and instructor/case_key.md")


if __name__ == "__main__":
    main()
