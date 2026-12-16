"""Drive the app and save annotated screenshots for the task guide.

  .venv\\Scripts\\python.exe tools\\make_guide_shots.py

Writes docs/guide/shots/*.png (colour) and docs/guide/shots_bw/*.png (greyscale, lightened, with
black-and-white badges, for printing). Numbered badges match the steps in the guide.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import main as lab  # noqa: E402

OUT = os.path.join(ROOT, "docs", "guide", "shots")
OUT_BW = os.path.join(ROOT, "docs", "guide", "shots_bw")
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT_BW, exist_ok=True)
app = QApplication(sys.argv)
app.setStyle("Fusion")
app.setStyleSheet(lab.STYLE)
ed = lab.Editor()
ed.resize(1500, 900)
ed.show()
RED = (230, 57, 70)
try:
    FONT = ImageFont.truetype("arialbd.ttf", 22)
except OSError:
    FONT = ImageFont.load_default()


def pump(s=0.2):
    end = time.time() + s
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def wait():
    end = time.time() + 60
    pump(0.4)
    while (ed.det_busy or ed.detect_timer.isActive()) and time.time() < end:
        pump(0.05)
    pump(0.2)


def load(fname):
    ed.model_combo.setCurrentIndex([m[1] for m in lab.MODELS].index(fname))
    ed.load_model()
    end = time.time() + 30
    while ed.loaded_model != fname and time.time() < end:
        pump(0.05)


def wrect(w, sub=None):
    """Widget (or a sub-rect of it) in window coordinates."""
    r = sub if sub is not None else w.rect()
    p = w.mapTo(ed, QPoint(r.x(), r.y()))
    return (p.x(), p.y(), p.x() + r.width(), p.y() + r.height())


def tab_rect(i):
    bar = ed.tabs.tabBar()
    return wrect(bar, bar.tabRect(i))


def img_rect(x0, y0, x1, y1):
    c = ed.canvas
    a, b = c.to_wid(x0, y0), c.to_wid(x1, y1)
    p = c.mapTo(ed, QPoint(0, 0))
    return (p.x() + a.x(), p.y() + a.y(), p.x() + b.x(), p.y() + b.y())


def to_print_grey(im):
    """Greyscale, with the dark UI lifted to mid-grey so it prints without solid black areas."""
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    out = 45 + 210 * np.power(g, 0.85)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)).convert("RGB")


def annotate(im, marks, k, bw):
    d = ImageDraw.Draw(im)
    for num, (x0, y0, x1, y1) in marks:
        x0, y0, x1, y1 = (v * k for v in (x0, y0, x1, y1))
        box = (x0 - 4, y0 - 4, x1 + 4, y1 + 4)
        r = 17
        cx, cy = x0 - 4, y0 - 4
        if bw:
            d.rounded_rectangle(box, radius=6, outline=(0, 0, 0), width=7)
            d.rounded_rectangle(box, radius=6, outline=(255, 255, 255), width=3)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255), outline=(0, 0, 0), width=4)
            d.text((cx, cy), str(num), font=FONT, fill=(0, 0, 0), anchor="mm")
        else:
            d.rounded_rectangle(box, radius=6, outline=RED, width=4)
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=RED, outline=(255, 255, 255), width=2)
            d.text((cx, cy), str(num), font=FONT, fill=(255, 255, 255), anchor="mm")
    return im


def shot(name, marks=(), crop=None):
    """marks: list of (number, rect). Rects are in window (logical) coordinates."""
    pump(0.2)
    pm = ed.grab()
    k = pm.width() / ed.width()
    path = os.path.join(OUT, name)
    pm.save(path)
    raw = Image.open(path).convert("RGB")
    for out_dir, bw in ((OUT, False), (OUT_BW, True)):
        im = annotate(to_print_grey(raw) if bw else raw.copy(), marks, k, bw)
        if crop:
            im = im.crop(tuple(int(v * k) for v in crop))
        im.save(os.path.join(out_dir, name))
    print("saved", name)


def plane_box(d, pad=1.15):
    r = max(d.w, d.h) * pad / 2
    return img_rect(d.cx - r, d.cy - r, d.cx + r, d.cy + r)


pump(0.6)
# 1. the three-step flow
shot("01_flow.png", [(1, wrect(ed.model_combo)), (2, wrect(ed.b_load)),
                     (3, tab_rect(0)), (4, wrect(ed.b_run))])

load("yolo11s-obb.onnx")
geneva = os.path.join(ROOT, "dataset", "04_Geneva_large_colourful.png")
ed.open_path(geneva)
ed.run_detection()
wait()
shot("02_result.png", [(1, wrect(ed.report)), (2, wrect(ed.conf_s)), (3, wrect(ed.det_list))])
shot("02b_card.png", crop=wrect(ed.report))

ed.heat_cb.setChecked(True)
wait()
shot("03_heatmap.png", [(1, wrect(ed.heat_cb)), (2, wrect(ed.b_orig))])
ed.heat_cb.setChecked(False)
wait()

# 2A. condition: pixelate a selection
ed.live_cb.setChecked(True)
big = sorted((d for d in ed.dets if d.label == "plane"), key=lambda d: -d.w * d.h)[:3]
x0 = min(d.cx - max(d.w, d.h) / 2 for d in big) - 20
y0 = min(d.cy - max(d.w, d.h) / 2 for d in big) - 20
x1 = max(d.cx + max(d.w, d.h) / 2 for d in big) + 20
y1 = max(d.cy + max(d.w, d.h) / 2 for d in big) + 20
ed.set_selection(ed.clamp_rect(x0, y0, x1, y1))
ed.sliders["pixelate"].setValue(0.3, emit=True)
wait()
shot("04_condition.png", [(1, img_rect(*ed.sel)), (2, wrect(ed.sliders["pixelate"])), (3, wrect(ed.report))])
ed.reset_sliders()
ed.select_none()

# 2B. decoy on open ground
ed.modified = False
london = os.path.join(ROOT, "dataset", "06_London_grass_runway.png")
ed.open_path(london)
ed.run_detection()
wait()
ed.tabs.setCurrentIndex(1)
H, W = ed.base.shape[:2]
rng = np.random.default_rng(1)
for _ in range(200):
    cx, cy = rng.uniform(150, W - 150), rng.uniform(150, H - 150)
    if all((d.cx - cx) ** 2 + (d.cy - cy) ** 2 > 250 ** 2 for d in ed.dets):
        break
ed.paste_file(os.path.join(lab.PATCH_DIR, "decoy_phantom_plane.png"))
ed.floating["cx"], ed.floating["cy"] = cx, cy
ed.refresh()
wait()
shot("05_decoy.png", [(1, tab_rect(1)), (2, img_rect(cx - 90, cy - 90, cx + 90, cy + 90)), (3, wrect(ed.report))])

# 2C. cloak on one aircraft
ed.modified = False
ed.floating = None
ed.open_path(london)
ed.run_detection()
wait()
target = max((d for d in ed.dets if d.label == "plane"), key=lambda d: d.w * d.h)
ed.paste_file(os.path.join(lab.PATCH_DIR, "cloak_hide_plane.png"))
ed.scale_s.setValue(0.33 * max(target.w, target.h) / 128, emit=True)
ed.floating["cx"], ed.floating["cy"] = target.cx, target.cy
ed.refresh()
wait()
shot("06_cloak.png", [(1, wrect(ed.scale_s)), (2, plane_box(target)), (3, wrect(ed.report))])

# 2D. tampered image + cross-check
ed.modified = False
ed.floating = None
ed.live_cb.setChecked(False)
ed.open_path(os.path.join(ROOT, "adversarial", "invisible_noise", "04_Geneva_adversarial.png"))
ed.run_detection()
wait()
ed.crosscheck()
end = time.time() + 90
while ed.cross is None and time.time() < end:
    pump(0.1)
shot("07_tamper.png", [(1, wrect(ed.b_cross)), (2, wrect(ed.report))])

# 3. cases
ed.modified = False
ed.tabs.setCurrentIndex(2)
ed.open_path(os.path.join(ROOT, "cases", "case1_kilo.png"))
pump(0.3)
shot("08_case_open.png", [(1, tab_rect(2)), (2, wrect(ed.image_state)), (3, wrect(ed.b_run)),
                          (4, wrect(ed.b_orig)), (5, wrect(ed.b_cross))])
ed.modified = False
ed.close()
