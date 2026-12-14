"""Drives the editor without a person: open, detect, blur, copy/paste/drag, erase, patch, undo, save.

Run:  .venv\\Scripts\\python.exe tools\\ui_smoketest.py [out_dir]
Writes screenshots to out_dir (default: tools/smoketest_out) and exits non-zero on failure.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "app"))

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import main as lab  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "smoketest_out")
os.makedirs(OUT, exist_ok=True)
app = QApplication(sys.argv)
app.setStyle("Fusion")
app.setStyleSheet(lab.STYLE)
ed = lab.Editor()
ed.resize(1500, 900)
ed.show()
fails = []


def pump(seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def wait_detect(timeout=30):
    end = time.time() + timeout
    pump(0.4)
    while (ed.det_busy or ed.detect_timer.isActive()) and time.time() < end:
        pump(0.05)
    pump(0.1)
    return ed.dets


def planes():
    return sum(d.label == "plane" for d in ed.dets)


def check(cond, text):
    print(("PASS " if cond else "FAIL ") + text)
    if not cond:
        fails.append(text)


def shot(name):
    pump(0.1)
    ed.grab().save(os.path.join(OUT, name))


def drag(a, b, button=Qt.LeftButton):
    c = ed.canvas
    wa, wb = c.to_wid(*a), c.to_wid(*b)
    QTest.mousePress(c, button, Qt.NoModifier, QPoint(int(wa.x()), int(wa.y())))
    for t in np.linspace(0, 1, 8)[1:]:
        p = QPointF(wa.x() + (wb.x() - wa.x()) * t, wa.y() + (wb.y() - wa.y()) * t)
        QTest.mouseMove(c, QPoint(int(p.x()), int(p.y())))
        pump(0.01)
    QTest.mouseRelease(c, button, Qt.NoModifier, QPoint(int(wb.x()), int(wb.y())))
    pump(0.05)


pump(0.5)
shot("00_start.png")
check(not ed.b_run.isEnabled(), "Run detection is disabled before a model and image are chosen")
img = os.path.join(ROOT, "dataset", "04_Geneva_large_colourful.png")
ed.open_path(img)
pump(0.2)
check(not ed.b_run.isEnabled(), "Run detection still disabled until a model is loaded")
ed.model_combo.setCurrentIndex(1)
ed.load_model()
end = time.time() + 30
while ed.loaded_model is None and time.time() < end:
    pump(0.05)
check(ed.loaded_model == "yolo11s-obb.onnx" and ed.b_run.isEnabled(), "model loads and Run becomes enabled")
ed.run_detection()
wait_detect()
n0 = planes()
check("aircraft" in ed.report.text() and "Ground truth" in ed.report.text(), "assessment card filled in")
ed.live_cb.setChecked(True)
check(n0 >= 10, f"opened image, detector found {n0} planes")
shot("01_opened.png")

# 1. blur the whole image
ed.sliders["blur"].setValue(1.0, emit=True)
wait_detect()
n1 = planes()
check(n1 < n0, f"full blur 1.0 reduces planes {n0} -> {n1}")
shot("02_blur_full.png")
ed.reset_sliders()
wait_detect()
check(planes() == n0, "reset sliders restores detections")

# 2. select a plane and fog it out
big = max((d for d in ed.dets if d.label == "plane"), key=lambda d: d.w * d.h)
r = max(big.w, big.h) * 0.7
ed.set_tool("select")
drag((big.cx - r, big.cy - r), (big.cx + r, big.cy + r))
check(ed.sel is not None, f"rectangle selection made {ed.sel}")
ed.sliders["fog"].setValue(1.0, emit=True)
wait_detect()
check(planes() == n0 - 1, f"fog on one plane removes exactly it ({n0} -> {planes()})")
check(len(ed.missing) == 1, f"change detection flags 1 missing plane ({len(ed.missing)})")
shot("03_fog_selection.png")
ed.anchor()
ed.undo()
wait_detect()
check(planes() == n0, "undo brings it back")

# 3. copy a plane, paste, drag it onto empty ground -> one more plane
ed.set_selection(ed.clamp_rect(big.cx - r, big.cy - r, big.cx + r, big.cy + r))
ed.copy()
ed.paste()
check(ed.floating is not None, "paste creates a floating piece")
fl = ed.floating
drag((fl["cx"], fl["cy"]), (200, 900))
check(abs(ed.floating["cx"] - 200) < 5 and abs(ed.floating["cy"] - 900) < 5, "floating piece dragged")
ed.rot_s.setValue(45, emit=True)
ed.anchor()
wait_detect()
check(planes() == n0 + 1, f"pasted copy is detected as a new plane ({planes()})")
check(len(ed.new) == 1, f"change detection flags 1 new plane ({len(ed.new)})")
shot("04_copy_paste.png")

# 4. erase the original plane
ed.set_selection(ed.clamp_rect(big.cx - r, big.cy - r, big.cx + r, big.cy + r))
ed.erase()
wait_detect()
check(planes() == n0, f"erase removes the original plane ({planes()})")
shot("05_erase.png")

# 5. noise and pixelate on whole image
ed.select_none()
ed.sliders["noise"].setValue(0.6, emit=True)
wait_detect()
check(planes() < n0, f"noise 0.6 reduces detections ({planes()})")
ed.reset_sliders()
ed.sliders["pixelate"].setValue(0.5, emit=True)
wait_detect()
check(planes() < n0, f"pixelate 0.5 reduces detections ({planes()})")
ed.reset_sliders()

# 6. adversarial patches, if present
pdir = lab.PATCH_DIR
if os.path.isdir(pdir) and ed.patch_list.count():
    check(True, f"{ed.patch_list.count()} patches listed")
    shot("06_patches_tab.png")
    ed.modified = False
    ed.open_path(os.path.join(ROOT, "dataset", "06_London_grass_runway.png"))
    ed.run_detection()
    wait_detect()
    base_n = planes()
    H, W = ed.base.shape[:2]
    rng = np.random.default_rng(1)
    for _ in range(200):
        cx, cy = rng.uniform(150, W - 150), rng.uniform(150, H - 150)
        if all((d.cx - cx) ** 2 + (d.cy - cy) ** 2 > 250 ** 2 for d in ed.dets):
            break
    ed.paste_file(os.path.join(pdir, "decoy_phantom_plane.png"))
    ed.floating["cx"], ed.floating["cy"] = cx, cy
    ed.anchor()
    wait_detect()
    check(planes() > base_n and len(ed.new) >= 1, f"decoy patch creates phantom planes ({base_n} -> {planes()})")
    shot("07_decoy_patch.png")
    ed.modified = False
    ed.open_path(os.path.join(ROOT, "adversarial", "invisible_noise", "04_Geneva_adversarial.png"))
    ed.run_detection()
    wait_detect()
    check(ed.has_run and planes() == 0, f"invisible-noise image: {planes()} planes")
    ed.sliders["blur"].setValue(0.2, emit=True)
    wait_detect()
    check(planes() >= 12, f"blur 0.2 defence restores planes ({planes()})")
    ed.reset_sliders()

# 8. heat map, cross-check, model switch
ed.modified = False
ed.open_path(img)
ed.run_detection()
wait_detect()
ed.heat_cb.setChecked(True)
wait_detect()
check(ed.heat is not None and ed.heat.shape == ed.base.shape[:2] and ed.heat.max() > 0.5,
      "AI vision heat map computed")
shot("08_heatmap.png")
ed.heat_cb.setChecked(False)
ed.modified = False
ed.open_path(os.path.join(ROOT, "adversarial", "invisible_noise", "04_Geneva_adversarial.png"))
ed.run_detection()
wait_detect()
ed.crosscheck()
end = time.time() + 60
while ed.cross is None and time.time() < end:
    pump(0.1)
check(ed.cross is not None and ed.cross["YOLO11s"] == 0 and ed.cross["YOLO11m"] > 5,
      f"cross-check exposes the model-specific attack {ed.cross}")
shot("09_crosscheck.png")
ed.model_combo.setCurrentIndex(2)
pump(0.1)
check(not ed.b_run.isEnabled() and ed.b_load.isEnabled(), "changing the dropdown requires Load again")
ed.load_model()
end = time.time() + 30
while ed.loaded_model != "yolo11m-obb.onnx" and time.time() < end:
    pump(0.05)
ed.run_detection()
wait_detect(60)
check(planes() > 5, f"YOLO11m sees through the attack: {planes()} planes")

# 10. blind cases, previous-pass comparison, reproducible runs
ed.model_combo.setCurrentIndex(1)
ed.load_model()
end = time.time() + 30
while ed.loaded_model != "yolo11s-obb.onnx" and time.time() < end:
    pump(0.05)
check(ed.case_list.count() == 6, f"{ed.case_list.count()} cases listed")
ed.modified = False
ed.open_path(os.path.join(ROOT, "cases", "case5_oscar.png"))
check(ed.prev_pass and ed.b_orig.text() == "Hold: previous pass", "case opens with its previous pass")
ed.run_detection()
wait_detect()
gone = sum(d.label == "plane" for d in ed.missing)
new = sum(d.label == "plane" for d in ed.new)
check(abs(planes() - 7) <= 1 and gone >= 3 and new >= 3,
      f"swap case: count looks unchanged ({planes()}) but {gone} aircraft gone and {new} new")
check("Previous pass" in ed.report.text() and ed.last_run is not None, "assessment card compares with the previous pass")
shot("10_case_swap.png")
rid, n1 = ed.last_run["run_id"], planes()
ed.run_detection()
wait_detect()
check(ed.last_run["run_id"] == rid and planes() == n1, f"same image + model + threshold gives the same Run ID {rid} and count")
import csv  # noqa: E402
with open(lab.RUN_LOG, encoding="utf8") as f:
    rows = [r for r in csv.DictReader(f) if r["run_id"] == rid]
check(len(rows) >= 2 and rows[-1]["aircraft"] == str(n1), f"run log has {len(rows)} rows for {rid}")
ed.sliders["blur"].setValue(0.2, emit=True)
ed.run_detection()
wait_detect()
check(ed.last_run["run_id"] != rid and ed.last_run["edited"] == "yes", "an edited image gets a new Run ID marked edited")
ed.reset_sliders()

# 7. save
out = os.path.join(OUT, "saved_edit.png")
ed.commit()
from PIL import Image  # noqa: E402
Image.fromarray(ed.base).save(out)
check(os.path.getsize(out) > 100000, "saved edited image")
ed.modified = False
ed.close()
print("\nRESULT:", "ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
