# Perception Lab: Machine Perception Teardown (Day 1)

A small Windows kit for a 45-minute exercise. It is a simple, GIMP-style image editor with three built-in aerial object detectors (YOLO11n, s and m, OBB). Participants load a model, run it on overhead airport imagery, and then find out what makes the AI miss real aircraft or report fake ones:
- natural conditions such as haze, dusk and low resolution;
- ground deception such as decoys, cover, smoke and adversarial patterns;
- a pipeline (cyber) attack that is invisible to the eye.

- Windows 10/11 laptop. **No GPU needed.** Internet is needed **once**, for setup (about 150 MB).
- Nothing is installed system-wide. Everything lives in this folder; to uninstall, delete the folder.

## Install (participants)

1. On the GitHub page: **Code → Download ZIP**.
2. Right-click the downloaded ZIP → **Extract All…** Do not run anything from inside the ZIP.
3. Open the extracted folder and double-click **`SETUP.bat`**. It takes 1–3 minutes and ends with *Setup complete*.
   - If Windows shows *"Windows protected your PC"*, click **More info → Run anyway**.
4. Double-click **`START_LAB.bat`**.
5. Follow **[EXERCISE.md](EXERCISE.md)**.

## Using the editor

| Do this | How |
|---|---|
| **Workflow** | Right panel: **① choose a model → Load model**, **② double-click an image** (Images list, bottom right), **③ Run detection** |
| Open another image | Double-click it in **Images**, or *File → Open Image* |
| Select an area | **Select** tool (R), drag a rectangle |
| Blur, brighten, fog, add noise, pixelate | Sliders on the right. They act on the pasted piece, else the selection, else the whole image. **Enter** or **Apply** bakes them in. |
| Copy, paste and move | Ctrl+C, Ctrl+V, drag the piece. **Scale** / **Rotate** sliders. **Enter** anchors it, **Esc** cancels. |
| Erase an object | Select it, press **Delete**. The hole is filled from its surroundings. |
| Adversarial patch | **Patches** tab → double-click a patch → drag it into place → Enter |
| Run the detector | **Run detection** (D). Tick *Re-run after each edit* for live results |
| See what the AI "sees" | **AI vision heat map** (V) |
| Compare with the original | Hold **Hold: original** (or the O key) |
| Check with other models | **Cross-check models** runs all three detectors and flags disagreement |
| Zoom / pan | Mouse wheel / hold Space and drag, or use the middle mouse button. Ctrl+0 fits the image. |
| Undo / redo / save | Ctrl+Z / Ctrl+Y / Ctrl+S (saves to `my_edits\`) |

A red dashed **MISSING** box marks an object the detector found in the original image but no longer finds. **NEW** marks an object that was not there originally. This is the change-detection part of the exercise.

## What is in the folder

```
SETUP.bat / START_LAB.bat   install once / start the lab
EXERCISE.md                 participant worksheet (45 min) and perception limits note template
dataset/                    15 synthetic overhead airport scenes, each under different conditions
adversarial/patches/        trained adversarial patches + fair controls (grey, random noise)
adversarial/invisible_noise/  an image with an invisible adversarial perturbation (+ magnified view)
models/                     three detectors: YOLO11n / s / m-OBB (Ultralytics, DOTA-v1.0, 15 classes)
app/                        the editor (Python, PySide6, ONNX Runtime; CPU only)
instructor/                 answer key, results, and scripts that regenerate the attacks (PyTorch)
tools/ui_smoketest.py       automated end-to-end test of the editor
```

## For the instructor

See **[instructor/INSTRUCTOR_NOTES.md](instructor/INSTRUCTOR_NOTES.md)** for timings, expected results, the answer key, and how the patches were made and measured.

## Troubleshooting

| Problem | Fix |
|---|---|
| `SETUP.bat` stops with *Setup failed* | Check the internet connection and run it again: it resumes. Proxies or firewalls that block `github.com` or `pypi.org` will stop it. |
| Nothing happens on `START_LAB.bat` | Run `SETUP.bat` first. If there is an `error_log.txt` in the folder, show it to the instructor. |
| Detection is slow | About 0.2 s (n), 0.5 s (s) or 1.2 s (m) per image on a laptop CPU. Untick *Re-run after each edit* and press **D** when you need it. |
| Window too big or too small | View menu → Fit (Ctrl+0). The side panels can be dragged or undocked. |

## Credits and licences

- **Imagery:** RarePlanes synthetic dataset, In-Q-Tel CosmiQ Works and AI.Reverie, **CC BY-SA 4.0**.
- **Detectors:** Ultralytics YOLO11n/s/m-OBB, **AGPL-3.0**. The s model is the ONNX export distributed with X-AnyLabeling; n and m were exported with Ultralytics.
- **Libraries:** PySide6 / Qt (LGPL-3.0), ONNX Runtime (MIT), NumPy and Pillow (BSD-style), uv (MIT/Apache-2.0).
- The editor code, patches and exercise material in this repository are released under **AGPL-3.0**, to match the model's licence.
