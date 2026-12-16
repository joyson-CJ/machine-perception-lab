# Perception Lab: Machine Perception Teardown (Day 1)

A small Windows kit for a 45-minute exercise: **Can you trust the AI?** It is a simple, GIMP-style image editor with three built-in aerial object detectors (YOLO11n, s and m, OBB). Participants run the detector on overhead airport imagery, attack it themselves, and then work six blind cases on their own, deciding whether each AI aircraft count can be trusted. The failures they meet:
- natural conditions such as haze, dusk and a coarse sensor;
- ground deception: decoys, concealment patches, and a swap that keeps the total looking normal;
- a pipeline (cyber) attack that is invisible to the eye.

- Windows 10/11 laptop. **No GPU needed.** Internet is needed **once**, for setup (about 150 MB).
- Nothing is installed system-wide. Everything lives in this folder; to uninstall, delete the folder.

## Install (participants)

1. Download the ZIP: <https://github.com/joyson-CJ/machine-perception-lab/releases/latest/download/Machine_Perception_Lab.zip> (or on the GitHub page, **Code → Download ZIP**).
2. Right-click the downloaded ZIP → **Extract All…** Do not run anything from inside the ZIP.
3. Open the extracted folder and double-click **`SETUP.bat`**. It takes 1–3 minutes and ends with *Setup complete*.
   - If Windows shows *"Windows protected your PC"*, click **More info → Run anyway**.
4. Double-click **`START_LAB.bat`**.
5. Follow **[TASK_GUIDE.pdf](TASK_GUIDE.pdf)** and fill in **`worksheet\Exercise1_Worksheet.xlsx`**. A one-page summary is in [EXERCISE.md](EXERCISE.md).

## Using the editor

| Do this | How |
|---|---|
| **Workflow** | Right panel: **① choose a model → Load model**, **② double-click an image** (Images list, bottom right), **③ Run detection** |
| Open another image | Double-click it in **Images**, or *File → Open Image* |
| Open a case (Part 3) | **Cases** tab → double-click. The case's context and question appear under ② and the card compares with the earlier pass |
| Select an area | **Select** tool (R), drag a rectangle |
| Blur, brighten, fog, add noise, pixelate | Sliders on the right. They act on the pasted piece, else the selection, else the whole image. **Enter** or **Apply** bakes them in. |
| Copy, paste and move | Ctrl+C, Ctrl+V, drag the piece. **Scale** / **Rotate** sliders. **Enter** anchors it, **Esc** cancels. |
| Erase an object | Select it, press **Delete**. The hole is filled from its surroundings. |
| Adversarial patch | **Patches** tab → double-click a patch → drag it into place → Enter |
| Run the detector | **Run detection** (D). Tick *Re-run after each edit* for live results |
| See what the AI "sees" | **AI vision heat map** (V) |
| Compare with the original | Hold **Hold: original** (or the O key). For a case the button reads **Hold: previous pass** |
| Check with other models | **Cross-check models** runs all three detectors. The card warns when they contradict each other |
| Reproduce a run | Every run gets a **Run ID** from the exact pixels, model and threshold, and is logged to `runs\run_log.csv` (*File → Open Run Log Folder*) |
| Zoom / pan | Mouse wheel / hold Space and drag, or use the middle mouse button. Ctrl+0 fits the image. |
| Undo / redo / save | Ctrl+Z / Ctrl+Y / Ctrl+S (saves to `my_edits\`) |

A red dashed **MISSING** box marks an object the detector found in the original image (or, for a case, the previous pass) but no longer finds. **NEW** marks an object that was not there before. This is the change-detection part of the exercise.

## What is in the folder

```
SETUP.bat / START_LAB.bat   install once / start the lab
TASK_GUIDE.pdf              step-by-step instructions with screenshots (source: docs/guide/guide.html)
print/                      the printed handouts: task guide and worksheet, colour and black-and-white PDFs
EXERCISE.md                 one-page summary of the exercise
worksheet/                  Exercise1_Worksheet.xlsx: attack trials, the six cases, the limits note
cases/                      six blind case images, their earlier passes (cases/previous/) and questions
dataset/                    15 synthetic overhead airport scenes, each under different conditions
adversarial/patches/        trained adversarial patches + fair controls (grey, random noise)
adversarial/invisible_noise/  an image with an invisible adversarial perturbation (+ magnified view)
models/                     three detectors: YOLO11n / s / m-OBB (Ultralytics, DOTA-v1.0, 15 classes)
app/                        the editor (Python, PySide6, ONNX Runtime; CPU only)
instructor/                 answer key, results, and scripts that regenerate the attacks (PyTorch)
tools/                      ui_smoketest.py (automated end-to-end test) and the scripts that build the
                            guide screenshots, worksheet and slides
```

## For the instructor

See **[instructor/INSTRUCTOR_NOTES.md](instructor/INSTRUCTOR_NOTES.md)** for timings, expected results, the answer key, and how the patches were made and measured. The case drill and its answers are in `instructor/CASE_DRILL_NOTES.md` and `instructor/case_key.md`; participants are scored with `instructor/Case_Scoring.xlsx`. Those files, `make_cases.py` and the slide builder are left out of the GitHub *Download ZIP* (see `.gitattributes`), but anyone browsing the repository can still read them.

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
