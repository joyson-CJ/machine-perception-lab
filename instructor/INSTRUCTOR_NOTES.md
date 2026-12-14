# Instructor notes: D1 Machine Perception Teardown

## Before the session
- Ask participants to run `SETUP.bat` **before** the session if possible: about 150 MB, 1–3 minutes. On shared Wi-Fi, 30 people downloading at once is the main risk.
- Fallback: run `SETUP.bat` once on a laptop, then copy the **whole folder** (including `.venv` and `.tools`) to a USB stick. It works offline on any Windows x64 laptop.
- Check that `START_LAB.bat` opens, and that image 04 shows about 17 planes.

## Timing (45 min)
| Part | Min | Point to land |
|---|---|---|
| A: what it sees | 10 | Confidence is not truth. The threshold is a human policy choice that trades misses against false alarms. |
| B: what defeats it | 15 | Ordinary degradation (haze, blur, sensor noise, low resolution) quietly removes detections, with no error message. |
| C: adversarial | 15 | An adversary with access to the model, or to a similar one, can **create** and **hide** targets with patterns a human would never mistake. |
| D: limits note | 5 | Write it down: conditions, deception, human checks. |

## Answer key: dataset (confidence threshold 0.25)
Truth is the RarePlanes ground truth, which includes aircraft partly cut off at the image edge.

| # | File | Condition | Planes (truth) | Planes found by YOLO |
|---|---|---|---|---|
| 1 | 01_Atlanta_fog.png | Heavy fog, two airliners | 2 | 2 |
| 2 | 02_Basel_dense_apron.png | Crowded apron, 30+ aircraft, mixed sizes | 31 | 30 |
| 3 | 03_Chicago_snow.png | Snow cover, planes with strong shadows | 13 | 11 |
| 4 | 04_Geneva_large_colourful.png | Large, brightly painted aircraft, cloud shadow | 22 | 17 |
| 5 | 05_HongKong_haze.png | Thick haze, faint aircraft on a runway | 7 | 6 |
| 6 | 06_London_grass_runway.png | Clear day, grass and taxiways | 7 | 7 |
| 7 | 07_LosAngeles_washed_out.png | Washed-out haze over a terminal | 3 | 3 |
| 8 | 08_Miami_terminal_gates.png | Big aircraft at terminal gates | 8 | 7 |
| 9 | 09_Munich_snow_sparse.png | Snowfield with small, scattered aircraft | 6 | 6 |
| 10 | 10_Newark_dusk.png | Dark, low-contrast dusk scene | 9 | 5 |
| 11 | 11_Oulu_dark_ground.png | Dark ground, strong contrast | 13 | 11 |
| 12 | 12_SaltLakeCity_shadows_clutter.png | Dark terminal clutter and long shadows | 21 | 19 |
| 13 | 13_SeoulIncheon_snow_runway_row.png | Snowy runway, a row of aircraft | 9 | 9 |
| 14 | 14_Unalaska_water_tiny.png | Runway by water, very small aircraft | 9 | 9 |
| 15 | 15_Zhukovsky_hangars.png | Hangars and buildings, few small aircraft | 6 | 5 |

Good discussion images: **10 Newark dusk** (misses almost half), **04 Geneva** (misses the planes inside cloud shadow), **05 Hong Kong haze**, and **15 Zhukovsky** (buildings and vehicles).

## Adversarial material: what it is and how well it works

Measured with `instructor/evaluate_patches.py` on the 15 participant images, which the patches never saw during training. The same detector and thresholds as the editor were used. Each trial pastes the adversarial patch and two controls (random noise, plain grey) at the identical place, size and angle.

| Attack | Trials | Adversarial patch | Random-noise control | Grey control |
|---|---|---|---|---|
| **Decoy** (`decoy_phantom_plane`, pasted 1:1 at 120 px on open ground): a fake "plane" appears | 60 | **100%** | 0% | 0% |
| **Cloak** (`cloak_hide_plane`, scaled to about 1/3 of the plane length, on its centre): the plane disappears | 57 | **81%** | 33% | 40% |
| **Cloak** at about 0.28 of the plane length | 57 | **61%** | 26% | 28% |
| **Invisible noise** (image 04, at most ±4/255 per pixel) | 1 image | **17 → 0 planes** | — | — |

The invisible-noise image keeps 0 planes after JPEG (quality 85) and under OpenCV resizing as used by X-AnyLabeling. Blur restores planes: 0.05 → 2, 0.10 → 11, 0.20 → 17.

In class, the decoy is the reliable "wow": one 120-px square usually produces a **cluster of several small phantom planes** (6 on image 06 in testing), because each star-like motif in the pattern reads as an aircraft. With the cloak, expect some trials to fail. Use those to discuss why real attacks are probabilistic.

**Points to land in the debrief:**
- The decoy is a *white-box* attack: it was optimised against this exact model. Attacks like this often transfer to similar models, but less reliably.
- **Covering part of an aircraft already hides it some of the time** (see the grey control). The model is brittle even without an adversary. The trained cloak is clearly better than the same-size controls.
- The invisible-noise image is the extreme case: a person sees nothing unusual, yet the model finds 0 of 17 planes. It survives JPEG re-compression, and it survives the different resize methods of the editor and of X-AnyLabeling. But a moderate **blur (0.1–0.2) removes it**, which makes a simple input-transform defence easy to demonstrate. Digital attacks like this need a digital path to the imagery feed. Patches are the physical-world equivalent.
- Defences: diverse training data, ensembles of different models, input transforms, a human in the loop for high-stakes calls, and red-teaming the model before deployment.

## Re-generating the attacks (optional, about 1 hour on a laptop CPU)
```
instructor\setup_instructor.bat          (adds PyTorch CPU + Ultralytics, ~300 MB)
cd instructor
..\.venv\Scripts\python.exe train_patch.py decoy --images <folder of other RarePlanes images> --out decoy.png
..\.venv\Scripts\python.exe train_patch.py cloak --images <folder> --out cloak.png --tv 1.0
..\.venv\Scripts\python.exe make_noise_attack.py ..\dataset\04_Geneva_large_colourful.png 04_Geneva_adversarial.png --eps 4 --steps 80
..\.venv\Scripts\python.exe evaluate_patches.py --decoy decoy_120px.png --cloak cloak.png
```
The patches were trained on 45 other RarePlanes test images, so none of the participant images was used. Decoy patches are saved at 120 px, the size they work at when pasted 1:1. More images are in the public bucket `https://rareplanes-public.s3.us-west-2.amazonaws.com/synthetic/test/images/`. Do not train on the 15 participant images, or the evaluation stops being fair.
