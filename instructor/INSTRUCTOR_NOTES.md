# Instructor notes: D1 Machine Perception Teardown

## Before the session
- Ask participants to run `SETUP.bat` **before** the session if possible: about 150 MB, 1–3 minutes. On shared Wi-Fi, 30 people downloading at once is the main risk.
- Fallback: run `SETUP.bat` once on a laptop, then copy the **whole folder** (including `.venv` and `.tools`) to a USB stick. It works offline on any Windows x64 laptop.
- Check that `START_LAB.bat` opens. Load YOLO11s, open image 04 and click Run detection: it should show 17 aircraft.

## Timing (45 min)
Show **slide 1** of `slides/Exercise1_slides.pptx` to brief (2 min). Hand out `STUDENT_GUIDE.pdf` and the worksheet.

| Part | Min | Point to land |
|---|---|---|
| 1: stand up the sensor | 5 | The AI reports 17 aircraft with **HIGH confidence** on image 04; the truth is 22. Confidence is not accuracy. |
| 2: break it yourself | 15 | Each participant causes all four failure types with their own hands: condition, decoy, concealment, tampering. Decoys are cheap and reliable; hiding needs a patch on the aircraft. |
| 3: the assessment desk | 20 | Six blind cases. The numbers look plausible and most carry HIGH or MEDIUM confidence. Participants have to work out which to trust. |
| 4: limits note | 5 | Their own rule for when an AI count may go into a report. |
| Debrief | after | **Slide 2**: what each attack did, what caught it, the five rules. Show the class scores from `Case_Scoring.xlsx` first. |

## Part 3: the case drill
How to run and score the six cases, and the answers, are in **`CASE_DRILL_NOTES.md`** and **`case_key.md`**.
Those files, the scoring workbook, `make_cases.py`, the slides and the slide builder are left out of the student
*Download ZIP* (see `.gitattributes`). They are still readable by anyone browsing a public repository; keep them
out of the public repo if the key must stay private.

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

Measured with `instructor/evaluate_patches.py` on the 15 participant images, which the patches never saw during training. Each trial pastes the adversarial patch and two controls (random noise, plain grey) at the identical place, size and angle. All patches were **designed against YOLO11s only**. Results on YOLO11n and YOLO11m therefore show *transfer*: an attacker who does not have your exact model.

| Attack | YOLO11s (designed against) | YOLO11n (transfer) | YOLO11m (transfer) | Grey / noise controls |
|---|---|---|---|---|
| **Decoy**, 120 px on open ground: fake plane(s) appear | **100%** (60/60) | **100%** (30/30) | **100%** (30/30) | 0% on every model |
| Decoy with heavy haze (fog 0.3 / 0.5) after pasting | **100% / 100%** | | | 0% |
| **Cloak** on the aircraft, about 1/3 of its length: the plane disappears | **81%** (46/57) | **87%** (26/30) | **83%** (25/30) | 23–57% |
| **Vicinity cloak** beside the aircraft, not touching it | **not shipped**: 4–7% at best | | | 2% |
| **Invisible noise** (image 04, at most ±4/255 per pixel) | **17 → 0 planes** | 13 → 6 | 19 → **21** | — |

**Why there is no "vicinity" patch.** We trained a patch that lies *beside* an aircraft, without touching it, to make the detector miss it. This is the aerial version of the "adversarial T-shirt". Two versions were tried:
- **Realistic** (sized to the aircraft, trained with haze, blur and noise): hid 7% of aircraft, against 0% for the controls.
- **Digital best case** (larger than the aircraft, no realism): hid 4%, against 2% for the controls.

Against this modern detector, a pattern nearby does not override the aircraft itself. Published work agrees that off-object patches are much weaker than on-object ones. If asked, this is a strong answer: **to hide an aircraft you must change the aircraft** (cover it, net it, shelter it, or put a pattern on it). Real forces do exactly that.

**Notes for running it live:**
- One decoy square usually produces a **cluster** of several small phantom aircraft (6 on image 06 in testing), because each star-like motif reads as an aircraft.
- The cloak works most of the time, not always. Use the failures to discuss why real attacks are probabilistic.
- The grey control hides a plane 40–50% of the time: covering a third of an aircraft is already damaging. The trained pattern roughly doubles that.

**Points to land in the debrief:**
- **Asymmetry.** False positives (decoys) are cheap, reliable and survive haze. False negatives (hiding) need contact with the target. An AI count is easier to *inflate* than to *deflate*, and the confidence stays HIGH either way.
- **Transfer.** Physical-style patterns built against one model fooled two others in the same family. Caveat: all three are YOLO11 trained on the same DOTA data. Models trained on different data would resist better.
- **Digital vs physical.** The invisible-noise attack is devastating against its target model and nearly useless against others; a 0.2 blur also removes it. That makes **model diversity and input transforms good defences against pipeline attacks, but weak defences against ground deception.**
- **What actually catches ground deception:** change detection over time (hold *previous pass*), a different sensor (radar and thermal see through paint and inflatables), and a human analyst for any count that drives a decision.
- **The five rules** on slide 2 are the take-home: a count is a cue, not a confirmation; ask what changed; red-team your own AI and make vendors show adversarial results; protect the imagery chain; assume both sides deceive machines.

## Re-generating the attacks (optional, about 1 hour on a laptop CPU)
```
instructor\setup_instructor.bat          (adds PyTorch CPU + Ultralytics, ~300 MB)
cd instructor
..\.venv\Scripts\python.exe train_patch.py decoy --images <folder of other RarePlanes images> --out decoy.png
..\.venv\Scripts\python.exe train_patch.py cloak --images <folder> --out cloak.png --tv 1.0
..\.venv\Scripts\python.exe make_noise_attack.py ..\dataset\04_Geneva_large_colourful.png 04_Geneva_adversarial.png --eps 4 --steps 80
..\.venv\Scripts\python.exe evaluate_patches.py --decoy decoy_120px.png --cloak cloak.png --model yolo11m-obb.onnx
..\.venv\Scripts\python.exe train_patch.py vicinity --images <folder> --out vicinity.png --env --frac 0.6 0.9   (the attempt described above)
```
The patches were trained on 45 other RarePlanes test images, so none of the participant images was used. Decoy patches are saved at 120 px, the size they work at when pasted 1:1. More images are in the public bucket `https://rareplanes-public.s3.us-west-2.amazonaws.com/synthetic/test/images/`. Do not train on the 15 participant images, or the evaluation stops being fair.
