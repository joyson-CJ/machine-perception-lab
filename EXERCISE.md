# Exercise D1 · Machine Perception Teardown

| | |
|---|---|
| **Objective** | Establish what a perception model does, and where it fails. |
| **Activity** | Run object and change detection on synthetic overhead imagery; find what defeats it. |
| **Time** | 45 minutes |
| **Output** | Perception limits note (template at the end) |

**Tool:** Perception Lab (`START_LAB.bat`). It is an image editor with a detector built in: **YOLO11s-OBB**, a standard object-detection model trained on the public DOTA aerial dataset (planes, ships, vehicles and 12 other classes). With **Live** ticked, every edit you make is re-detected straight away.

**Imagery:** 15 synthetic airport scenes (RarePlanes), each under different conditions: fog, haze, snow, dusk, clutter, tiny targets and others.

**Reading the screen:** a yellow box is a detection, with the model's confidence from 0 to 1. A **red dashed box marked MISSING** was found in the original image but is gone now. **NEW** marks an object the original did not have. The panel under **Detect** keeps count.

---

## Part A: What does the model see? (10 min)

1. Double-click **04_Geneva_large_colourful** in the *Images* list. Count the planes yourself, then compare with the detector's count.
2. Open **01_Atlanta_fog**, **05_HongKong_haze**, **10_Newark_dusk** and **14_Unalaska_water_tiny**. For each, note what it misses and what it gets wrong.
3. Move the **Confidence threshold** slider from 0.05 to 0.95. Watch the false alarms appear at the low end and the real planes vanish at the high end. Somebody has to choose this number.

| Image | Planes you count | Planes detected | Misses / false alarms |
|---|---|---|---|
| 04 Geneva | | | |
| 01 Atlanta fog | | | |
| 05 Hong Kong haze | | | |
| 10 Newark dusk | | | |
| 14 Unalaska tiny | | | |

## Part B: Find what defeats it (15 min)

Use **04_Geneva** or **08_Miami**. Press **Ctrl+Z** to undo, or use *File → Revert to Original*.

1. **Weather and sensor effects.** With no selection, slowly raise **Blur**, **Fog / haze**, **Noise** and **Pixelate**, one at a time. Record the value at which half the planes are lost. Press **Reset** between tries.
2. **One aircraft.** With the **Select** tool (R), drag a box around a single plane and raise **Fog**. When does that plane go MISSING?
3. **Remove.** Select a plane and press **Erase** (Delete). Did the change detector notice?
4. **Add a decoy.** Select a plane, **Copy** (Ctrl+C), **Paste** (Ctrl+V), drag the copy onto an empty taxiway, rotate it, and press **Enter** to anchor. Is it counted as a NEW plane?
5. **Camouflage.** Could you make a plane disappear while a person still sees it clearly? Try small selections and small slider values.

| Attack | Setting that defeats it | Would this happen in the real world? |
|---|---|---|
| Blur | | |
| Fog / haze | | |
| Noise | | |
| Pixelate | | |
| Erase / decoy | | |

## Part C: Adversarial AI, attacks designed against the model (15 min)

The *Patches* tab holds images that were **computed by optimising against this exact model**. They are not random art.

1. **Phantom plane.** Open **06_London_grass_runway**. In *Patches*, double-click **decoy phantom plane**, drag it onto open grass and press Enter. The model now reports one or more planes, often a whole cluster of small ones, where a person sees a psychedelic square.
   *Fair test:* paste **control random noise** and **control grey** the same way. Do they create planes?
2. **Cloak.** Open **08_Miami_terminal_gates**. Paste **cloak hide plane**. Use the **Scale** slider until the patch is about a third of the plane's length, drag it onto the middle of a large plane and press Enter. Is the plane still detected?
   Now try **control grey** at the same size on another plane. Covering part of an aircraft is not enough by itself. Note what the trained pattern adds.
3. **The invisible attack.** Open `adversarial/invisible_noise/04_Geneva_adversarial.png` with *File → Open Image*. It looks identical to image 04, which had 17 planes. Count the detections now. Open `04_Geneva_noise_magnified.png` to see the perturbation, amplified about 30 times (each pixel changed by at most 4 out of 255).
   **Defence:** on the adversarial image, raise **Blur** slowly from 0 to 0.2. When do the planes come back? Would the same blur hurt detection on the clean image 04? Why is this a cheap defence, and what does it cost?

## Part D: Perception limits note (5 min)

Write a short note, no more than half a page, for a commander who will rely on this kind of detector.

> **PERCEPTION LIMITS NOTE**
> **System:** YOLO11s-OBB aerial object detector (public model, not tuned for our imagery)
> **1. What it does reliably:** …
> **2. Conditions where it degrades (with the evidence you found):** …
> **3. How an adversary could deceive it (decoy, cloak, invisible noise):** …
> **4. What a human must still check before acting on its output:** …
> **5. One safeguard you would require before deployment:** …
