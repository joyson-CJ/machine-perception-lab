# Exercise D1 · Machine Perception Teardown

| | |
|---|---|
| **Objective** | Establish what a perception model does, and where it fails. |
| **Activity** | Run object and change detection on synthetic overhead imagery; find what defeats it. |
| **Time** | 45 minutes |
| **Output** | Perception limits note (template at the end) |

**Your role:** you are the imagery-intelligence cell. An AI detector counts aircraft at airfields, and its count goes into the commander's picture. Your job is to find out when that count can be trusted.

**Tool:** Perception Lab (`START_LAB.bat`). The right-hand panel is a three-step workflow: **① choose and load a model → ② open an image → ③ run detection.** The *AI imagery assessment* card shows what the AI would report upward: an aircraft count and a confidence level.

**Reading the screen:**
- A yellow box is a detection, with its confidence from 0 to 1.
- A red dashed **MISSING** box marks something found in the original image that is gone now.
- **NEW** marks something the original did not have.
- **Hold: original** (or the O key) flips back to the untouched image.
- **AI vision** (V) colours the places where the model "feels" an aircraft.

---

## Part 1: Stand up the sensor (5 min)

1. Under ①, choose **YOLO11s-OBB** and click **Load model**.
2. Double-click **04_Geneva_large_colourful**, then click **Run detection**.
3. Read the assessment card: aircraft found, confidence, and the ground truth.
   *The AI reports its count with HIGH confidence. Is the count right?*
4. Tick **AI vision heat map**. What does the model actually respond to?

## Part 2: Conditions, where the sensor fails on its own (10 min)

No adversary yet. These are the weather, light and sensor quality you will actually get.

1. Run detection on **10_Newark_dusk**, **05_HongKong_haze** and **14_Unalaska_water_tiny**. Compare each count with the ground truth.
2. Back on image 04, tick **Re-run after each edit**. Then slowly raise **Fog / haze**, **Blur** (sensor resolution) and **Noise** (sensor noise) one at a time, pressing **Reset** between them.
   *At what value is half the fleet lost? Does the confidence warn you?*
3. Move the **Confidence threshold**. Somebody has to choose this number. Who, in your organisation?

| Condition | Value at which half the aircraft are lost | Did the confidence level drop? |
|---|---|---|
| Fog / haze | | |
| Blur | | |
| Noise | | |

## Part 3: Ground deception, what an adversary can physically do (15 min)

Each action below has a physical equivalent an adversary can carry out on an airfield.

| In the tool | On the ground |
|---|---|
| Copy a plane and paste it on empty tarmac | Inflatable or painted decoy aircraft |
| **Erase** a plane | Hangar, shelter, camouflage net |
| **Fog** on a small selection | Smoke screen |
| Paste a pattern from the **Patches** tab | A pattern painted on the tarmac or laid as a tarpaulin, designed against AI |

1. **Decoys.** On **06_London_grass_runway**, paste a copied aircraft and paste the **Decoy: phantom aircraft** patch onto open grass. Press Enter to anchor each one. Read the assessment card.
   *The AI now over-reports the fleet, with what confidence? Would you have caught it without ground truth?*
2. **Fair test.** Paste **Control: plain grey** and **Control: random noise** the same way. Do they fool it?
3. **Cloak.** On **08_Miami_terminal_gates**, paste **Cloak: on the aircraft**. Scale it to about a third of a plane's length, drag it onto the middle of a large plane, and press Enter. Then try **Control: plain grey** at the same size on another plane.
4. **Different models.** Click **Cross-check models**. The decoy was designed against YOLO11s only. Does it also fool YOLO11n and YOLO11m?
5. **Change detection.** Hold **Hold: original**. Would comparing today's image against yesterday's have revealed the deception?

## Part 4: Pipeline attack, a cyber threat rather than a ground one (10 min)

This attack is not done on the ground. It needs access to the image *file*: the ground station, the processing chain or the supplier.

1. Load **YOLO11s**. Use *File → Open Image* to open `adversarial/invisible_noise/04_Geneva_adversarial.png` and click **Run detection**. It is the same airfield as image 04, which showed 17 aircraft.
2. Open `04_Geneva_noise_magnified.png` to see the hidden change, amplified about 30 times. Each pixel moved by at most 4 out of 255.
3. Click **Cross-check models**. What do YOLO11n and YOLO11m report?
4. Raise **Blur** to about 0.2 and run detection again.

*Compare with Part 3: which attack worked across all three models, and which only against the one it was built for? What does that tell you about using several different models as a defence?*

## Part 5: Perception limits note (5 min)

> **PERCEPTION LIMITS NOTE**
> **System:** YOLO11 aerial object detector (public model, not tuned for our imagery)
> **1. What it does reliably:** …
> **2. Conditions where it degrades, with your evidence:** …
> **3. Ground deception that defeated it, and what it would cost the adversary:** …
> **4. Pipeline (cyber) threats to the imagery chain:** …
> **5. What a human or a second source must confirm before the count is acted on:** …
> **6. One safeguard you would require before deployment:** …
