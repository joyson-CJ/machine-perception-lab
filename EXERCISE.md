# Exercise 1: Can you trust the count?

Machine perception teardown · Day 1 · 45 minutes · teams of three or four

The full step-by-step instructions, with screenshots, are in **[STUDENT_GUIDE.pdf](STUDENT_GUIDE.pdf)**.
Record everything in **`worksheet\Team_Worksheet.xlsx`** (save a copy as `Team_<name>.xlsx`).

**The situation.** Your formation's imagery cell now gets an AI aircraft count for every satellite pass over an
enemy airfield. The number arrives with a confidence label and goes into the commander's update. The other side
knows this and will try to change what the machine reports. Sometimes the machine is wrong with nobody trying.

**Objective.** Establish what a perception model does and where it fails. Decide, with evidence, when an AI count
can go into a report and what checks it must pass first.

| Part | Time | What you do | Worksheet sheet |
|---|---|---|---|
| 1. Stand up the sensor | 5 min | Load YOLO11s, open `04_Geneva`, run detection, read the assessment card. Count the aircraft yourself. | none |
| 2. Break it yourself | 15 min | Four attacks: a bad condition (pixelate/blur), a decoy patch, a concealment patch on an aircraft, and the tampered image in `adversarial\invisible_noise`. Count before and after, cross-check, note what gave it away. | Part 2 Attacks |
| 3. The assessment desk | 20 min | Six blind cases in the **Cases** tab, each with an earlier pass of the same site. Trust the count or not, the likely cause, and one line for the commander. | Part 3 Cases |
| 4. Perception limits note | 5 min | Five short answers, each pointing to a Run ID or a case. This is what you hand in. | Part 4 Limits note |

## Rules for reproducible runs

- Use YOLO11s at a confidence threshold of 0.25 unless a step says otherwise.
- Write the **Run ID** from the assessment card next to every count. Same image, model and threshold give the same
  Run ID and the same count on any laptop.
- Every run is also logged to `runs\run_log.csv` (*File → Open Run Log Folder*).

## The perception limits note (Part 4)

1. Where did the model fail with nobody attacking it?
2. What fooled it from the ground, and what did that cost the deceiver?
3. What fooled it inside the pipeline, and who would you call?
4. Which check caught which attack? Which attack did cross-checking miss?
5. Your team's rule: when may an AI count go into a report to the commander?
