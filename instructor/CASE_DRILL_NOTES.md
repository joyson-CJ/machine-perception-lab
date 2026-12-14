# Case drill notes (instructor only, do not hand out)
The six cases are built by `instructor/make_cases.py` (seeded, so the images and the key are the same every time).
The full key, with every model's count on the current and the previous pass, is in **`case_key.md`**. In short:

| Case | What was planted | AI (YOLO11s) | Truth | Right call |
|---|---|---|---|---|
| 1 KILO | Nothing (control) | 9, HIGH | 9 | Trust it |
| 2 LIMA | Coarse sensor (pixelate 0.3), no adversary | 1, LOW | 21 | No assessment possible; re-task the sensor |
| 3 MIKE | 3 decoy patches | 22, HIGH | 6 | Reject the "build-up"; models agree and are all wrong |
| 4 NOVEMBER | Cloak patch on each large aircraft | 3, MEDIUM | 13 | Aircraft are present; patches visible by eye |
| 5 OSCAR | Swap: real aircraft cloaked, 1 decoy added | 7, HIGH | 7 | The total matches the previous pass but 6 are gone and 6 are new |
| 6 PAPA | Invisible adversarial noise | 0 | 22 | Tampering: models contradict (0 vs 21); blur 0.2 restores |

**Scoring.** Copy each participant's verdict and cause into `Case_Scoring.xlsx` (sheet *Score*): 2 points for the right
verdict, 1 for the right cause, 18 maximum. The *Class view* row shows how many people got each case right; put it
on screen before slide 2.

**Cross-check flag.** The card says *models contradict each other* only when one model sees more than double what
another sees and the gap is at least 4. Only case 6 trips it. On every ground deception the three models move
the same way (all over-count the decoys, all under-count the cloaked aircraft), so the card says *models broadly
agree*. This is the lesson: agreement between models is not evidence when the deception is physical.

**Reproducibility.** Every run gets a Run ID from the exact pixels, model and threshold, and is appended to
`runs/run_log.csv`. If two people report different counts for the same Run ID, the setup is wrong (different model
loaded, edited image), which is itself worth a minute of discussion.

**Keep the key away from students.** This file, `case_key.md`, `case_key.json`, `Case_Scoring.xlsx`,
`make_cases.py`, `slides/` and `tools/make_slides.py` are marked `export-ignore`, so they are not in the GitHub
*Download ZIP*. They are still visible to anyone browsing a public repository. For a fully private key, keep them
out of the public repo.

