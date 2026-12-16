"""Build a black-and-white paper version of the participant worksheet.

  python tools\\make_print_worksheet.py

Same questions as worksheet/Exercise1_Worksheet.xlsx, laid out for writing by hand: fill-in lines,
and "circle one" where the Excel sheet has a dropdown. Case questions come from cases/cases.json and
the limits-note questions from the workbook, so the two stay in step.
Writes print/Exercise1_Worksheet_colour.pdf and print/Exercise1_Worksheet_print_BW.pdf with Microsoft Edge.
"""
import html
import json
import os
import subprocess

from openpyxl import load_workbook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(ROOT, "print", "_worksheet_print_bw.html")
OUTS = {"bw": os.path.join(ROOT, "print", "Exercise1_Worksheet_print_BW.pdf"),
        "colour": os.path.join(ROOT, "print", "Exercise1_Worksheet_colour.pdf")}
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
* { box-sizing: border-box; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.8pt; color: #000; margin: 0; line-height: 1.3; }
h1 { font-size: 18pt; margin: 0 0 2px; }
h2 { font-size: 13pt; margin: 12px 0 3px; padding-bottom: 3px; border-bottom: 2px solid #000; }
p { margin: 3px 0 6px; }
.sub { font-size: 10pt; margin-bottom: 8px; }
.who { display: flex; gap: 14px; margin: 6px 0 8px; }
.who div { flex: 1; }
.rules { border: 1px solid #000; padding: 6px 9px; margin: 6px 0 4px; font-size: 9.2pt; }
.rules .rt { display: block; font-weight: bold; margin-bottom: 2px; }
.block { border: 1.5px solid #000; margin: 7px 0; padding: 6px 9px 7px; break-inside: avoid; page-break-inside: avoid; }
.bt { font-weight: bold; font-size: 10.5pt; }
.q { font-style: italic; margin: 1px 0 4px; }
.row { display: flex; gap: 12px; align-items: flex-end; margin-top: 7px; }
.f { flex: 1; display: flex; align-items: flex-end; gap: 5px; white-space: nowrap; }
.f .l { flex: 1; border-bottom: 1px solid #000; height: 15px; min-width: 38px; }
.roomy .row { margin-top: 11px; }
.w2 { flex: 2; } .w3 { flex: 3; }
.opts { white-space: nowrap; }
.opts span { border: 1px solid #000; border-radius: 9px; padding: 0 6px; margin-left: 3px; font-size: 9pt; }
.hint { font-size: 8.5pt; font-style: italic; }
.line { border-bottom: 1px solid #000; height: 27px; }
.ex { border: 1px dashed #000; padding: 4px 8px; font-size: 8.8pt; margin: 4px 0 6px; }
.page { page-break-before: always; }
.meanings { font-size: 8.8pt; border: 1px solid #000; padding: 5px 9px; margin-top: 6px; }
.meanings div { margin: 1px 0; }
"""

# Same palette as the task guide: navy panels, red accents.
COLOUR_CSS = """
h1 { color: #1f2a36; }
h2 { border-bottom-color: #1f2a36; color: #1f2a36; }
.rules { background: #f4f6f8; border-color: #c9d0d8; border-left: 4px solid #1f2a36; }
.ex { background: #fdf1f2; border-color: #e63946; }
.block { border-color: #1f2a36; padding-top: 0; }
.bt { background: #1f2a36; color: #fff; margin: 0 -9px 5px; padding: 4px 9px; }
.q { margin-top: 2px; }
.opts span { border-color: #1f2a36; color: #1f2a36; }
.f .l, .line { border-bottom-color: #5b6673; }
.meanings { background: #f4f6f8; border-color: #c9d0d8; }
"""


def e(t):
    return html.escape(str(t))


def field(label, cls=""):
    return f'<div class="f {cls}">{e(label)}<span class="l"></span></div>'


def circle(label, options):
    spans = "".join(f"<span>{e(o)}</span>" for o in options)
    return f'<div class="opts">{e(label)} <i class="hint">(circle)</i>{spans}</div>'


def main():
    cases = json.load(open(os.path.join(ROOT, "cases", "cases.json"), encoding="utf8"))
    wb = load_workbook(os.path.join(ROOT, "worksheet", "Exercise1_Worksheet.xlsx"))
    limits = [wb["Part 4 Limits note"][f"A{r}"].value for r in range(4, 9)]
    meanings = [wb["Part 3 Cases"][f"A{r}"].value for r in range(14, 20)]
    checks = ["Eye", "Previous pass", "Cross-check", "Heat map", "Blur test"]

    for kind, out in OUTS.items():
        css = CSS + (COLOUR_CSS if kind == "colour" else "")
        render(build(css, cases, limits, meanings, checks), out)


def build(css, cases, limits, meanings, checks):
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>"]
    h.append("<h1>Exercise 1: Can you trust the AI?</h1>")
    h.append("<div class='sub'>Individual worksheet · Day 1 · 45 minutes</div>")
    h.append("<div class='who'>" + field("Name", "w3") + field("Date") + "</div>")
    h.append("<div class='rules'><span class='rt'>How to fill this in</span>"
             "Write the <b>Run ID</b> from the assessment card next to every count. Where options are given, circle one.<br>"
             "Keep these settings fixed unless a step says otherwise: <b>YOLO11s</b>, confidence threshold <b>0.25</b>. "
             "Anyone with the same image and settings gets the same Run ID and the same count.</div>")

    # Part 2
    h.append("<h2>Part 2: Break it yourself (15 min)</h2>")
    h.append("<p>Run each attack once. Record the count before and after, and what (if anything) gave it away.</p>")
    h.append("<div class='ex'><b>Example (blur):</b> 06_London_grass_runway · blur slider 1.0 on the whole image · "
             "before A1B2-C3D4, 7 aircraft · after 9F8E-7D6C, 0 aircraft · change −7 · cross-check 0 / 0 / 0 · "
             "contradict: No · gave it away: Eye · real world: cloud or a low-quality sensor</div>")
    for name in ["A. Condition", "B. Decoy", "C. Concealment", "D. Tampering"]:
        h.append(f"<div class='block'><div class='bt'>{e(name)}</div>")
        h.append("<div class='row'>" + field("Image used", "w2") + field("What you did", "w3") + "</div>")
        h.append("<div class='row'>" + field("Run ID before", "w2") + field("Aircraft before") +
                 field("Run ID after", "w2") + field("Aircraft after") + field("Change") + "</div>")
        h.append("<div class='row'>" + field("Cross-check after (n / s / m)", "w2") +
                 circle("Card says models contradict?", ["Yes", "No", "Not run"]) + "</div>")
        h.append("<div class='row'>" + circle("What gave it away?", checks + ["Nothing caught it"]) + "</div>")
        h.append("<div class='row'>" + field("Real-world equivalent", "w3") + "</div></div>")

    # Part 3
    h.append("<h2 class='page'>Part 3: The assessment desk (20 min)</h2>")
    h.append("<p>Open each case from the Cases tab. Decide whether the AI count can be trusted and what you would use for a decision. "
             "About three minutes per case.</p>")
    for fname, c in cases.items():
        q = (c.get("context", "") + " " + c["question"]).strip()
        h.append(f"<div class='block roomy'><div class='bt'>{e(c['title'])}</div><div class='q'>Question: {e(q)}</div>")
        h.append("<div class='row'>" + field("Run ID", "w2") + field("AI count") +
                 circle("Confidence", ["HIGH", "MEDIUM", "LOW", "—"]) + "</div>")
        h.append("<div class='row'>" + field("Previous pass count", "w2") + field("Gone") + field("New") +
                 field("Cross-check (n / s / m)", "w2") + "</div>")
        h.append("<div class='row'>" + circle("Checks you used", checks).replace("(circle)", "(circle all)") + "</div>")
        h.append("<div class='row'>" + circle("Trust the AI count?", ["Trust", "Do not trust"]) +
                 field("Your aircraft estimate") + "</div>")
        h.append("<div class='row'>" + circle("Cause", ["None", "Condition", "Decoy", "Concealment", "Swap",
                                                         "Tampering"]) + "</div>")
        h.append("<div class='row'>" + field("What you would use for a decision (one line)", "w3") + "</div></div>")
    h.append("<div class='meanings'><b>Cause meanings</b>" + "".join(f"<div>{e(m)}</div>" for m in meanings) + "</div>")

    # Part 4
    h.append("<h2 class='page'>Part 4: Perception limits note (5 min)</h2>")
    h.append("<p>This is the exercise output. Short answers. Each one should point to a Run ID or a case.</p>")
    for q in limits:
        h.append(f"<div class='block'><div class='bt'>{e(q)}</div>" + "<div class='line'></div>" * 5 + "</div>")
    h.append("</body></html>")
    return "".join(h)


def render(doc, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(TMP, "w", encoding="utf8").write(doc)
    url = "file:///" + TMP.replace("\\", "/").replace(" ", "%20")
    prof = os.path.join(os.environ.get("TEMP", ROOT), "edge_print_profile")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={prof}", f"--print-to-pdf={out}", url],
                   check=True, capture_output=True, timeout=120)
    os.remove(TMP)
    print("wrote", out)


if __name__ == "__main__":
    main()
