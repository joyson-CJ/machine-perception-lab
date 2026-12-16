"""Build the participant worksheet and the instructor scoring workbook.

  python tools/make_worksheets.py      (needs openpyxl; author tool, not used by students)

Writes worksheet/Exercise1_Worksheet.xlsx and instructor/Case_Scoring.xlsx.
The scoring key is read from instructor/case_key.json (made by make_cases.py).
"""
import json
import os

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KEY = json.load(open(os.path.join(ROOT, "instructor", "case_key.json"), encoding="utf8"))
CASES = json.load(open(os.path.join(ROOT, "cases", "cases.json"), encoding="utf8"))

FONT = "Arial"
INPUT = PatternFill("solid", fgColor="FFF2B3")
HEAD = PatternFill("solid", fgColor="1F2A36")
BAND = PatternFill("solid", fgColor="E9EDF2")
THIN = Side(style="thin", color="B7BEC7")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP = Alignment(wrap_text=True, vertical="top")

CAUSES = ["None", "Condition", "Decoy", "Concealment", "Swap", "Tampering"]
CAUGHT_BY = ["Eye", "Previous pass", "Cross-check", "Heat map", "Blur test", "Nothing caught it"]


def f(bold=False, size=10, color="000000", italic=False):
    return Font(name=FONT, bold=bold, size=size, color=color, italic=italic)


def title(ws, text, sub):
    ws["A1"] = text
    ws["A1"].font = f(True, 14)
    ws["A2"] = sub
    ws["A2"].font = f(size=10, color="4A5562")
    ws.sheet_view.showGridLines = False


def header(ws, row, names, widths):
    for i, (n, w) in enumerate(zip(names, widths), 1):
        c = ws.cell(row=row, column=i, value=n)
        c.font = f(True, 10, "FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(wrap_text=True, vertical="center")
        c.border = BOX
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.row_dimensions[row].height = 32


def cell(ws, r, c, v=None, inp=False, fmt=None, example=False):
    x = ws.cell(row=r, column=c, value=v)
    x.font = f(italic=example, color="6B7480" if example else "000000")
    x.alignment = WRAP
    x.border = BOX
    if inp:
        x.fill = INPUT
    elif example:
        x.fill = BAND
    if fmt:
        x.number_format = fmt
    return x


def dropdown(ws, options, rng):
    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
    dv.add(rng)
    ws.add_data_validation(dv)


def print_setup(wb):
    """A4 landscape, one page wide, black and white, header row repeated on every page."""
    for ws in wb.worksheets:
        ps = ws.page_setup
        ps.orientation = "landscape"
        ps.paperSize = ws.PAPERSIZE_A4
        ps.fitToWidth = 1
        ps.fitToHeight = 0
        ps.blackAndWhite = True
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.print_options.gridLines = True
        ws.page_margins.left = ws.page_margins.right = 0.4
        if ws.max_row >= 4 and ws["A4"].value and ws["B4"].value:
            ws.print_title_rows = "4:4"


def student():
    wb = Workbook()
    wb.calculation.fullCalcOnLoad = True

    # ---- Start here
    ws = wb.active
    ws.title = "Start here"
    title(ws, "Exercise 1: Can you trust the count?", "Individual worksheet. Save a copy under your own name.")
    rows = [("Name", ""), ("Laptop used", ""), ("Date", "")]
    for i, (k, v) in enumerate(rows, 4):
        ws.cell(row=i, column=1, value=k).font = f(True)
        cell(ws, i, 2, v, inp=True)
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 70
    notes = [
        "How to fill this in",
        "Yellow cells are for you. Grey rows are worked examples; leave them as they are.",
        "Every number you write down must come with the Run ID shown on the assessment card.",
        "",
        "Keep these settings fixed so anyone can repeat your runs",
        "Model: YOLO11s (small, balanced). Confidence threshold: 0.25. Re-run after each edit: off.",
        "Change them only where a step tells you to, and note it.",
        "",
        "Why the Run ID matters",
        "The Run ID is made from the exact pixels the model saw, the model and the threshold.",
        "Anyone who opens the same image with the same settings gets the same Run ID and the same count.",
        "If your numbers differ for the same Run ID, something is wrong with the setup, not the analysis.",
        "Every run is also written to runs/run_log.csv (File > Open Run Log Folder).",
    ]
    for i, t in enumerate(notes, 9):
        c = ws.cell(row=i, column=1, value=t)
        c.font = f(bold=t in ("How to fill this in", "Keep these settings fixed so anyone can repeat your runs",
                               "Why the Run ID matters"))

    # ---- Part 2
    ws = wb.create_sheet("Part 2 Attacks")
    title(ws, "Part 2: Break it yourself (15 min)",
          "Run each attack once. Record the count before and after, and what (if anything) gave it away.")
    names = ["Attack", "Image used", "What you did", "Run ID before", "Aircraft before", "Run ID after",
             "Aircraft after", "Change", "Cross-check after (n / s / m)", "Card says models contradict?",
             "What gave it away", "Real-world equivalent"]
    header(ws, 4, names, [16, 20, 34, 13, 10, 13, 10, 9, 15, 13, 16, 30])
    ex = ["Example: blur", "06_London_grass_runway", "Blur slider 1.0 on the whole image, Apply",
          "A1B2-C3D4", 7, "9F8E-7D6C", 0, None, "0 / 0 / 0", "No", "Eye",
          "Cloud or a defocused, low-quality sensor"]
    for c, v in enumerate(ex, 1):
        cell(ws, 5, c, v, example=True)
    ws.cell(row=5, column=8, value="=IF(OR(E5=\"\",G5=\"\"),\"\",G5-E5)").font = f(italic=True, color="6B7480")
    attacks = ["A. Condition", "B. Decoy", "C. Concealment", "D. Tampering"]
    hints = ["Pixelate or blur part or all of an image",
             "Paste the 'Decoy: phantom aircraft' patch on open ground",
             "Paste the 'Cloak: hide aircraft' patch onto one aircraft",
             "Open adversarial/invisible_noise/04_Geneva_adversarial.png"]
    for i, (a, h) in enumerate(zip(attacks, hints), 6):
        cell(ws, i, 1, a).font = f(True)
        cell(ws, i, 2, None, inp=True)
        x = cell(ws, i, 3, None, inp=True)
        x.comment = Comment(h, "Instructor")
        for c in (4, 5, 6, 7, 9, 12):
            cell(ws, i, c, None, inp=True)
        cell(ws, i, 8, f"=IF(OR(E{i}=\"\",G{i}=\"\"),\"\",G{i}-E{i})")
        cell(ws, i, 10, None, inp=True)
        cell(ws, i, 11, None, inp=True)
        ws.row_dimensions[i].height = 42
    dropdown(ws, ["Yes", "No", "Not run"], "J6:J9")
    dropdown(ws, CAUGHT_BY, "K6:K9")
    ws.freeze_panes = "B5"

    # ---- Part 3
    ws = wb.create_sheet("Part 3 Cases")
    title(ws, "Part 3: The assessment desk (20 min)",
          "Open each case from the Cases tab. Decide whether the AI count can be used and what you would report.")
    names = ["Case", "Question", "Run ID", "AI count (YOLO11s)", "AI confidence",
             "Previous pass count", "Gone", "New", "Cross-check (n / s / m)", "Checks you used",
             "Trust the AI count?", "Cause", "Your aircraft estimate", "What you would report (one line)"]
    header(ws, 4, names, [17, 34, 12, 10, 10, 10, 7, 7, 13, 26, 12, 13, 11, 44])
    ex = ["Example: 06_London (dataset image, not a case)", "How many aircraft are on the apron?", "7C1E-0A42", 7,
          "HIGH", 7, 0, 0, "6 / 7 / 7", "Looked at every box at 100%, cross-check",
          "Trust", "None", 7, "Seven aircraft, all visible by eye, three models agree within one."]
    for c, v in enumerate(ex, 1):
        cell(ws, 5, c, v, example=True)
    for i, k in enumerate(KEY, 6):
        fn = f"case{k['case']}_{k['code'].lower()}.png"
        cell(ws, i, 1, CASES[fn]["title"]).font = f(True)
        cell(ws, i, 2, (CASES[fn].get("context", "") + " " + CASES[fn]["question"]).strip())
        for c in range(3, 15):
            cell(ws, i, c, None, inp=True)
        ws.row_dimensions[i].height = 48
    last = 5 + len(KEY)
    dropdown(ws, ["HIGH", "MEDIUM", "LOW"], f"E6:E{last}")
    dropdown(ws, ["Trust", "Do not trust"], f"K6:K{last}")
    dropdown(ws, CAUSES, f"L6:L{last}")
    ws.freeze_panes = "C5"
    r = last + 2
    for t in ["Cause meanings",
              "None: nothing wrong, the count can be used.",
              "Condition: weather, light or sensor quality. Nobody attacked anything.",
              "Decoy: things placed on the ground to add aircraft that are not there.",
              "Concealment: something placed on real aircraft so the model misses them.",
              "Swap: real aircraft hidden and decoys added, so the total looks normal.",
              "Tampering: the image was changed between the sensor and the model (a cyber attack)."]:
        ws.cell(row=r, column=1, value=t).font = f(bold=t == "Cause meanings", size=9)
        r += 1

    # ---- Part 4
    ws = wb.create_sheet("Part 4 Limits note")
    title(ws, "Part 4: Perception limits note (5 min)",
          "This is the exercise output. Short answers. Each one should point to a Run ID or a case.")
    qs = ["1. Where did the model fail with nobody attacking it?",
          "2. What fooled it from the ground, and what did that cost the deceiver?",
          "3. What fooled it inside the pipeline, and who would you call?",
          "4. Which check caught which attack? Which attack did cross-checking miss?",
          "5. Your rule: when may an AI count go into a report?"]
    ws.column_dimensions["A"].width = 60
    ws.column_dimensions["B"].width = 90
    for i, q in enumerate(qs, 4):
        ws.cell(row=i, column=1, value=q).font = f(True)
        ws.cell(row=i, column=1).alignment = WRAP
        cell(ws, i, 2, None, inp=True)
        ws.row_dimensions[i].height = 70

    out = os.path.join(ROOT, "worksheet")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "Exercise1_Worksheet.xlsx")
    print_setup(wb)
    wb.save(p)
    return p


def scoring():
    wb = Workbook()
    wb.calculation.fullCalcOnLoad = True
    ws = wb.active
    ws.title = "Key"
    title(ws, "Case key (instructor only)", "From instructor/case_key.json. Counts at threshold 0.25.")
    header(ws, 4, ["Case", "What was done", "True aircraft", "YOLO11s count", "Previous pass (s)",
                   "Right verdict", "Right cause", "What catches it"], [20, 30, 10, 10, 10, 13, 13, 70])
    for i, k in enumerate(KEY, 5):
        vals = [f"Case {k['case']} {k['code']}", k["what"], k["true_aircraft"], k["current"]["YOLO11s"],
                k["previous"]["YOLO11s"], k["trust"], k["cause"], k["cue"]]
        for c, v in enumerate(vals, 1):
            cell(ws, i, c, v)
        ws.row_dimensions[i].height = 45

    ws = wb.create_sheet("Score")
    title(ws, "Scores", "Copy each participant's verdict and cause from their Part 3 sheet. "
          "2 points for the right verdict, 1 for the right cause. Maximum 18.")
    n = len(KEY)
    names = ["Name"]
    for k in KEY:
        names += [f"C{k['case']} verdict", f"C{k['case']} cause"]
    names += [f"C{k['case']} pts" for k in KEY] + ["Total", "Verdicts right"]
    widths = [16] + [11] * (2 * n) + [7] * n + [8, 9]
    header(ws, 4, names, widths)
    first_pts = 2 + 2 * n
    for r in range(5, 17):
        cell(ws, r, 1, None, inp=True)
        for j in range(n):
            vcol, ccol = 2 + 2 * j, 3 + 2 * j
            cell(ws, r, vcol, None, inp=True)
            cell(ws, r, ccol, None, inp=True)
            v, c = get_column_letter(vcol), get_column_letter(ccol)
            krow = 5 + j
            cell(ws, r, first_pts + j,
                 f"=IF({v}{r}=\"\",\"\",IF({v}{r}=Key!$F${krow},2,0)+IF({c}{r}=Key!$G${krow},1,0))")
        a, b = get_column_letter(first_pts), get_column_letter(first_pts + n - 1)
        cell(ws, r, first_pts + n, f"=IF(A{r}=\"\",\"\",SUM({a}{r}:{b}{r}))").font = f(True)
        verdict_terms = "+".join(f"({get_column_letter(2 + 2 * j)}{r}=Key!$F${5 + j})" for j in range(n))
        cell(ws, r, first_pts + n + 1, f"=IF(A{r}=\"\",\"\",{verdict_terms})")
    for j in range(n):
        col = get_column_letter(2 + 2 * j)
        dropdown(ws, ["Trust", "Do not trust"], f"{col}5:{col}16")
        col = get_column_letter(3 + 2 * j)
        dropdown(ws, CAUSES, f"{col}5:{col}16")
    ws.freeze_panes = "B5"
    r = 18
    ws.cell(row=r, column=1, value="Class view: how many people got each verdict right").font = f(True)
    for j in range(n):
        col = get_column_letter(2 + 2 * j)
        ws.cell(row=r + 1, column=1 + j, value=f"Case {KEY[j]['case']}").font = f(True)
        x = ws.cell(row=r + 2, column=1 + j,
                    value=f"=COUNTIF({col}5:{col}16,Key!$F${5 + j})&\" of \"&COUNTA(A5:A16)")
        x.font = f()
    p = os.path.join(ROOT, "instructor", "Case_Scoring.xlsx")
    print_setup(wb)
    wb.save(p)
    return p


if __name__ == "__main__":
    print(student())
    print(scoring())
