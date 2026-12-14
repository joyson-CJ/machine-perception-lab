"""Build the two exercise slides (16:9 .pptx) and a PNG preview of each.

  python tools/make_slides.py [preview_dir]      (needs python-pptx and Pillow)

Slide 1 briefs the exercise. Slide 2 is the debrief: what each attack did to
the count, what caught it, and the five rules. Numbers come from
instructor/case_key.json, so rebuilding the cases rebuilds the table.
The preview is drawn from the same layout spec with Arial metrics and warns
when text would overflow its box.
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "slides", "Exercise1_slides.pptx")
PREVIEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "slides", "preview")
KEY = {k["case"]: k for k in json.load(open(os.path.join(ROOT, "instructor", "case_key.json"), encoding="utf8"))}

W, H = 13.333, 7.5
INK, NIGHT, PANEL = "1B232D", "141B23", "25303C"
AMBER, RED, MUTED, SOFT, WHITE, LINE = "FFD600", "E63946", "5A6572", "C5CED8", "FFFFFF", "D7DDE3"
MARGIN = 0.06  # text box inner margin, inches (same in pptx and preview)
LS = 1.17  # line height as a multiple of font size


def R(text, size=14, color=INK, bold=False, italic=False):
    return (text, dict(size=size, color=color, bold=bold, italic=italic))


# ------------------------------------------------------------------ slide 1: the brief
def slide1():
    els = [dict(t="rect", x=0, y=0, w=W, h=H, fill=NIGHT)]
    els.append(dict(t="text", x=0.6, y=0.5, w=7.3, h=0.35,
                    paras=[[R("DAY 1  ·  EXERCISE 1  ·  45 MIN  ·  TEAMS OF 3–4", 12, AMBER, True)]]))
    els.append(dict(t="text", x=0.6, y=0.88, w=7.4, h=0.85, paras=[[R("Can you trust the count?", 40, WHITE, True)]]))
    els.append(dict(t="text", x=0.6, y=1.85, w=7.2, h=1.0, paras=[[R(
        "Every satellite pass over an enemy airfield now arrives with an AI aircraft count, and the count goes "
        "into the commander's update. The other side knows that too.", 16, SOFT)]]))
    els.append(dict(t="rect", x=0.6, y=3.0, w=7.2, h=1.2, fill=PANEL, radius=True))
    els.append(dict(t="text", x=0.82, y=3.12, w=6.8, h=1.1, paras=[
        [R("OBJECTIVE", 11, AMBER, True)],
        [R("Establish what a perception model does and where it fails. Decide, with evidence, when an AI "
           "count can go into a report.", 16, WHITE)]]))
    els.append(dict(t="img", path=os.path.join(ROOT, "slides", "assets", "app_detection.png"),
                    x=8.25, y=0.55, w=4.48, h=4.48 * 1055 / 1875))
    els.append(dict(t="text", x=8.25, y=3.1, w=4.48, h=0.55, paras=[[R(
        "Perception Lab: YOLO11 detectors on synthetic satellite imagery, running offline on your laptop.", 10.5, SOFT)]]))
    steps = [("1", "5 min", "Stand up the sensor", "Load a detector, run it on overhead imagery and read its assessment."),
             ("2", "15 min", "Break it yourself", "Four attacks: bad conditions, decoys, concealment and a tampered image."),
             ("3", "20 min", "The assessment desk", "Six blind cases. Trust the count or not, and what you tell the commander."),
             ("4", "5 min", "Perception limits note", "Five answers, each backed by a Run ID anyone can reproduce.")]
    cw, gap, y0, ch = 2.9, 0.177, 4.65, 1.95
    for i, (n, t, head, desc) in enumerate(steps):
        x = 0.6 + i * (cw + gap)
        els.append(dict(t="rect", x=x, y=y0, w=cw, h=ch, fill=PANEL, radius=True))
        els.append(dict(t="text", x=x + 0.18, y=y0 + 0.12, w=0.6, h=0.55, paras=[[R(n, 28, AMBER, True)]]))
        els.append(dict(t="text", x=x + cw - 1.2, y=y0 + 0.2, w=1.02, h=0.35, align="r",
                        paras=[[R(t, 12, SOFT, True)]]))
        els.append(dict(t="text", x=x + 0.18, y=y0 + 0.72, w=cw - 0.36, h=0.4, paras=[[R(head, 16, WHITE, True)]]))
        els.append(dict(t="text", x=x + 0.18, y=y0 + 1.1, w=cw - 0.36, h=0.78, paras=[[R(desc, 12.5, SOFT)]]))
    els.append(dict(t="text", x=0.6, y=6.82, w=12.1, h=0.4, paras=[[
        R("Output: ", 12, AMBER, True),
        R("a perception limits note and a scored case sheet (worksheet\\Team_Worksheet.xlsx). "
          "Step-by-step instructions: STUDENT_GUIDE.pdf", 12, SOFT)]]))
    notes = ("Brief: one minute on the scenario, one on the objective. Stress the Run ID: every number "
             "they report must be reproducible. Teams of 3 or 4: operator, analyst, recorder.")
    return els, notes


# ------------------------------------------------------------------ slide 2: the debrief
def slide2():
    k = KEY
    s = lambda c: k[c]["current"]["YOLO11s"]  # noqa: E731
    els = [dict(t="rect", x=0, y=0, w=W, h=H, fill=WHITE)]
    els.append(dict(t="text", x=0.6, y=0.38, w=12.1, h=0.7,
                    paras=[[R("What the cases showed, and how to deal with it", 32, INK, True)]]))
    els.append(dict(t="text", x=0.6, y=1.08, w=12.1, h=0.38, paras=[[R(
        "YOLO11s at threshold 0.25. Every number below can be reproduced from its case file.", 13, MUTED)]]))

    def c(main, sub=None, color=INK, bold=False):
        p = [[R(main, 12.5, color, bold)]]
        if sub:
            p.append([R(sub, 10.5, MUTED)])
        return p
    hdr = [c(h, color=WHITE, bold=True) for h in ("Case and attack", "AI said", "Truth", "What caught it", "What missed it")]
    rows = [hdr,
            [c("1  Control", "nothing planted", bold=True), c(f"{s(1)}  HIGH"), c(str(k[1]["true_aircraft"])),
             c("Nothing to catch"), c("—")],
            [c("2  Condition", "coarse sensor, no adversary", bold=True), c(f"{s(2)}  LOW"),
             c(str(k[2]["true_aircraft"])), c("The eye: aircraft plainly visible"), c("Cross-check: all three collapse (0–3)")],
            [c("3  Decoy", "ground deception", bold=True), c(f"{s(3)}  HIGH", color=RED, bold=True),
             c(str(k[3]["true_aircraft"])), c("The eye, previous pass"), c("Cross-check: all three over-count (22–30)")],
            [c("4  Concealment", "ground deception", bold=True), c(f"{s(4)}  MEDIUM"), c(str(k[4]["true_aircraft"])),
             c("The eye: a patch on every aircraft"), c("Cross-check: all three under-count (1–4)")],
            [c("5  Swap", "hide real, add decoy", bold=True), c(f"{s(5)}  HIGH", color=RED, bold=True),
             c(f"{k[5]['true_aircraft']}, but only 1 real one counted"), c("Previous pass: 6 gone, 6 new"),
             c("The total and the confidence")],
            [c("6  Tampering", "pipeline (cyber)", bold=True), c(f"{s(6)}"), c(str(k[6]["true_aircraft"])),
             c(f"Cross-check: models contradict (0 vs {k[6]['current']['YOLO11m']}). Blur 0.2."),
             c("The image looks untouched")]]
    els.append(dict(t="table", x=0.6, y=1.62, colw=[1.95, 1.2, 1.1, 1.8, 1.7],
                    rowh=[0.42] + [0.66] * 6, rows=rows, head=INK, band="F2F4F7"))
    els.append(dict(t="text", x=0.6, y=6.45, w=7.75, h=0.75, paras=[[
        R("The two biggest lies came with HIGH confidence. ", 14, RED, True),
        R("Cross-checking exposed the cyber attack. Against ground deception the models agreed, and agreement proved nothing.", 14, INK)]]))

    x, w = 8.65, 4.08
    els.append(dict(t="text", x=x, y=1.55, w=w, h=0.35, paras=[[R("HOW TO DEAL WITH IT", 12, RED, True)]]))
    rules = [("Cue, not confirmation.", " Require a confidence level and a second, independent source before "
              "it drives a decision."),
             ("Ask what changed and why,", " not just how many."),
             ("Red-team your own AI", " before you trust it. Make vendors show results against adversarial attacks."),
             ("Protect the imagery chain.", " The invisible-noise attack is a cyber problem, not an AI one."),
             ("Assume both sides deceive machines.", " A suspiciously clean picture deserves more scrutiny, not less.")]
    y, ch, gap = 1.95, 0.98, 0.1
    for i, (lead, rest) in enumerate(rules, 1):
        yy = y + (i - 1) * (ch + gap)
        els.append(dict(t="rect", x=x, y=yy, w=w, h=ch, fill=INK, radius=True))
        els.append(dict(t="text", x=x + 0.1, y=yy + 0.12, w=0.42, h=0.6, paras=[[R(str(i), 26, AMBER, True)]]))
        els.append(dict(t="text", x=x + 0.5, y=yy + 0.08, w=w - 0.58, h=ch - 0.14, valign="m",
                        paras=[[R(lead, 12.5, AMBER, True), R(rest, 12.5, WHITE)]]))
    notes = ("Debrief. Reveal the class scores per case first (instructor/Case_Scoring.xlsx, Class view). "
             "Then walk the table: the condition case is not an attack but fails the same way; decoys transfer "
             "to every model so cross-checking cannot catch them; the swap keeps the total and the confidence "
             "normal; only tampering makes the models contradict each other. End on the five rules.")
    return els, notes


# ------------------------------------------------------------------ pptx writer
def rgb(h):
    return RGBColor.from_string(h)


def fill_tf(tf, paras, align="l", valign="t"):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(MARGIN)
    tf.margin_top = tf.margin_bottom = Inches(MARGIN / 2)
    tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE}[valign]
    for i, runs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"l": PP_ALIGN.LEFT, "r": PP_ALIGN.RIGHT, "c": PP_ALIGN.CENTER}[align]
        p.line_spacing = LS / 1.2 if LS != 1.2 else None
        for text, o in runs:
            r = p.add_run()
            r.text = text
            r.font.name = "Arial"
            r.font.size = Pt(o["size"])
            r.font.bold = o["bold"]
            r.font.italic = o["italic"]
            r.font.color.rgb = rgb(o["color"])


def build_pptx(slides):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for els, notes in slides:
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        for i, e in enumerate(els):
            if e["t"] == "rect":
                shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if e.get("radius") else MSO_SHAPE.RECTANGLE,
                                          Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                if e.get("radius"):
                    shp.adjustments[0] = 0.08
                shp.fill.solid()
                shp.fill.fore_color.rgb = rgb(e["fill"])
                shp.line.fill.background()
                shp.shadow.inherit = False
                shp.name = f"panel {i}"
            elif e["t"] == "text":
                tb = sl.shapes.add_textbox(Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
                fill_tf(tb.text_frame, e["paras"], e.get("align", "l"), e.get("valign", "t"))
            elif e["t"] == "img":
                sl.shapes.add_picture(e["path"], Inches(e["x"]), Inches(e["y"]), Inches(e["w"]), Inches(e["h"]))
            elif e["t"] == "table":
                rows, cols = len(e["rows"]), len(e["colw"])
                gt = sl.shapes.add_table(rows, cols, Inches(e["x"]), Inches(e["y"]),
                                         Inches(sum(e["colw"])), Inches(sum(e["rowh"])))
                t = gt.table
                t.first_row = True
                t.horz_banding = False
                for j, cw in enumerate(e["colw"]):
                    t.columns[j].width = Inches(cw)
                for r_, rh in enumerate(e["rowh"]):
                    t.rows[r_].height = Inches(rh)
                    for j in range(cols):
                        cell = t.cell(r_, j)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = rgb(e["head"] if r_ == 0 else (e["band"] if r_ % 2 == 0 else WHITE))
                        fill_tf(cell.text_frame, e["rows"][r_][j], valign="m")
                        cell.margin_left = cell.margin_right = Inches(0.08)
                        cell.margin_top = cell.margin_bottom = Inches(0.03)
        sl.notes_slide.notes_text_frame.text = notes
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)


# ------------------------------------------------------------------ preview
DPI = 150
FONTS = {}


def font(size, bold):
    key = (size, bold)
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", int(round(size * DPI / 72)))
    return FONTS[key]


def layout(paras, width_px):
    """Wrap runs into lines. Returns list of (line_runs, line_height_px)."""
    lines = []
    for runs in paras:
        words = []
        for text, o in runs:
            parts = text.split(" ")
            for k, wd in enumerate(parts):
                words.append((wd + (" " if k < len(parts) - 1 else ""), o))
        cur, cur_w, lh = [], 0, 0
        for wd, o in words:
            f = font(o["size"], o["bold"])
            ww = f.getlength(wd)
            if cur and cur_w + f.getlength(wd.rstrip()) > width_px:
                lines.append((cur, lh))
                cur, cur_w, lh = [], 0, 0
            cur.append((wd, o))
            cur_w += ww
            lh = max(lh, o["size"] * LS * DPI / 72)
        if cur:
            lines.append((cur, lh))
    return lines


def draw_text(d, paras, x, y, w, h, align="l", valign="t", mx=MARGIN, my=MARGIN / 2, label=""):
    px = lambda v: v * DPI  # noqa: E731
    inner_w = px(w - 2 * mx)
    lines = layout(paras, inner_w)
    total = sum(lh for _, lh in lines)
    avail = px(h - 2 * my)
    warn = []
    if total > avail + 1:
        warn.append(f"OVERFLOW {label}: needs {total / DPI:.2f}in, box {h - 2 * my:.2f}in")
    cy = px(y + my) + (max(0, avail - total) / 2 if valign == "m" else 0)
    for runs, lh in lines:
        lw = sum(font(o["size"], o["bold"]).getlength(t) for t, o in runs)
        cx = px(x + mx) + (inner_w - lw if align == "r" else 0)
        for t, o in runs:
            f = font(o["size"], o["bold"])
            d.text((cx, cy + lh * 0.08), t, font=f, fill="#" + o["color"])
            cx += f.getlength(t)
        cy += lh
    return warn, total / DPI


def preview(slides):
    os.makedirs(PREVIEW, exist_ok=True)
    warns = []
    for n, (els, _) in enumerate(slides, 1):
        im = Image.new("RGB", (int(W * DPI), int(H * DPI)), "white")
        d = ImageDraw.Draw(im)
        for i, e in enumerate(els):
            if e["t"] == "rect":
                box = [e["x"] * DPI, e["y"] * DPI, (e["x"] + e["w"]) * DPI, (e["y"] + e["h"]) * DPI]
                if e.get("radius"):
                    d.rounded_rectangle(box, radius=0.08 * min(e["w"], e["h"]) * DPI, fill="#" + e["fill"])
                else:
                    d.rectangle(box, fill="#" + e["fill"])
            elif e["t"] == "text":
                warns += draw_text(d, e["paras"], e["x"], e["y"], e["w"], e["h"], e.get("align", "l"),
                                   e.get("valign", "t"), label=f"slide {n} el {i}")[0]
                if e["x"] + e["w"] > W - 0.5 + 1e-6 or e["y"] + e["h"] > H - 0.2:
                    warns.append(f"EDGE slide {n} el {i}")
            elif e["t"] == "img":
                pic = Image.open(e["path"]).convert("RGB").resize((int(e["w"] * DPI), int(e["h"] * DPI)))
                im.paste(pic, (int(e["x"] * DPI), int(e["y"] * DPI)))
            elif e["t"] == "table":
                y = e["y"]
                for r_, rh in enumerate(e["rowh"]):
                    x = e["x"]
                    need = rh
                    for j, cw in enumerate(e["colw"]):
                        lines = layout(e["rows"][r_][j], (cw - 0.16) * DPI)
                        need = max(need, sum(lh for _, lh in lines) / DPI + 0.06)
                    if need > rh + 0.01:
                        warns.append(f"TABLE ROW GROWS slide {n} row {r_}: {rh:.2f} -> {need:.2f}in")
                    for j, cw in enumerate(e["colw"]):
                        fillc = e["head"] if r_ == 0 else (e["band"] if r_ % 2 == 0 else WHITE)
                        d.rectangle([x * DPI, y * DPI, (x + cw) * DPI, (y + need) * DPI], fill="#" + fillc,
                                    outline="#" + LINE)
                        draw_text(d, e["rows"][r_][j], x, y, cw, need, valign="m", mx=0.08, my=0.03)
                        x += cw
                    y += need
                if y > H - 0.3:
                    warns.append(f"TABLE BOTTOM slide {n} at {y:.2f}in")
        im.save(os.path.join(PREVIEW, f"slide{n}.png"))
    return warns


if __name__ == "__main__":
    S = [slide1(), slide2()]
    build_pptx(S)
    for w_ in preview(S):
        print(w_)
    print("wrote", OUT)
