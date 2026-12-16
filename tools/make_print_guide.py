"""Build the task guide PDFs: colour (TASK_GUIDE.pdf, shipped in the ZIP, plus a copy in print/) and
black and white for printing.

  python tools\\make_print_guide.py

For the black-and-white version it reads docs/guide/guide.html, swaps in the greyscale screenshots (docs/guide/shots_bw, made by
make_guide_shots.py) and print-friendly styles (no dark fills, black text, outlined badges), and
prints print/TASK_GUIDE_print_BW.pdf with Microsoft Edge.
"""
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "docs", "guide", "guide.html")
TMP = os.path.join(ROOT, "docs", "guide", "_guide_print_bw.html")
OUT_DIR = os.path.join(ROOT, "print")
OUT = os.path.join(OUT_DIR, "TASK_GUIDE_print_BW.pdf")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

PRINT_CSS = """
body, h1, h2, h3, p, li, td, th, figcaption, .sub, .small { color: #000 !important; }
h2 { border-bottom: 2px solid #000; }
.box { background: #fff; border: 1px solid #000; border-left: 4px solid #000; }
.warn { background: #fff; border: 2px solid #000; border-left: 6px solid #000; }
th { background: #fff; color: #000; border-top: 2px solid #000; border-bottom: 2px solid #000; }
td { border-bottom: 1px solid #777; }
figure img { border: 1px solid #000; }
.n { background: #fff; color: #000; border: 1.5px solid #000; line-height: 14px; }
.key { background: #fff; border: 1px solid #999; }
.fill { border-bottom: 1px solid #000; }
"""


def edge_pdf(html_path, out):
    url = "file:///" + html_path.replace("\\", "/").replace(" ", "%20")
    prof = os.path.join(os.environ.get("TEMP", OUT_DIR), "edge_print_profile")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={prof}", f"--print-to-pdf={out}", url],
                   check=True, capture_output=True, timeout=120)
    print("wrote", out)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    colour = os.path.join(ROOT, "TASK_GUIDE.pdf")
    edge_pdf(SRC, colour)
    shutil.copyfile(colour, os.path.join(OUT_DIR, "TASK_GUIDE_colour.pdf"))
    s = open(SRC, encoding="utf8").read()
    s = s.replace('src="shots/', 'src="shots_bw/')
    s = s.replace("</style>", PRINT_CSS + "</style>", 1)
    open(TMP, "w", encoding="utf8").write(s)
    edge_pdf(TMP, OUT)
    os.remove(TMP)


if __name__ == "__main__":
    main()
