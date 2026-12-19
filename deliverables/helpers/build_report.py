"""Render deliverables/helpers/report/report.html to deliverables/report.pdf.

Edge/Chrome headless printing is blocked on this machine, so we use xhtml2pdf (pure Python).
It supports a smaller CSS subset than a browser, so this script swaps in simpler CSS for PDF output.
Run with the tooling env:  c:/Ms.c/NN/venv_docs/Scripts/python.exe deliverables/helpers/build_report.py
"""
import re
from pathlib import Path

from xhtml2pdf import pisa

HERE = Path(__file__).parent
SRC = HERE / "report" / "report.html"
OUT = HERE.parent / "report.pdf"   # deliverable, one level up
F = "C:/Windows/Fonts/"

CSS = f"""
@font-face {{ font-family: Body; src: url({F}arial.ttf); }}
@font-face {{ font-family: Body; font-weight: bold; src: url({F}arialbd.ttf); }}
@font-face {{ font-family: Body; font-style: italic; src: url({F}ariali.ttf); }}
@font-face {{ font-family: Body; font-weight: bold; font-style: italic; src: url({F}arialbi.ttf); }}
@font-face {{ font-family: Mono; src: url({F}consola.ttf); }}
@font-face {{ font-family: Mono; font-weight: bold; src: url({F}consolab.ttf); }}
@page {{ size: a4; margin: 2.0cm 1.9cm 2.0cm 1.9cm;
  @frame footer {{ -pdf-frame-content: footer; bottom: 0.8cm; margin-left: 1.9cm; margin-right: 1.9cm; height: 0.6cm; }} }}
body {{ font-family: Body; font-size: 9.6pt; line-height: 1.38; color: #14161B; }}
h1 {{ font-size: 22pt; margin: 0 0 4pt 0; line-height: 1.15; }}
h2 {{ font-size: 14pt; margin: 14pt 0 5pt 0; padding-bottom: 2pt; border-bottom: 1.5pt solid #1F4BB8; -pdf-keep-with-next: true; }}
h3 {{ font-size: 11pt; margin: 9pt 0 3pt 0; color: #1F4BB8; -pdf-keep-with-next: true; }}
p {{ margin: 4pt 0; text-align: justify; }}
.kicker {{ font-family: Mono; font-weight: bold; font-size: 9pt; color: #C2410C; }}
.authors {{ margin: 6pt 0 0 0; }}
.abstract {{ background-color: #E9EFF8; padding: 8pt 11pt; margin: 10pt 0; border-left: 3pt solid #1F4BB8; }}
table {{ width: 100%; margin: 6pt 0; font-size: 8.2pt; -pdf-keep-in-frame-mode: shrink; }}
th {{ background-color: #14161B; color: #FFFFFD; text-align: left; padding: 3pt 5pt; font-weight: bold; }}
td {{ padding: 3pt 5pt; border-bottom: 0.5pt solid #C9CDD5; vertical-align: top; }}
tr.hl td {{ background-color: #E9EFF8; font-weight: bold; }}
tr.ref td {{ color: #5B616D; font-style: italic; }}
.n {{ text-align: right; }}
figure {{ margin: 8pt 0; text-align: center; }}
img {{ width: 16.9cm; }}
figcaption {{ font-size: 8.2pt; color: #5B616D; text-align: left; }}
code {{ font-family: Mono; font-size: 8.6pt; background-color: #F1F1EC; }}
pre {{ font-family: Mono; font-size: 8pt; background-color: #F1F1EC; padding: 6pt; border-left: 3pt solid #C9CDD5; }}
.note {{ background-color: #FFF4E5; border-left: 3pt solid #C2410C; padding: 5pt 9pt; margin: 6pt 0; }}
.pending {{ background-color: #FFF4E5; border: 1pt dashed #C2410C; padding: 7pt 10pt; margin: 8pt 0; }}
ul, ol {{ margin: 3pt 0 3pt 14pt; padding: 0; }}
li {{ margin: 2pt 0; }}
.small {{ font-size: 8.3pt; color: #5B616D; }}
"""

import shutil
FIG = HERE / "report" / "figures"          # xhtml2pdf only reads images inside this folder tree
FIG.mkdir(exist_ok=True)
for png in (HERE.parent.parent / "figures").glob("*.png"):
    shutil.copy(png, FIG / png.name)

html = SRC.read_text(encoding="utf-8")
html = html.replace("../../figures/", "figures/")
html = re.sub(r"<style>.*?</style>", "<style>" + CSS + "</style>", html, flags=re.S)
html = html.replace("<figure>", "<div class='fig'>").replace("</figure>", "</div>")
html = html.replace("<figcaption>", "<p class='cap small'>").replace("</figcaption>", "</p>")
html = html.replace("<body>", "<body><div id='footer' style='text-align:center; font-size:8pt; color:#5B616D;'>Team 14 · Draft · page <pdf:pagenumber/></div>")


def link_callback(uri, rel):
    p = (SRC.parent / uri).resolve() if not Path(uri).is_absolute() else Path(uri)
    return str(p)


with open(OUT, "wb") as f:
    res = pisa.CreatePDF(html, dest=f, link_callback=link_callback, encoding="utf-8")
print("errors:", res.err, "->", OUT)
