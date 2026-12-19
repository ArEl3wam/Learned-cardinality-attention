"""Build deliverables/Attention_Cardinality_Estimation_Team14.pptx in the style of the reference deck.

Setup: pip install -r deliverables/helpers/requirements.txt. Put the reference deck (theme source, not committed)
at deliverables/helpers/Gemini_-_A_Technical_History_Team14.pptx.

Run with the tooling env (python-pptx + pillow):
    c:/Ms.c/NN/venv_docs/Scripts/python.exe deliverables/helpers/build_deck.py

The theme/master is taken from deliverables/helpers/Gemini_-_A_Technical_History_Team14.pptx; its slides are removed.
No PowerPoint renderer is available here, so every text box is measured with Pillow against its box
and any predicted overflow is printed as a warning.
"""
from pathlib import Path

from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).parent
REF = HERE / "Gemini_-_A_Technical_History_Team14.pptx"
OUT = HERE.parent / "Attention_Cardinality_Estimation_Team14.pptx"   # deliverable, one level up
FIG = HERE.parent.parent / "figures"

# ---- palette from the reference deck ----
DARK, BG, CONCEPT = "14161B", "F6F6F2", "E9EFF8"
CARD, BORDER = "FFFFFD", "C9CDD5"
INK, MUTED = "2A2E37", "5B616D"
BLUE, ORANGE, LBLUE, PALE, GREYD = "1F4BB8", "C2410C", "9DB8F5", "D7E2F6", "A9AFBA"
GREEN = "1B7F4B"
SANS, MONO = "Arial", "Courier New"
FONTS = {  # for overflow measurement
    (SANS, False): "C:/Windows/Fonts/arial.ttf", (SANS, True): "C:/Windows/Fonts/arialbd.ttf",
    (MONO, False): "C:/Windows/Fonts/cour.ttf", (MONO, True): "C:/Windows/Fonts/courbd.ttf",
}
_font_cache, WARNINGS = {}, []


def rgb(h):
    return RGBColor.from_string(h)


def _font(name, bold, size):
    k = (name, bold, size)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(FONTS[(name, bold)], int(size * 10))  # 10x for precision
    return _font_cache[k]


def _lines_needed(text, name, bold, size, width_in):
    f, width = _font(name, bold, size), width_in * 72 * 10
    total = 0
    for para in text.split("\n"):
        cur, n = "", 1
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if f.getlength(t) <= width or not cur:
                cur = t
            else:
                n, cur = n + 1, w
        total += n
    return total


# ---------------------------------------------------------------- primitives
prs = Presentation(str(REF))
for sid in list(prs.slides._sldIdLst):               # drop the reference slides, keep the theme/master
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
LAYOUT = prs.slide_layouts[0]
CUR = {"n": 0, "sec": "Opening"}
SECTIONS = []        # (section name, slide) in slide order


def new_slide(bg=BG):
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(bg)
    CUR["n"] += 1
    SECTIONS.append((CUR["sec"], s))
    return s


def tb(s, x, y, w, h, text, size=14, color=INK, bold=False, font=SANS, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, line=1.12):
    """Text box. `text` may be a str or a list of (str, {overrides}) paragraphs."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [(text, {})] if isinstance(text, str) else text
    need = 0.0
    for i, (t, o) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        p.line_spacing = line
        if o.get("space"):
            p.space_before = Pt(o["space"])
        r = p.add_run()
        r.text = t
        f = r.font
        f.name, f.size = o.get("font", font), Pt(o.get("size", size))
        f.bold, f.color.rgb = o.get("bold", bold), rgb(o.get("color", color))
        n = _lines_needed(t, o.get("font", font), o.get("bold", bold), o.get("size", size), w)
        need += n * o.get("size", size) * line * 1.2 + o.get("space", 0)
    if need / 72 > h + 0.04:
        WARNINGS.append(f"slide {CUR['n']}: text may overflow ({need / 72:.2f}in > {h:.2f}in): {paras[0][0][:50]!r}")
    return box


def rect(s, x, y, w, h, fill=CARD, line=BORDER, shape=MSO_SHAPE.RECTANGLE, lw=1.0):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.shadow.inherit = False
    if fill:
        r.fill.solid()
        r.fill.fore_color.rgb = rgb(fill)
    else:
        r.fill.background()
    if line:
        r.line.color.rgb = rgb(line)
        r.line.width = Pt(lw)
    else:
        r.line.fill.background()
    return r


def kicker(s, text, dark=False):
    tb(s, 0.9, 0.4, 11.0, 0.3, text, size=12, color=MUTED if not dark else GREYD, font=MONO, bold=False)


def title(s, text):
    tb(s, 0.9, 0.95, 11.6, 0.6, text, size=28, color=DARK, bold=True)


def card(s, x, y, w, h, head, body, hcolor=BLUE, fill=CARD, line=BORDER, bsize=13, hsize=12, bcolor=INK):
    rect(s, x, y, w, h, fill, line)
    tb(s, x + 0.2, y + 0.17, w - 0.4, 0.3, head, size=hsize, color=hcolor, bold=True, font=MONO)
    tb(s, x + 0.2, y + 0.55, w - 0.4, h - 0.7, body, size=bsize, color=bcolor)


def pill(s, x, y, w, h, text, fill=DARK, color=CARD, size=12, font=MONO, bold=True, line=None):
    r = rect(s, x, y, w, h, fill, line)
    tf = r.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name, run.font.size, run.font.bold = font, Pt(size), bold
    run.font.color.rgb = rgb(color)
    if _lines_needed(text, font, bold, size, w - 0.1) * size * 1.25 / 72 > h + 0.03:
        WARNINGS.append(f"slide {CUR['n']}: pill text may overflow: {text[:40]!r}")
    return r


def arrow(s, x, y, w=0.35, h=0.28, color=MUTED):
    a = rect(s, x, y, w, h, color, None, MSO_SHAPE.RIGHT_ARROW)
    return a


def table(s, x, y, w, col_w, rows, size=12, hl=(), row_h=0.4, head_fill=DARK, num_cols=(), mono_cols=()):
    nr, nc = len(rows), len(rows[0])
    shape = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = shape.table
    t.first_row, t.horz_banding = False, False
    tot = sum(col_w)
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(w * cw / tot)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            head = i == 0
            c.fill.fore_color.rgb = rgb(head_fill if head else (PALE if i in hl else CARD))
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if (j in num_cols and not head) else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = MONO if (head or j in mono_cols) else SANS
            r.font.size = Pt(size - 1 if head else size)
            r.font.bold = head or i in hl
            r.font.color.rgb = rgb(CARD if head else (BLUE if i in hl else INK))
            cw_in = w * col_w[j] / tot - 0.16
            ln = _lines_needed(str(val), r.font.name, r.font.bold, size, cw_in)
            if ln * size * 1.25 / 72 + 0.08 > row_h + 0.02:
                WARNINGS.append(f"slide {CUR['n']}: table cell wraps beyond row height: {str(val)[:40]!r}")
    return shape


def picture(s, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(str(FIG / name), Inches(x), Inches(y), **kw)


SCRIPT = []


def notes(s, text):
    """Placeholder: final speaker notes are applied from NOTES at the end of the build."""


def ensure_notes_master():
    """The reference deck's notes master is empty (no slide image / notes body), so python-pptx cannot create
    notes text. Add the two standard placeholders to the master; notes slides then clone them."""
    from lxml import etree
    nm = prs.notes_master
    tree = nm._element.find(".//{http://schemas.openxmlformats.org/presentationml/2006/main}spTree")
    if len(tree.findall("{http://schemas.openxmlformats.org/presentationml/2006/main}sp")):
        return
    xml = lambda t: etree.fromstring(t)
    ns = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
          'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
    tree.append(xml(f'''<p:sp {ns}><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/></p:cNvSpPr>
      <p:nvPr><p:ph type="sldImg" idx="2"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="1143000"/><a:ext cx="5486400" cy="3086100"/></a:xfrm>
      <a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln w="12700"><a:solidFill><a:prstClr val="black"/></a:solidFill></a:ln></p:spPr></p:sp>'''))
    tree.append(xml(f'''<p:sp {ns}><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>
      <p:nvPr><p:ph type="body" sz="quarter" idx="3"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="685800" y="4400550"/><a:ext cx="5486400" cy="3600450"/></a:xfrm>
      <a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr><p:txBody><a:bodyPr vert="horz" lIns="91440" tIns="45720" rIns="91440" bIns="45720" rtlCol="0"/>
      <a:lstStyle/><a:p><a:pPr lvl="0"/><a:r><a:rPr lang="en-US"/><a:t>Click to edit Master text styles</a:t></a:r></a:p></p:txBody></p:sp>'''))


ensure_notes_master()


# ================================================================== SLIDES
# ---- 1. title ----
s = new_slide(DARK)
tb(s, 0.9, 1.5, 11.4, 1.7, "Attention-Based Set Pooling for Learned Cardinality Estimation", size=40, color=CARD, bold=True)
tb(s, 0.9, 3.4, 10.5, 0.8, "Can letting the tables, joins and predicates of a query talk to each other fix MSCN's tail errors?",
   size=17, color=GREYD)
tb(s, 0.9, 4.9, 4.5, 1.2, [("PRESENTED BY:", {}), ("Ahmed Reda Elawam", {}), ("Omar Adel Saber", {})],
   size=11, color=LBLUE, bold=True, font=MONO)
tb(s, 6.2, 4.9, 5.5, 1.2, [("PRESENTED TO:", {}), ("Professor Dr. Ahmed Hamdy", {}), ("Team #14", {})],
   size=11, color=LBLUE, bold=True, font=MONO)
notes(s, "[0:00-0:20] Introduce the team and the one-sentence question: can attention fix the tail errors of MSCN, "
         "the standard learned cardinality estimator?")

# ---- 1b. agenda ----
s = new_slide()
kicker(s, "AGENDA")
title(s, "What We Will Cover")
items = [("01", "The Problem", "why cardinality estimates decide query speed; q-error", "1 min"),
         ("02", "Baseline: MSCN", "how it works and where mean pooling falls short", "2 min"),
         ("03", "Our Proposal", "attention across tables, joins and predicates; setup; design choices", "2 min"),
         ("04", "Results", "unseen joins, scarce data, failures, uncertainty", "3 min"),
         ("05", "End-to-End Demo", "native PostgreSQL vs our estimates: runtime on JOB-light", "1 min"),
         ("06", "Summary", "what worked, what did not, next steps", "1 min")]
for i, (num, name, desc, t) in enumerate(items):
    col, row = i % 2, i // 2
    x, y = 0.9 + col * 5.85, 1.85 + row * 1.6
    rect(s, x, y, 5.65, 1.4, CARD if i != 3 else PALE, BORDER if i != 3 else PALE)
    tb(s, x + 0.2, y + 0.2, 0.9, 0.6, num, size=30, color=ORANGE if i == 3 else BLUE, bold=True, font=MONO)
    tb(s, x + 1.2, y + 0.2, 3.3, 0.35, name, size=17, color=DARK, bold=True)
    tb(s, x + 1.2, y + 0.62, 3.3, 0.7, desc, size=11, color=INK)
    tb(s, x + 4.55, y + 0.22, 0.95, 0.3, t, size=11, color=MUTED, font=MONO, align=PP_ALIGN.RIGHT)
notes(s, "[0:20-0:40] Six parts, about 10 minutes. Results get the most time; the end-to-end demo is optional if we run short.")

CUR["sec"] = "The Problem"
# ---- 2. problem ----
s = new_slide()
kicker(s, "01 · THE PROBLEM")
title(s, "Why Cardinality Estimates Decide Query Speed")
card(s, 0.9, 1.85, 5.7, 2.25, "THE OPTIMIZER'S GUESS",
     "To choose a join order, the optimizer must guess how many rows every intermediate result will have. "
     "A wrong guess can turn a 1-second plan into a 1-hour plan. Classic estimators (PostgreSQL) assume columns "
     "and tables are independent; on correlated data the error grows with every join.", ORANGE, bsize=13)
card(s, 6.8, 1.85, 5.6, 2.25, "THE METRIC: Q-ERROR",
     [("max(pred / true, true / pred)", {"font": MONO, "bold": True, "size": 14}),
      ("1.0 is perfect. Symmetric: 10× too high = 10× too low. We report the tail (95th/99th percentile), "
       "because a few huge errors cause the bad plans.", {"space": 8})], BLUE)
for i, (big, small, col) in enumerate([
        ("1.3", "guess 150,000 vs true 191,935\nplan is fine", GREEN),
        ("4,265", "guess 45 vs true 191,935\nthe optimizer thinks the result is tiny", ORANGE),
        ("1,104", "PostgreSQL's published 95th-percentile\nq-error on JOB-light", BLUE)]):
    x = 0.9 + i * 3.9
    rect(s, x, 4.35, 3.7, 2.2)
    tb(s, x + 0.2, 4.5, 3.3, 0.9, big, size=40, color=col, bold=True)
    tb(s, x + 0.2, 5.5, 3.3, 0.9, small, size=12, color=INK)
tb(s, 0.9, 6.75, 11.5, 0.3, "Guess values in the first two cards are illustrative; the true value is a real JOB-light query.",
   size=10, color=MUTED, font=MONO)
notes(s, "[0:20-1:20] The optimizer needs row counts to choose join orders. Define q-error. Show the two illustrative guesses: "
         "the same true answer, a 1.3x error is harmless, a 4,000x error is a disaster. This is why we care about the tail, not the mean.")

CUR["sec"] = "Baseline: MSCN"
# ---- 3. MSCN ----
s = new_slide()
kicker(s, "02 · BASELINE › MSCN (KIPF ET AL., CIDR 2019)")
title(s, "Current Behaviour: MSCN Reads a Query as Three Sets")
ys = [1.95, 3.05, 4.15]
for y, (lab, ex) in zip(ys, [("TABLES", "t, mc, mi + 1,000-bit sample bitmap"), ("JOINS", "t.id = mc.movie_id"),
                             ("PREDICATES", "production_year > 2004")]):
    rect(s, 0.9, y, 2.7, 0.9)
    tb(s, 1.05, y + 0.1, 2.4, 0.25, lab, size=11, color=BLUE, bold=True, font=MONO)
    tb(s, 1.05, y + 0.38, 2.45, 0.5, ex, size=11, color=INK)
    arrow(s, 3.7, y + 0.31, 0.3)
    pill(s, 4.1, y + 0.2, 1.2, 0.5, "MLP\n(per element)", size=10, bold=False, fill=PALE, color=BLUE)
    arrow(s, 5.4, y + 0.31, 0.3)
    pill(s, 5.8, y + 0.2, 1.3, 0.5, "MEAN\npooling", size=11, fill=ORANGE)
    arrow(s, 7.2, y + 0.31, 0.3)
pill(s, 7.6, 1.95, 1.2, 3.1, "CONCAT", size=12)
arrow(s, 8.9, 3.35, 0.3)
pill(s, 9.3, 2.85, 1.3, 1.0, "MLP +\nsigmoid", size=11, fill=PALE, color=BLUE)
arrow(s, 10.7, 3.2, 0.3)
rect(s, 11.1, 2.75, 1.35, 1.2, CARD, BORDER)
tb(s, 11.18, 2.9, 1.2, 0.9, "log-card-\ninality", size=11, color=DARK, bold=True, align=PP_ALIGN.CENTER)
card(s, 0.9, 5.35, 5.7, 1.35, "WHAT IT GETS RIGHT",
     "Learns correlations from examples. 658k parameters; sample bitmaps give a free selectivity signal.", BLUE, bsize=12)
card(s, 6.8, 5.35, 5.6, 1.35, "WHAT IT CANNOT DO",
     "Each element is embedded alone, then averaged. A predicate never sees the join that connects it.", ORANGE, bsize=12)
notes(s, "[1:20-2:20] Walk the diagram left to right: three sets, a shared MLP per element, mean pooling per set, concatenation, "
         "an output MLP. Sample bitmaps tell the model which sample rows pass a table's predicates. Stress the last box: no element ever sees another.")

# ---- 4. concept: mean pooling gap ----
s = new_slide(CONCEPT)
kicker(s, "02 · BASELINE › THE GAP › CONCEPT")
title(s, "Concept: Mean Pooling Gives Every Element the Same Weight")
tb(s, 0.9, 1.85, 5.6, 0.3, "ILLUSTRATIVE NUMBERS (2-D VECTORS)", size=12, color=ORANGE, bold=True, font=MONO)
table(s, 0.9, 2.25, 5.7, [2.1, 1.6, 1.4, 1.4],
      [["Predicate", "Vector", "Mean", "Attention"],
       ["A  year > 2004", "[0.8, 0.2]", "1/3", "0.63"],
       ["B  company = 22956", "[0.1, 0.9]", "1/3", "0.14"],
       ["C  info_type < 4", "[0.5, 0.5]", "1/3", "0.23"],
       ["Pooled result", "", "[0.47, 0.53]", "[0.63, 0.37]"]], size=12, hl=(4,), row_h=0.46,
      num_cols=(2, 3), mono_cols=(1,))
tb(s, 0.9, 4.8, 5.7, 1.5,
   "Mean pooling cannot say \"B matters most for this query\". With attention the weights are learned and depend on the other elements.",
   size=13, color=INK)
card(s, 7.0, 1.85, 5.4, 1.45, "PROBLEM 1: NO INTERACTION",
     "Whether company = 22956 is selective depends on the join to movie_companies. Averaging separate meanings loses that.",
     ORANGE, bsize=12)
card(s, 7.0, 3.5, 5.4, 1.45, "PROBLEM 2: JOIN COUNT IS INVISIBLE",
     "The average of 4 similar join vectors looks like the average of 2. Nothing grows with the number of joins.",
     ORANGE, bsize=12)
card(s, 7.0, 5.15, 5.4, 1.15, "WHY IT MATTERS HERE",
     "Training has 0–2 joins; real queries have 3–4.", BLUE, bsize=12)
notes(s, "[2:20-3:20] Use the table: three predicates, made-up 2-D vectors. Mean pooling gives [0.47, 0.53] no matter what. "
         "Attention can weight them, e.g. [0.63, 0.37]. Numbers are illustrative only. Second problem: the number of joins "
         "is invisible after averaging, and the test queries have more joins than training.")

CUR["sec"] = "Our Proposal"
# ---- 5. proposal ----
s = new_slide()
kicker(s, "03 · OUR PROPOSAL")
title(s, "Let Every Table, Join and Predicate Attend to the Others")
steps = [("1  EMBED", "same per-element MLPs as MSCN"), ("2  TYPE TAG", "learned embedding: table / predicate / join"),
         ("3  ATTEND", "one Pre-LN Transformer layer over ALL tokens"), ("4  POOL", "split back to 3 sets, mean pool"),
         ("5  PREDICT", "same output head as MSCN")]
for i, (h, b) in enumerate(steps):
    x = 0.9 + i * 2.35
    rect(s, x, 1.95, 2.15, 1.75, CARD if i != 2 else PALE, BORDER if i != 2 else PALE)
    tb(s, x + 0.15, 2.1, 1.9, 0.3, h, size=12, color=ORANGE if i == 2 else BLUE, bold=True, font=MONO)
    tb(s, x + 0.15, 2.5, 1.9, 1.1, b, size=12, color=INK)
    if i < 4:
        arrow(s, x + 2.17, 2.7, 0.16, 0.25)
tb(s, 0.9, 3.95, 11.5, 0.3, "VARIANTS WE TESTED (BASELINES: MSCN, AND MSCN WIDENED TO 1.19M PARAMS)", size=12, color=ORANGE, bold=True, font=MONO)
variants = [("attn-stable", "main model, 1.19M params"), ("attn-pool", "learned pooling (PMA), 1.98M"),
            ("attn-predonly", "attention among predicates only"), ("attn-L2 / L4", "2 and 4 layers"),
            ("attn-unbounded / tail", "no sigmoid / tail loss")]
for i, (n, d) in enumerate(variants):
    x = 0.9 + i * 2.35
    rect(s, x, 4.3, 2.15, 1.05)
    tb(s, x + 0.12, 4.4, 1.95, 0.3, n, size=11, color=BLUE, bold=True, font=MONO)
    tb(s, x + 0.12, 4.78, 1.95, 0.55, d, size=11, color=INK)
tb(s, 0.9, 5.65, 11.5, 0.3, "RESEARCH QUESTIONS", size=12, color=ORANGE, bold=True, font=MONO)
tb(s, 0.9, 5.98, 11.5, 0.9,
   [("RQ1  Does attention reduce the tail q-error versus mean pooling?", {}),
    ("RQ2  Are gains largest on 3–4-join queries never seen in training?", {"space": 3}),
    ("RQ3  Can MC-dropout uncertainty flag the queries it gets most wrong?", {"space": 3})], size=13, color=INK)
notes(s, "[3:20-4:20] The change is one layer. Tokens from all three sets go into one sequence with a type embedding, so a "
         "predicate can condition on its joins. Be precise: the main model keeps mean pooling AFTER attention; the literal "
         "learned-pooling variant is attn-pool. We also test predicates-only attention, depth, loss and output ceiling. Then the 3 RQs.")

# ---- 6. setup ----
s = new_slide()
kicker(s, "03 · OUR PROPOSAL › EXPERIMENTAL SETUP")
title(s, "A Controlled Comparison on IMDb")
table(s, 0.9, 1.9, 7.0, [1.7, 2.3, 1.0, 2.6],
      [["Set", "Queries", "Joins", "Role"],
       ["Training", "100,000 (90k/10k val)", "0–2", "train + select"],
       ["synthetic", "5,000", "0–2", "in-distribution"],
       ["scale", "500", "0–4", "3–4 joins unseen"],
       ["JOB-light", "70", "1–4", "realistic queries"]], size=12, row_h=0.5, mono_cols=(0,))
tb(s, 0.9, 4.6, 7.0, 0.9, "IMDb, six tables, true cardinalities and 1,000-row sample bitmaps from Kipf et al. "
   "Metric: q-error median / p95 / p99.", size=13, color=INK)
card(s, 8.2, 1.9, 4.2, 4.5, "WHAT MAKES IT FAIR",
     [("Capacity matched: mscn-matched has 1.19M params, same as attn-stable.", {}),
      ("Same stable recipe for both: clipping, warm-up + cosine LR, best-val checkpoint.", {"space": 8}),
      ("25 experiments × 3 seeds = 75 runs, mean ± std.", {"space": 8}),
      ("Ablations: depth, scope, pooling, loss, data size, bitmaps.", {"space": 8})], BLUE, bsize=13)
notes(s, "[4:20-5:00] Same data and workloads as the original MSCN paper. The key design point is fairness: a bigger Transformer could win "
         "just on capacity, so we compare against an MSCN widened to the same parameter count, with the same training recipe.")

# ---- 7. design choices ----
s = new_slide()
kicker(s, "03 · OUR PROPOSAL › DESIGN DECISIONS")
title(s, "Why We Chose This Over That")
table(s, 0.9, 1.85, 11.5, [2.7, 2.6, 6.2],
      [["Chosen", "Over", "Evidence"],
       ["Attention across all 3 sets", "predicates only", "4-join scale p95: 760 vs 1,174"],
       ["Mean pooling after attention", "learned pooling (PMA)", "PMA: +67% params, no gain on synthetic or scale"],
       ["1 encoder layer", "2 or 4 layers", "2 layers on par; 4 layers overfit (4-join p95 1,063)"],
       ["Matched-capacity baseline", "658k MSCN only", "removes \"it just has more parameters\""],
       ["Stable training for both", "paper's plain loop", "attn synthetic p95 10.35 → 7.02 with it"],
       ["100 epochs", "200 epochs", "200 improves in-dist, hurts JOB-light (349 → 471)"]],
      size=14, row_h=0.62, mono_cols=())
tb(s, 0.9, 5.95, 11.5, 0.6, "Every row is backed by a measured ablation, not a default. Details and std. deviations are in the report.",
   size=13, color=MUTED)
notes(s, "[5:00-6:00] Go through the decisions quickly. Highlight the first and the fourth: cross-set interaction is what matters, and "
         "the matched baseline keeps the comparison honest. Mention that the Transformer needed the stable recipe to even match MSCN.")

CUR["sec"] = "Results"
# ---- 8. results 1 ----
s = new_slide()
kicker(s, "04 · RESULTS › A · UNSEEN JOIN COUNTS")
title(s, "Attention Helps Where the Training Data Ends")
table(s, 0.9, 1.8, 6.4, [2.3, 1.2, 1.1, 1.0],
      [["95th-pct q-error", "mscn-matched", "attn-stable", "change"],
       ["synthetic (0–2 joins)", "7.45", "7.02", "−6%"],
       ["scale, 3 joins", "46.7", "38.5", "−18%"],
       ["scale, 4 joins", "1,056", "760", "−28%"],
       ["scale, all queries", "192", "193", "0%"],
       ["JOB-light", "100", "349", "+249%"]], size=11, hl=(2, 3), row_h=0.36, num_cols=(1, 2, 3))
tb(s, 7.7, 1.85, 4.7, 2.1,
   [("The gain is concentrated in 3–4-join queries; the all-query p95 does not change.", {}),
    ("On JOB-light attention is clearly worse. We come back to this.", {"space": 8, "color": ORANGE, "bold": True})],
   size=14, color=INK)
picture(s, "fig1_scale_by_joins.png", 0.9, 4.2, h=2.7)
tb(s, 8.6, 4.4, 3.8, 1.8, "scale p95 q-error by number of joins. 0–2 joins are in the training data; the curves separate only at 3 and 4.",
   size=11, color=MUTED, font=MONO)
notes(s, "[6:00-7:00] Main result against the capacity-matched MSCN. In-distribution: small gain. On 3 and 4 joins, which were never in training: "
         "-18% and -28% at the 95th percentile. Be honest: the all-query scale p95 is unchanged, and JOB-light is worse. "
         "The picture shows the curves separate only at 3 and 4 joins.")

# ---- 9. results 2 ----
s = new_slide()
kicker(s, "04 · RESULTS › B · SCARCE DATA")
title(s, "Strongest Wins: Less Data, No Sample Bitmaps")
for i, (big, small) in enumerate([("3.0×", "lower 4-join p95 with only\n25k training queries\n(437 vs 1,297)"),
                                  ("−46%", "4-join p95 without sample\nbitmaps (376 vs 692)"),
                                  ("−25%", "synthetic p95 without sample\nbitmaps (9.65 vs 12.8)")]):
    x = 0.9 + i * 3.9
    rect(s, x, 1.9, 3.7, 2.2)
    tb(s, x + 0.2, 2.05, 3.3, 0.9, big, size=44, color=BLUE, bold=True)
    tb(s, x + 0.2, 3.1, 3.3, 0.9, small, size=12, color=INK)
card(s, 0.9, 4.35, 5.7, 2.2, "A PLAUSIBLE READING",
     "Without bitmaps the table token has no selectivity summary. Cross-set attention can rebuild part of it from "
     "the predicates that apply to that table. We did not isolate this mechanism, so it is an interpretation.", BLUE, bsize=12)
card(s, 6.8, 4.35, 5.6, 2.2, "THE CATCH",
     "On JOB-light the direction reverses in all three settings (e.g. no bitmaps: attention p95 395 vs MSCN 99). "
     "Gains on scale do not transfer to the realistic workload.", ORANGE, bsize=12)
notes(s, "[7:00-7:50] When data or bitmaps are scarce, the gap widens: three times lower 4-join error with a quarter of the data. "
         "This fits the idea that attention compensates for missing selectivity signals, but we flag that as interpretation. "
         "And again the catch: JOB-light goes the other way.")

# ---- 10. failure ----
s = new_slide()
kicker(s, "04 · RESULTS › C · WHERE IT FAILS")
title(s, "JOB-light: Severe Under-Prediction on 4-Join Queries")
card(s, 0.9, 1.8, 3.9, 2.2, "THE WORST QUERY (q#58)",
     [("true 191,935 rows", {"font": MONO, "bold": True, "size": 13}),
      ("attn-stable: 46", {"font": MONO, "size": 13, "color": ORANGE, "bold": True, "space": 6}),
      ("q-error 4,839", {"font": MONO, "size": 13, "color": ORANGE, "bold": True, "space": 2})], ORANGE)
card(s, 5.0, 1.8, 7.4, 2.2, "WHAT WE FOUND",
     [("All 7 worst JOB-light queries are 4-join, and all are under-predictions.", {}),
      ("Attention locks on one selective predicate (75–85% of predicate attention) and ignores the fan-out of the other joins.", {"space": 4}),
      ("Training has 0–2 joins, where 4+ selective predicates always meant a tiny result.", {"space": 4}),
      ("Shared limit: the 47 scale queries above the 460M training maximum are under-predicted by every model.", {"space": 4})],
     BLUE, bsize=12)
picture(s, "fig6_error_analysis.png", 0.9, 4.2, h=2.7)
tb(s, 8.6, 4.3, 3.8, 2.6,
   "Caveat: this explanation fits the attention maps and the fixes that shrink the tail (no sigmoid, predicate-only, learned pooling), "
   "but we did not isolate it with a dedicated experiment. JOB-light has only 70 queries.", size=11, color=MUTED)
notes(s, "[7:50-8:50] The honest negative result. Walk q#58: true 191,935, we predict 46. Attention over-trusts one selective predicate. "
         "Both models cannot extrapolate join fan-out beyond 2 joins, so a sigmoid head capped at the training maximum is also a limit. "
         "State the caveat about interpretation.")

# ---- 11. uncertainty ----
s = new_slide()
kicker(s, "04 · RESULTS › D · UNCERTAINTY (RQ3)")
title(s, "MC-Dropout: Useful In-Distribution, Not on JOB-light")
table(s, 0.9, 1.85, 6.4, [2.0, 1.4, 1.4],
      [["Spearman(uncertainty, error)", "mscn-mc", "attn-mc"],
       ["synthetic", "+0.21", "+0.33"],
       ["scale (out of distribution)", "−0.21", "+0.21"],
       ["JOB-light", "−0.06 ± 0.08", "+0.02 ± 0.15"]], size=12, row_h=0.55, num_cols=(1, 2), hl=(2,))
tb(s, 0.9, 4.25, 6.4, 1.2, "Positive = the model is less sure about the queries it gets wrong.", size=13, color=INK)
card(s, 7.6, 1.85, 4.8, 1.5, "IN-DISTRIBUTION",
     "Abstaining on the 20% most uncertain synthetic queries cuts attn-mc p95 from 7.01 to 3.87.", BLUE, bsize=12)
card(s, 7.6, 3.55, 4.8, 1.5, "OUT OF DISTRIBUTION",
     "MSCN is overconfident where it is wrong (−0.21). Attention keeps a positive signal (+0.21).", BLUE, bsize=12)
card(s, 7.6, 5.25, 4.8, 1.3, "JOB-LIGHT",
     "Correlations near zero. No usable signal, so we do not rely on it.", ORANGE, bsize=12)
notes(s, "[8:50-9:20] The stretch goal. In-distribution both are informative, attention more so. On the out-of-distribution scale workload "
         "MSCN's uncertainty is inversely related to error. On JOB-light there is no usable signal for either model.")

CUR["sec"] = "End-to-End Demo"
# ---- 12. end-to-end ----
s = new_slide()
kicker(s, "05 · END-TO-END DEMO › POSTGRESQL 16 + pg_hint_plan")
title(s, "Learned Estimates Speed Up the 4-Join Queries")
flow = [("70 JOB-light\nqueries", PALE, BLUE), ("694 sub-joins\nenumerated", PALE, BLUE), ("model estimates\neach sub-join", PALE, BLUE),
        ("Rows() hints\n(pg_hint_plan)", ORANGE, CARD), ("PostgreSQL 16\nplans + runs", DARK, CARD)]
for i, (t, f, c) in enumerate(flow):
    x = 0.9 + i * 2.35
    pill(s, x, 1.7, 1.95, 0.7, t, fill=f, color=c, size=10)
    if i < 4:
        arrow(s, x + 2.0, 1.91, 0.3)
table(s, 0.9, 2.65, 7.2, [2.4, 1.2, 1.5, 1.3],
      [["System", "vs native", "faster / slower", "4-join only"],
       ["PostgreSQL native", "1.000", "—", "1.00"],
       ["Oracle (true cards)", "0.921", "13 / 1", "0.82"],
       ["MSCN", "0.966", "14 / 9", "0.76"],
       ["Attention", "0.903", "12 / 4", "0.77"],
       ["MSCN, no bitmaps", "0.905", "14 / 5", "0.78"],
       ["Attention, no bitmaps", "0.909", "14 / 3", "0.76"]], size=11, hl=(4, 6), row_h=0.4, num_cols=(1, 2, 3))
tb(s, 0.9, 5.5, 7.2, 0.3, "Total runtime relative to native over 69 queries (q59 timed out for every system).", size=10, color=MUTED, font=MONO)
card(s, 8.4, 2.65, 4.0, 3.05, "WHAT WE SEE",
     [("4-join queries run ~23% faster with any learned estimate (oracle: 18%).", {}),
      ("Attention makes fewer harmful plan changes: 3–4 slower queries vs 5–9 for MSCN.", {"space": 6}),
      ("Attention vs MSCN speed: not distinguishable (intervals overlap).", {"space": 6})], BLUE, bsize=12)
card(s, 0.9, 5.85, 11.5, 1.2, "CAVEATS",
     "One seed, 69 queries; hints set join estimates only. Slowdowns on q07 and q50 come from PostgreSQL's cost model: the estimates were accurate, and the oracle is also slower on q50.",
     ORANGE, bsize=11)
notes(s, "")

CUR["sec"] = "Summary"
# ---- 13. summary ----
s = new_slide()
kicker(s, "06 · SUMMARY")
title(s, "What We Learned")
card(s, 0.9, 1.85, 3.7, 4.7, "WHAT WORKED",
     [("−18% / −28% p95 on 3 / 4-join scale queries versus a capacity-matched MSCN.", {}),
      ("Up to 3× lower error with 25k training queries.", {"space": 6}),
      ("Better out-of-distribution uncertainty on scale.", {"space": 6}),
      ("In PostgreSQL: ~23% faster 4-join queries; fewer harmful plan changes than MSCN.", {"space": 6})], GREEN, bsize=14)
card(s, 4.8, 1.85, 3.7, 4.7, "WHAT DID NOT",
     [("Worse on JOB-light: p95 349 vs 100.", {}),
      ("Severe 4-join under-predictions (q#58: 46 vs 191,935).", {"space": 8}),
      ("Every model under-predicts above the 460M training maximum.", {"space": 8}),
      ("Needs the stable recipe: plain training is worse than MSCN.", {"space": 6}),
      ("No measurable runtime edge over MSCN end to end.", {"space": 6})], ORANGE, bsize=14)
card(s, 8.7, 1.85, 3.7, 4.7, "NEXT STEPS",
     [("Sum pooling or a join-count feature.", {}),
      ("Train on 3–4-join queries labelled in PostgreSQL.", {"space": 8}),
      ("Schema-aware attention along foreign keys.", {"space": 8}),
      ("Repeat end to end with several seeds and base-table hints.", {"space": 8})], BLUE, bsize=14)
notes(s, "[9:50-10:30] Three columns. Be balanced: a real gain on unseen join counts and in low-data settings, no gain on the realistic JOB-light "
         "workload, and a shared extrapolation limit. End on next steps.")

# ---- 14. references ----
s = new_slide()
kicker(s, "06 · SUMMARY › REFERENCES")
title(s, "References")
refs = ["Kipf et al. Learned Cardinalities: Estimating Correlated Joins with Deep Learning. CIDR 2019.",
        "Leis et al. How Good Are Query Optimizers, Really? PVLDB 2015.",
        "Lee et al. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. ICML 2019.",
        "Zaheer et al. Deep Sets. NeurIPS 2017.",
        "Vaswani et al. Attention Is All You Need. NeurIPS 2017.",
        "Xiong et al. On Layer Normalization in the Transformer Architecture. ICML 2020.",
        "Gal & Ghahramani. Dropout as a Bayesian Approximation. ICML 2016.",
        "Moerkotte, Neumann, Steidl. Preventing Bad Plans by Bounding the Impact of Cardinality Estimation Errors. PVLDB 2009.",
        "pg_hint_plan: optimizer hints for PostgreSQL. github.com/ossc-db/pg_hint_plan"]
tb(s, 0.9, 1.85, 11.5, 4.9, [(f"[{i + 1}]  {r}", {"space": 6 if i else 0}) for i, r in enumerate(refs)], size=12, color=INK)

# ---- 15. thanks ----
s = new_slide(DARK)
tb(s, 0.9, 0.4, 11, 0.3, "ATTENTION-BASED SET POOLING FOR LEARNED CARDINALITY ESTIMATION", size=12, color=GREYD, font=MONO)
tb(s, 0.9, 2.6, 11, 1.2, "Thank You", size=54, color=CARD, bold=True)
tb(s, 0.9, 4.0, 11, 0.6, "Questions?", size=20, color=GREYD)
tb(s, 0.9, 5.4, 11, 0.6, "Ahmed Reda Elawam · Omar Adel Saber · Team #14", size=12, color=LBLUE, font=MONO, bold=True)


# ================================================================== SPEAKER NOTES
NOTES = {
1: """[0:00 – 0:20 · about 20 seconds]
Good morning, Professor. I'm presenting our project on attention-based pooling for learned cardinality estimation, with Omar.
The one-sentence question is this: when a database predicts how many rows a query returns, does letting the tables, joins and predicates of that query "talk to each other" fix the large errors that the standard learned model, MSCN, still makes?""",

2: """[0:20 – 0:40 · about 20 seconds]
Here is the plan for the next ten minutes. First the problem, then the baseline model and its weakness. Then our proposal, with the setup and why we made each design choice. Results take the most time, about three minutes. Then a short look at a test inside a real database, and a summary.
If we run short, the uncertainty slide is the one we can shorten.""",

3: """[0:40 – 1:40 · about 60 seconds]
When a database runs a join query, the optimizer has to choose which tables to combine first. It decides using a guess of how many rows each intermediate result will have. That guess is the cardinality estimate.
If it is wrong, the plan can be wrong, and a one-second query can take an hour.
We measure error with the q-error: the larger of prediction over truth and truth over prediction. One is perfect, and over- and under-estimating count the same.
Look at the two examples. A guess of 150,000 against a true 191,935 is a q-error of 1.3, which is harmless. A guess of 45 for the same query is a q-error of about 4,300, and the optimizer would think the result is tiny. These two guesses are illustrative, but the true value is a real query.
That is why we look at the tail, the 95th and 99th percentile, not the average. PostgreSQL assumes columns are independent, and its published 95th-percentile error on JOB-light is 1,104.""",

4: """[1:40 – 2:40 · about 60 seconds]
MSCN, from Kipf and colleagues in 2019, is the standard learned baseline. It reads a query as three sets: the tables, the joins and the predicates.
Each element goes through the same small neural network. Then each set is reduced to one vector by mean pooling, which is just an average. The three averages are concatenated, and a final network predicts the log of the cardinality. Tables also carry a 1,000-bit sample bitmap, which tells the model which sample rows pass that table's filters. It is a free selectivity signal.
It has about 658 thousand parameters and it works well on average.
The weakness is in the red box: every element is embedded on its own and then averaged. A predicate never sees the join that connects it to its table.""",

5: """[2:40 – 3:40 · about 60 seconds]
Let me make that concrete with made-up numbers, just for illustration.
Take three predicates, each a two-number vector. Mean pooling gives each one a weight of one third, so the result is 0.47, 0.53, no matter which predicate is actually important for this query. With attention, the weights are learned and depend on the other elements, so the result could be 0.63, 0.37.
There is a second, subtler problem. The average of four similar join vectors looks the same as the average of two. Nothing in the pooled vector grows with the number of joins.
That matters because training queries have zero to two joins, and real queries have three or four.""",

6: """[3:40 – 4:40 · about 60 seconds]
Our change is small and fits in one layer. We keep MSCN's per-element networks and its output head.
Step two: we add a learned type tag, so the model knows whether a token is a table, a predicate or a join.
Step three is the new part: all tokens of the query go into one sequence, and one Transformer layer lets every token attend to every other token. Now a predicate can look at its own join.
Then we split back into the three sets and use the same mean pooling and output head.
To be precise: the main model keeps mean pooling after the attention step. The literal learned-pooling version, called attn-pool, is one of our variants. We also tested attention among predicates only, depth, loss and the output ceiling.
Our three questions: does attention reduce the tail error, does it help most on 3 to 4 joins, and can an uncertainty estimate flag the worst predictions.""",

7: """[4:40 – 5:20 · about 40 seconds]
We use the same data as the original MSCN paper: IMDb, six tables, 100,000 training queries with zero to two joins, plus three test sets. Synthetic is in-distribution. Scale has zero to four joins, so three and four joins are never seen in training. JOB-light has 70 realistic hand-written queries.
The right-hand box matters most. A bigger Transformer could win just by having more parameters, so we compare against an MSCN widened to the same size, about 1.19 million parameters. Both models use the same training recipe. And we ran 25 experiments with three seeds each, 75 runs in total, and report mean and standard deviation.""",

8: """[5:20 – 6:20 · about 60 seconds]
Each row here is a decision backed by an experiment, not a default.
Attention across all three sets beat attention among predicates only: on four joins, 760 against 1,174.
We kept mean pooling after attention because learned pooling costs 67 percent more parameters and did not help on the synthetic or scale sets.
One layer is enough: two layers are on par and four layers overfit the zero-to-two-join data.
The matched-capacity baseline removes the "it just has more parameters" explanation.
The stable training recipe was needed: without it the Transformer's synthetic error is 10.35, with it 7.02. We gave the same recipe to MSCN so the comparison is fair.
And we stopped at 100 epochs, because 200 improved in-distribution accuracy but hurt JOB-light.""",

9: """[6:20 – 7:20 · about 60 seconds]
This is the main result, against the capacity-matched MSCN, at the 95th percentile.
In distribution there is a small gain: 7.45 down to 7.02.
On queries with unseen join counts the gain is larger: 18 percent lower on three joins, and 28 percent lower on four joins, 1,056 down to 760.
Two honest points. First, the all-query scale number is unchanged, 192 against 193, so the improvement is concentrated in those three- and four-join queries. Second, on JOB-light attention is clearly worse, 349 against 100. I will come back to that.
The figure shows the curves only separate at three and four joins.""",

10: """[7:20 – 8:10 · about 50 seconds]
The strongest attention results come when data is scarce. With only 25,000 training queries, the four-join error is three times lower, 437 against 1,297. Without sample bitmaps, it is 46 percent lower on four joins and 25 percent lower on the synthetic set.
Our reading is that without bitmaps the table token has no selectivity summary, and cross-set attention can rebuild part of it from the predicates on that table. We did not isolate that mechanism, so please treat it as an interpretation.
And the catch: on JOB-light the direction reverses in all three settings. For example, with no bitmaps attention is at 395 and MSCN at 99. The gains on scale do not transfer to the realistic workload.""",

11: """[8:10 – 9:10 · about 60 seconds]
This is the failure we want to be upfront about. On JOB-light, all seven worst queries for our model are four-join queries, and every one is an under-prediction.
The worst, query 58, has 191,935 true rows and we predict 46, a q-error of 4,839.
The attention maps show the model locking onto one very selective predicate, 75 to 85 percent of the predicate attention, and ignoring the fan-out of the other joins. Training only had zero to two joins, where four or more selective predicates always meant a tiny result. And both models share a limit: the 47 scale queries above the training maximum of 460 million rows are under-predicted by everyone.
The caveat on the right matters: this explanation fits the maps and the fixes that shrink the tail, but we did not isolate it with a dedicated experiment, and JOB-light has only 70 queries.""",

12: """[9:10 – 9:40 · about 30 seconds]
Our stretch goal was uncertainty, using MC-dropout: run the model 30 times with dropout on and measure the spread.
The number is the correlation between that spread and the real error. In distribution both models give a useful signal, attention more so. Abstaining on the 20 percent most uncertain synthetic queries cuts the attention model's 95th-percentile error from 7.01 to 3.87.
On the out-of-distribution scale set, MSCN is overconfident where it is wrong, minus 0.21, while attention stays positive. On JOB-light, neither has a usable signal, so we do not rely on it.""",

13: """[9:40 – 10:40 · about 60 seconds]
q-error is only a proxy, so we tested whether better estimates give faster queries inside PostgreSQL. For each of the 70 JOB-light queries we listed every sub-join, 694 in total, got each model's estimate for each one, and gave them to PostgreSQL as row-count hints. We compare PostgreSQL's own estimates, MSCN, our attention model, and the true cardinalities as a reference.
The table shows total runtime relative to native PostgreSQL, over 69 queries; one query, q59 with 9.5 billion rows, timed out for every system, even with true cardinalities, so it is excluded.
Three points. First, on the 4-join queries every learned system is about 23 percent faster, better than the oracle's 18. Second, attention causes fewer harmful plan changes than MSCN: it is much slower than native on 3 to 4 queries, MSCN on 5 to 9. Third, attention is not measurably faster than MSCN: the totals are within noise.
Caveats: one seed, and the hints set join estimates only. When we inspected the slowdowns on q07 and q50, the estimates were accurate, and the oracle is also slower on q50, so those come from PostgreSQL's cost model, not from our estimates.""",

14: """[10:10 – 10:50 · about 40 seconds]
To summarise. What worked: against a size-matched MSCN, attention lowers the 95th-percentile error by 18 and 28 percent on three- and four-join queries, gives up to three times lower error with 25,000 training queries, and keeps a useful uncertainty signal out of distribution.
What did not: it is worse on JOB-light, with severe four-join under-predictions, and every model under-predicts above the training maximum. The stable training recipe is essential.
Inside PostgreSQL, learned estimates make the 4-join queries about 23 percent faster, though attention is not measurably faster than MSCN.
Next steps: sum pooling or a join-count feature, training data with three and four joins labelled in PostgreSQL, attention restricted to foreign-key edges, and repeating the end-to-end test with several seeds and base-table hints.""",

15: """[No speaking time]
Leave this slide up only if asked about sources. The full report has the complete reference list, the detailed tables with standard deviations, and the reproduction commands.""",

16: """[Questions · prepared answers]
Q: Is the gain just from having more parameters? No. The baseline mscn-matched has 1.19 million parameters, the same as our model.
Q: Why is attention worse on JOB-light? Every worst query is a four-join under-prediction. Attention over-trusts one selective predicate, and training had at most two joins. This explanation is consistent with the attention maps and the fixes, but not isolated by a controlled experiment.
Q: How reliable are the numbers? Three seeds, mean and standard deviation. JOB-light has only 70 queries, 12 with four joins, so its numbers are noisy.
Q: Does it make queries faster? In PostgreSQL, learned estimates make the 4-join JOB-light queries about 23 percent faster. Attention is not measurably faster than MSCN; it makes fewer harmful plan changes (3 to 4 slower queries against 5 to 9). One seed, 69 queries, hints on joins only.
Q: Why were some plans slower with better estimates? On q07 and q50 the estimates were accurate, but PostgreSQL's cost model picked a slower hash or merge join. The oracle is also slower on q50.
Q: Why not replace mean pooling entirely? We did: attn-pool. It costs 67 percent more parameters and did not beat the main model on synthetic or scale, although it was better on JOB-light (223 against 349).""",
}
for n, sl in enumerate(prs.slides, 1):
    SCRIPT.append((n, NOTES[n]))
    sl.notes_slide.notes_text_frame.text = NOTES[n]
assert len(NOTES) == len(prs.slides), (len(NOTES), len(prs.slides))

import uuid
from lxml import etree
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
slide_ids = {id(sl): sl.slide_id for sl in prs.slides}
root = prs.part._element
for ext in root.xpath("p:extLst/p:ext[@uri='{521415D9-36F7-43E2-AB2F-B90AF26B5E84}']"):
    ext.getparent().remove(ext)                      # drop the reference deck's stale section list
ext_lst = root.find("p:extLst", NS)
if ext_lst is None:
    ext_lst = etree.SubElement(root, "{%s}extLst" % NS["p"])
ext = etree.SubElement(ext_lst, "{%s}ext" % NS["p"], uri="{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
sec_lst = etree.SubElement(ext, "{%s}sectionLst" % P14, nsmap={"p14": P14})
order = []
for name, sl in SECTIONS:
    if not order or order[-1][0] != name:
        order.append((name, []))
    order[-1][1].append(slide_ids[id(sl)])
for name, ids in order:
    sec = etree.SubElement(sec_lst, "{%s}section" % P14, name=name, id="{%s}" % str(uuid.uuid4()).upper())
    lst = etree.SubElement(sec, "{%s}sldIdLst" % P14)
    for i in ids:
        etree.SubElement(lst, "{%s}sldId" % P14, id=str(i))
print("sections:", [(n, len(i)) for n, i in order])
prs.save(str(OUT))
lines = ["# Presentation script (about 10 minutes)", "",
         "Same text as the speaker notes in the .pptx. Slide 13 (end-to-end) can be dropped if time is short.", ""]
for n, t in SCRIPT:
    lines += [f"## Slide {n}", t, ""]
(HERE / "presentation_script.md").write_text("\n".join(lines), encoding="utf-8")
print(f"saved {OUT.name}: {len(prs.slides)} slides")
for w in WARNINGS:
    print("WARN", w)
if not WARNINGS:
    print("no predicted overflow")
