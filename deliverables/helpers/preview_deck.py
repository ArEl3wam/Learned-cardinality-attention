"""Rough PNG preview of the deck, drawn with Pillow from its shapes and wrapped text. Only a layout check, not pixel exact."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

W, H, S = 1333, 750, 100          # px, px, px per inch
F = {(False, False): "arial.ttf", (True, False): "arialbd.ttf", (False, True): "cour.ttf", (True, True): "courbd.ttf"}
prs = Presentation(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
only = {int(x) for x in sys.argv[3:]}

def font(name, bold, pt):
    return ImageFont.truetype("C:/Windows/Fonts/" + F[(bool(bold), "Courier" in (name or ""))], max(8, int(pt * S / 72)))

def wrap(d, text, f, width):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for w in para.split(" "):
            t = (cur + " " + w).strip()
            if d.textlength(t, font=f) <= width or not cur: cur = t
            else: lines.append(cur); cur = w
        lines.append(cur)
    return lines

def draw_text(d, tf, x, y, w, h, default="14161B"):
    cy = y
    for p in tf.paragraphs:
        txt = "".join(r.text for r in p.runs)
        if not p.runs: continue
        r = p.runs[0]; pt = r.font.size.pt if r.font.size else 14
        f = font(r.font.name, r.font.bold, pt)
        try: col = "#" + str(r.font.color.rgb)
        except Exception: col = "#" + default
        sb = (p.space_before.pt if p.space_before else 0) * S / 72
        cy += sb
        for ln in wrap(d, txt, f, w):
            tw = d.textlength(ln, font=f)
            xx = x + (w - tw) / 2 if p.alignment == 2 else (x + w - tw if p.alignment == 3 else x)
            d.text((xx, cy), ln, font=f, fill=col)
            cy += pt * S / 72 * 1.2 * (p.line_spacing or 1.0)

for i, sl in enumerate(prs.slides, 1):
    if only and i not in only: continue
    try: bg = "#" + str(sl.background.fill.fore_color.rgb)
    except Exception: bg = "#F6F6F2"
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    for sh in sl.shapes:
        x, y, w, h = [Emu(v).inches * S for v in (sh.left, sh.top, sh.width, sh.height)]
        if sh.shape_type == 13:
            d.rectangle([x, y, x + w, y + h], outline="#888", fill="#DDD"); d.text((x + 5, y + 5), "[figure]", fill="#555"); continue
        if sh.has_table if hasattr(sh, "has_table") else False:
            t = sh.table; cy = y
            for r in t.rows:
                cx = x; rh = Emu(r.height).inches * S
                for j, c in enumerate(r.cells):
                    cw = Emu(t.columns[j].width).inches * S
                    try: fc = "#" + str(c.fill.fore_color.rgb)
                    except Exception: fc = "#FFF"
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=fc, outline="#C9CDD5")
                    draw_text(d, c.text_frame, cx + 8, cy + 6, cw - 16, rh)
                    cx += cw
                cy += rh
            continue
        if sh.shape_type == 1:
            try: fc = "#" + str(sh.fill.fore_color.rgb) if sh.fill.type == 1 else None
            except Exception: fc = None
            try: lc = "#" + str(sh.line.color.rgb)
            except Exception: lc = None
            if "RIGHT_ARROW" in str(sh.auto_shape_type):
                d.polygon([(x, y + h * .3), (x + w * .6, y + h * .3), (x + w * .6, y), (x + w, y + h / 2), (x + w * .6, y + h), (x + w * .6, y + h * .7), (x, y + h * .7)], fill=fc)
            else:
                d.rectangle([x, y, x + w, y + h], fill=fc, outline=lc)
            if sh.has_text_frame and sh.text_frame.text.strip():
                tf = sh.text_frame; f0 = tf.paragraphs[0].runs[0].font
                f = font(f0.name, f0.bold, f0.size.pt); lines = wrap(d, tf.text, f, w - 10)
                lh = f0.size.pt * S / 72 * 1.2; yy = y + (h - lh * len(lines)) / 2
                for ln in lines:
                    d.text((x + (w - d.textlength(ln, font=f)) / 2, yy), ln, font=f, fill="#" + str(f0.color.rgb)); yy += lh
            continue
        if sh.has_text_frame:
            draw_text(d, sh.text_frame, x, y, w, h)
    im.save(out / f"s{i:02d}.png")
print("ok")
