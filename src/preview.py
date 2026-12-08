"""Previzualizare pentru GUI: desenează casete pe o COPIE în memorie a paginii. Imaginea originală nu se modifică și nu se salvează."""
import io
from PIL import Image, ImageDraw, ImageFont

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#808000", "#000075"]
FONTS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/Library/Fonts/Arial Unicode.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]

def _font(size):
    for p in FONTS:
        try: return ImageFont.truetype(p, size)
        except OSError: pass
    return ImageFont.load_default()

def color_for(key, keys):
    return COLORS[sorted(keys).index(key) % len(COLORS)]

def _draw(image_bytes, items, thickness, label_size):
    """items: listă de (casetă [x0,y0,x1,y1], culoare, etichetă)."""
    im = Image.open(io.BytesIO(image_bytes)).convert("RGBA"); ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    f = _font(label_size)
    for it in items:
        box, col, label = it[:3]; quad = it[3] if len(it) > 3 else None
        if quad: d.polygon([tuple(q) for q in quad], fill=col + "40", outline=col); d.line([tuple(q) for q in quad] + [tuple(quad[0])], fill=col, width=thickness)   # bloc înclinat: poligon, nu dreptunghi
        else: d.rectangle(box, fill=col + "40", outline=col, width=thickness)
        if label:
            tb = d.textbbox((0, 0), label, font=f); w, h = tb[2] - tb[0] + 6, tb[3] - tb[1] + 6
            y = box[1] - h if box[1] - h >= 0 else box[1]
            d.rectangle([box[0], y, box[0] + w, y + h], fill=col); d.text((box[0] + 3, y + 1), label, fill="white", font=f)
    return Image.alpha_composite(im, ov).convert("RGB")

def oxr_preview(image_bytes, page, show_words=False):
    """Pagina cu casetele blocurilor (colorate după tip) și, opțional, ale cuvintelor."""
    types = {b["type"] for b in page["blocks"]}; items = []
    for b in page["blocks"]:
        c = color_for(b["type"], types)
        if show_words: items += [(w["box"], c, "") for w in b["words"]]
        items.append((b["box"], c, b["type"], b.get("quad")))
    return _draw(image_bytes, items, 3, max(14, page["width"] // 70))

def entities_preview(image_bytes, page, entities):
    """Pagina cu casete colorate și eticheta (<NUME>, <CNP> …) peste entitățile găsite."""
    ents = [e for e in entities if e["page"] == page["page"]]; types = {e["type"] for e in ents}; items = []
    for e in ents:
        c = color_for(e["type"], types); items += [(b, c, e["label"]) for b in e["boxes"]]
    return _draw(image_bytes, items, 3, max(14, page["width"] // 70))

# --- text evidențiat (markdown Streamlit) ---
MD_COLORS = ["red", "orange", "green", "blue", "violet", "gray"]
_ESC = str.maketrans({c: "\\" + c for c in "\\`*_{}[]()#+-.!|<>~$:&"})

def highlight_markdown(text, entities, types=None):
    """Textul cu entitățile evidențiate colorat și cu eticheta lângă (`:red-background[text] :red-badge[NUME]`)."""
    types = types or {e["type"] for e in entities}; out, pos = [], 0
    esc = lambda t: t.translate(_ESC).replace("\n", "  \n")
    for e in sorted(entities, key=lambda e: e["start"]):
        c = MD_COLORS[sorted(types).index(e["type"]) % len(MD_COLORS)]
        out.append(esc(text[pos:e["start"]])); out.append(f":{c}-background[{esc(text[e['start']:e['end']])}] :{c}-badge[{e['label'].strip('<>')}]"); pos = e["end"]
    return "".join(out) + esc(text[pos:])


def straightened(page, entities=None):
    """Aceeași pagină/entități, dar cu coordonatele paginii ÎNDREPTATE (box_deskewed / box_ds), pentru desen pe copia îndreptată din memorie."""
    pg = dict(page, blocks=[dict(b, box=b.get("box_deskewed", b["box"]), quad=None, words=[dict(w, box=w.get("box_ds", w["box"])) for w in b.get("words", [])]) for b in page["blocks"]])
    ents = None if entities is None else [dict(e, boxes=e.get("boxes_ds", e["boxes"])) for e in entities]
    return pg, ents
