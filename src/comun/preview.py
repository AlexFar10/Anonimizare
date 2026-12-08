"""Previzualizare pentru GUI: casete desenate pe o COPIE în memorie a paginii. Originalul nu se modifică."""
import io

from PIL import Image, ImageDraw, ImageFont

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#808000", "#000075"]
FONTS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
         "/Library/Fonts/Arial Unicode.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
MD_COLORS = ["red", "orange", "green", "blue", "violet", "gray"]
MD_ESCAPE = str.maketrans({c: "\\" + c for c in "\\`*_{}[]()#+-.!|<>~$:&"})


def _font(size):
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def color_for(key, keys):
    return COLORS[sorted(keys).index(key) % len(COLORS)]


def _draw(image_bytes, items, thickness, label_size):
    """items: [(casetă, culoare, etichetă)] sau [(casetă, culoare, etichetă, poligon)] pentru blocuri înclinate."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = _font(label_size)

    for box, color, label, *polygon in items:
        if polygon and polygon[0]:
            points = [tuple(p) for p in polygon[0]]
            draw.polygon(points, fill=color + "40", outline=color)
            draw.line(points + [points[0]], fill=color, width=thickness)
        else:
            draw.rectangle(box, fill=color + "40", outline=color, width=thickness)
        if label:
            _draw_label(draw, font, box, color, label)
    return Image.alpha_composite(image, overlay).convert("RGB")


def _draw_label(draw, font, box, color, label):
    left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
    width, height = right - left + 6, bottom - top + 6
    y = box[1] - height if box[1] - height >= 0 else box[1]
    draw.rectangle([box[0], y, box[0] + width, y + height], fill=color)
    draw.text((box[0] + 3, y + 1), label, fill="white", font=font)


def oxr_preview(image_bytes, page, show_words=False):
    """Pagina cu casetele blocurilor (colorate după tip) și, opțional, ale cuvintelor."""
    types = {b["type"] for b in page["blocks"]}
    items = []
    for block in page["blocks"]:
        color = color_for(block["type"], types)
        if show_words:
            items += [(w["box"], color, "") for w in block["words"]]
        items.append((block["box"], color, block["type"], block.get("quad")))
    return _draw(image_bytes, items, 3, max(14, page["width"] // 70))


def entities_preview(image_bytes, page, entities):
    """Pagina cu casete colorate și eticheta (<NUME>, <CNP> …) peste entitățile găsite."""
    mine = [e for e in entities if e["page"] == page["page"]]
    types = {e["type"] for e in mine}
    items = []
    for entity in mine:
        color = color_for(entity["type"], types)
        items += [(box, color, entity["label"]) for box in entity["boxes"]]
    return _draw(image_bytes, items, 3, max(14, page["width"] // 70))


def straightened(page, entities=None):
    """Aceeași pagină și aceleași entități, dar cu coordonatele paginii ÎNDREPTATE (pentru desen pe copia îndreptată)."""
    blocks = [dict(b, box=b.get("box_deskewed", b["box"]), quad=None,
                   words=[dict(w, box=w.get("box_ds", w["box"])) for w in b.get("words", [])])
              for b in page["blocks"]]
    if entities is not None:
        entities = [dict(e, boxes=e.get("boxes_ds", e["boxes"])) for e in entities]
    return dict(page, blocks=blocks), entities


def highlight_markdown(text, entities, types=None):
    """Textul cu entitățile evidențiate și eticheta lângă (`:red-background[text] :red-badge[NUME]`)."""
    types = types or {e["type"] for e in entities}
    escape = lambda t: t.translate(MD_ESCAPE).replace("\n", "  \n")

    out, pos = [], 0
    for e in sorted(entities, key=lambda e: e["start"]):
        color = MD_COLORS[sorted(types).index(e["type"]) % len(MD_COLORS)]
        out.append(escape(text[pos:e["start"]]))
        out.append(f":{color}-background[{escape(text[e['start']:e['end']])}] :{color}-badge[{e['label'].strip('<>')}]")
        pos = e["end"]
    return "".join(out) + escape(text[pos:])
