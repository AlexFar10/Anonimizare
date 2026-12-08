"""Utilitare comune: pagini (imagine/PDF), JSON, casete."""
import json
import os

from PIL import Image

import config


def load_pages(path, out_dir):
    """Imagine sau PDF -> căile PNG ale paginilor, salvate în out_dir/pages."""
    pages_dir = os.path.join(out_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    if path.lower().endswith(".pdf"):
        return _render_pdf(path, pages_dir)
    return [_save_image(path, pages_dir)]


def _render_pdf(path, pages_dir):
    import fitz

    pdf = fitz.open(path)
    if len(pdf) > config.MAX_PAGES:
        raise ValueError(f"PDF cu prea multe pagini ({len(pdf)} > {config.MAX_PAGES})")

    paths = []
    for number, page in enumerate(pdf, 1):
        zoom = config.PDF_DPI / 72
        pixels = page.rect.width * page.rect.height * zoom * zoom
        if pixels > config.MAX_PIXELS:
            zoom *= (config.MAX_PIXELS / pixels) ** 0.5

        out = os.path.join(pages_dir, f"page_{number}.png")
        page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).save(out)
        paths.append(out)
    return paths


def _save_image(path, pages_dir):
    image = Image.open(path).convert("RGB")
    if image.width * image.height > config.MAX_PIXELS:
        factor = (config.MAX_PIXELS / (image.width * image.height)) ** 0.5
        image = image.resize((int(image.width * factor), int(image.height * factor)))

    out = os.path.join(pages_dir, "page_1.png")
    image.save(out)
    return out


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def iou(a, b):
    """Intersecție / reuniune pentru două casete [x0, y0, x1, y1]."""
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = area(a) + area(b) - inter
    return inter / union if union else 0


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def sort_reading_order(blocks):
    """Ordine aproximativă: sus -> jos, apoi stânga -> dreapta (nu e ordine reală pe coloane)."""
    return sorted(blocks, key=lambda b: (round(b["box"][1] / 25), b["box"][0]))
