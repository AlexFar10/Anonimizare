"""Modul 1 – OXR: imagine/PDF -> document.md (editabil) + oxr.json (blocuri, tipuri, poziții, cuvinte).

Folosire: python oxr.py input.(png|jpg|pdf) out_dir
Pagina se îndreaptă pe o copie temporară; casetele se mapează înapoi pe originalul neatins.
"""
import io
import json
import os
import sys
import time

os.environ["DFINE_DEVICE"] = "cpu"

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend(d.path for d in os.scandir(SRC) if d.is_dir() and d.name != "__pycache__")

import config

sys.path.insert(0, config.LAYOUT_DIR)
os.environ["MODEL_PATH"] = config.LAYOUT_WEIGHTS

from PIL import Image

import common
import document
import output
import words

PROMPTS = {
    "Formula": "Recognize the formula of the image into KaTex format.",
    "Code Block": "Recognize the code of the image into markdown code format.",
}
TEXT_PROMPT = "Recognize the content of the image."
NONTEXT = {"Picture", "Stamp", "Chemical Structure"}


def run(input_path, out_dir, pre="auto"):
    """Rulează OXR. pre: 'auto' = îndreptare, None = fără, sau o funcție pagină -> (pagină, back, info)."""
    if pre == "auto":
        import deskew
        pre = deskew.deskew_page

    os.makedirs(out_dir, exist_ok=True)
    start = time.time()
    page_paths = common.load_pages(input_path, out_dir)
    engine = _Engine(out_dir)
    load_s = time.time() - start

    doc = {"source": os.path.basename(input_path), "engine": "oxr-layout+mlx", "pages": []}
    for number, path in enumerate(page_paths, 1):
        doc["pages"].append(_read_page(engine, path, number, out_dir, pre))
    engine.cleanup()

    doc["timing"] = dict(load_s=round(load_s, 1), layout_s=round(engine.layout_s, 2),
                         ocr_s=round(engine.ocr_s, 2), total_s=round(time.time() - start, 1))
    output.save_json(doc, os.path.join(out_dir, "oxr.json"))
    output.save_text(document.to_markdown(doc), os.path.join(out_dir, "document.md"))
    return doc


class _Engine:
    """Modelele (layout + OCR) și timpii cumulați."""

    def __init__(self, out_dir):
        from dfine_la.config import Settings
        from dfine_la.runtime import ModelRuntime
        from mlx_vlm import load

        self.layout = ModelRuntime(Settings.from_env())
        self.labels = self.layout.settings.id2label
        self.model, self.processor = load(config.MLX_MODEL)
        self.crop_path = os.path.join(out_dir, "_crop.png")
        self.layout_s = self.ocr_s = 0.0

    def detect(self, image):
        """-> [{type, box, score}] pentru casetele de layout peste prag, cele mai sigure primele."""
        buffer = io.BytesIO()
        image.save(buffer, "PNG")

        t = time.time()
        ready, _, _ = self.layout.prepare([buffer.getvalue()])
        (labels, boxes, scores), _ = self.layout.infer(ready)
        self.layout_s += time.time() - t

        found = [dict(type=self.labels[str(int(l))], box=[float(v) for v in b], score=float(s))
                 for l, b, s in zip(labels[0], boxes[0], scores[0]) if s >= config.LAYOUT_MIN_SCORE]
        return sorted(found, key=lambda c: -c["score"])

    def read(self, crop, region_type):
        """Textul din decupaj."""
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        crop.save(self.crop_path)
        prompt = apply_chat_template(self.processor, self.model.config,
                                     PROMPTS.get(region_type, TEXT_PROMPT), num_images=1)
        t = time.time()
        text = generate(self.model, self.processor, prompt, image=[self.crop_path],
                        max_tokens=2048, temperature=0.0).text.strip()
        self.ocr_s += time.time() - t
        return text

    def cleanup(self):
        if os.path.exists(self.crop_path):
            os.remove(self.crop_path)


def _read_page(engine, path, number, out_dir, pre):
    original = Image.open(path).convert("RGB")
    image, back, deskew_info, straight_name = _straighten(original, pre, number, out_dir)

    regions = select_regions(engine.detect(image))
    blocks = []
    for index, region in enumerate(common.sort_reading_order(regions)):
        block = _read_block(engine, image, region, f"p{number}b{index}", number)
        if back:
            _map_back(block, back)
        blocks.append(block)

    page = dict(page=number, image=os.path.relpath(path, out_dir), width=original.width,
                height=original.height, blocks=blocks)
    if deskew_info:
        page["deskew"] = deskew_info
    if straight_name:
        page["image_deskewed"] = straight_name
    return page


def _straighten(original, pre, number, out_dir):
    """-> (imagine pentru OCR, back, info, numele copiei îndreptate). Fără îndreptare: originalul și back=None."""
    if not pre:
        return original, None, None, None

    image, back, info = pre(original)
    if not info.get("applied"):
        return original, None, info, None

    name = os.path.join("pages", f"page_{number}_deskewed.png")
    image.save(os.path.join(out_dir, name))     # copie temporară, doar pentru previzualizare
    return image, back, info, name


def _read_block(engine, image, region, block_id, page_number):
    x0, y0, x1, y1 = [int(round(v)) for v in region["box"]]
    box = [max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)]
    block = dict(id=block_id, page=page_number, type=region["type"], layout_score=round(region["score"], 3), box=box)

    if region["type"] in NONTEXT:
        return dict(block, kind="nontext", text="", words=[], align="none")

    crop = image.crop(tuple(box))
    text = engine.read(crop, region["type"])
    block_words, mode = words.align_words(crop, text, (box[0], box[1]))
    return dict(block, kind="text", text=text, words=block_words, align=mode)


def _map_back(block, back):
    """Casetele rămân și în coordonatele paginii îndreptate (box_deskewed, box_ds); box și quad sunt pe original."""
    block["box_deskewed"] = block["box"]
    block["quad"] = back.quad(block["box"])
    block["box"] = back(block["box"])
    for word in block["words"]:
        word["box_ds"] = word["box"]
        word["box"] = back(word["box"])


# --- alegerea regiunilor din casetele de layout ---

def select_regions(candidates):
    """Elimină dublurile, textul inclus în alte regiuni și elementele nețextuale incluse în altele."""
    regions = []
    for c in candidates:
        if all(common.iou(c["box"], r["box"]) < 0.7 for r in regions):
            regions.append(c)

    drop = _contained_text(regions)
    regions = [r for r in regions if id(r) not in drop]

    nontext = [r for r in regions if r["type"] in NONTEXT]
    return [r for r in regions if not _inside_nontext(r, nontext)]


def _inside(a, b):
    """Cel puțin 85% din aria lui a e în b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy >= 0.85 * common.area(a)


def _contained_text(regions):
    """Idurile regiunilor text de eliminat. Un bloc mare cu blocuri text înăuntru se elimină doar dacă
    cele mici îi acoperă cea mai mare parte; altfel se păstrează cel mare (altfel s-ar pierde rândurile neacoperite)."""
    texts = [r for r in regions if r["type"] not in NONTEXT]
    drop = set()
    for big in texts:
        inner = [o for o in texts if o is not big and _inside(o["box"], big["box"])]
        if not inner:
            continue
        if sum(common.area(o["box"]) for o in inner) >= 0.6 * common.area(big["box"]):
            drop.add(id(big))
        else:
            drop.update(id(o) for o in inner)
    return drop


def _inside_nontext(region, nontext):
    """Text din interiorul unei zone nețextuale se omite; o zonă nețextuală mică într-una mai mare, la fel."""
    for other in nontext:
        if other is region or not _inside(region["box"], other["box"]):
            continue
        if region["type"] not in NONTEXT:
            return True
        if common.iou(region["box"], other["box"]) < 1 and common.area(other["box"]) > common.area(region["box"]):
            return True
    return False


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])["timing"]))
