"""Modul 1 – OXR: imagine/PDF -> fișier editabil (document.md) + oxr.json (blocuri, tipuri, poziții, cuvinte).
Folosire: python oxr.py input.(png|jpg|pdf) out_dir
Ieșire în out_dir: document.md (editabil), oxr.json (poziții), pages/ (paginile randate, în pixelii cărora sunt coordonatele).
Imaginile NU sunt modificate."""
import os, sys, io, time, json
os.environ["DFINE_DEVICE"] = "cpu"
import config
sys.path.insert(0, config.LAYOUT_DIR)
os.environ["MODEL_PATH"] = config.LAYOUT_WEIGHTS
from PIL import Image
import common, document

PROMPTS = {"Formula": "Recognize the formula of the image into KaTex format.",
           "Code Block": "Recognize the code of the image into markdown code format."}
TEXT_PROMPT = "Recognize the content of the image."
NONTEXT = {"Picture", "Stamp", "Chemical Structure"}

def run(input_path, out_dir, pre="auto"):
    """pre: 'auto' = îndreptare (deskew.deskew_page), None = fără, sau o funcție pagină_PIL -> (pagină_îndreptată, back, info). OCR/layout merg pe copia îndreptată;
    casetele se mapează înapoi pe originalul neatins (box) și rămân și în coordonatele paginii îndreptate (box_ds, pentru previzualizare). Originalul nu se modifică."""
    if pre == "auto": import deskew; pre = deskew.deskew_page
    from dfine_la.config import Settings
    from dfine_la.runtime import ModelRuntime
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    os.makedirs(out_dir, exist_ok=True); t0 = time.time()
    pages = common.load_pages(input_path, out_dir)
    rt = ModelRuntime(Settings.from_env()); names = rt.settings.id2label
    model, proc = load(config.MLX_MODEL); t_load = time.time() - t0
    doc = {"source": os.path.basename(input_path), "engine": "oxr-layout+mlx", "pages": []}
    t_layout = t_ocr = 0.0; tmp = os.path.join(out_dir, "_crop.png")
    for pi, pp in enumerate(pages, 1):
        im_orig = im = Image.open(pp).convert("RGB"); back = None; dsinfo = None
        ds_name = None
        if pre:
            im, back, dsinfo = pre(im_orig)
            if dsinfo.get("applied"): ds_name = os.path.join("pages", f"page_{pi}_deskewed.png"); im.save(os.path.join(out_dir, ds_name))   # copie temporară, doar pentru previzualizare
            else: back = None; im = im_orig
        buf = io.BytesIO(); im.save(buf, "PNG")
        t = time.time(); ready, _, _ = rt.prepare([buf.getvalue()]); (lab, box, sc), _ = rt.infer(ready); t_layout += time.time() - t
        cand = sorted([dict(type=names[str(int(l))], box=[float(v) for v in b], score=float(s))
                       for l, b, s in zip(lab[0], box[0], sc[0]) if s >= config.LAYOUT_MIN_SCORE], key=lambda c: -c["score"])
        keep = []
        for c in cand:
            if all(common.iou(c["box"], k["box"]) < 0.7 for k in keep): keep.append(c)
        def inside(a, b):   # a în b (>=85% din aria lui a)
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            return ix >= 0.85 * (a[2]-a[0]) * (a[3]-a[1])
        txt = [k for k in keep if k["type"] not in NONTEXT]   # bloc text mare care conține alte blocuri text -> segmentarea fină câștigă
        area = lambda b: (b[2]-b[0]) * (b[3]-b[1])
        drop = set()   # bloc mare cu blocuri text înăuntru: segmentarea fină câștigă DOAR dacă blocurile mici acoperă cea mai mare parte din el;
        for k in txt:  # altfel (ex. un rând duplicat cu scor mic înăuntrul unui paragraf) se păstrează blocul mare, altfel s-ar pierde rândurile neacoperite
            inner = [o for o in txt if o is not k and inside(o["box"], k["box"])]
            if not inner: continue
            if sum(area(o["box"]) for o in inner) >= 0.6 * area(k["box"]): drop.add(id(k))
            else: drop.update(id(o) for o in inner)
        keep = [k for k in keep if id(k) not in drop]
        non = [k for k in keep if k["type"] in NONTEXT]       # zone nețextuale: păstrează doar pe cele exterioare; textul din interior e acoperit oricum
        keep = [k for k in keep if not any(o is not k and inside(k["box"], o["box"]) and (k["type"] not in NONTEXT or common.iou(k["box"], o["box"]) < 1) and (k["type"] not in NONTEXT or (o["box"][2]-o["box"][0])*(o["box"][3]-o["box"][1]) > (k["box"][2]-k["box"][0])*(k["box"][3]-k["box"][1])) for o in non)]
        keep = common.sort_reading_order(keep); blocks = []
        for bi, c in enumerate(keep):
            x0, y0, x1, y1 = [int(round(v)) for v in c["box"]]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)
            b = dict(id=f"p{pi}b{bi}", page=pi, type=c["type"], layout_score=round(c["score"], 3), box=[x0, y0, x1, y1])
            if c["type"] in NONTEXT:
                b.update(kind="nontext", text="", words=[], align="none")
            else:
                crop = im.crop((x0, y0, x1, y1)); crop.save(tmp)
                p = apply_chat_template(proc, model.config, PROMPTS.get(c["type"], TEXT_PROMPT), num_images=1)
                t = time.time(); text = generate(model, proc, p, image=[tmp], max_tokens=2048, temperature=0.0).text.strip(); t_ocr += time.time() - t
                words, mode = common.align_words(crop, text, (x0, y0))
                b.update(kind="text", text=text, words=words, align=mode)
            if back:   # înapoi pe pagina originală (casetele cuvintelor sunt mici -> aproximare bună)
                b["box_deskewed"] = b["box"]; b["quad"] = back.quad(b["box"]); b["box"] = back(b["box"])
                for w_ in b.get("words", []): w_["box_ds"] = w_["box"]; w_["box"] = back(w_["box"])
            blocks.append(b)
        doc["pages"].append(dict(page=pi, image=os.path.relpath(pp, out_dir), width=im_orig.width, height=im_orig.height, blocks=blocks, **({"deskew": dsinfo} if dsinfo else {}), **({"image_deskewed": ds_name} if ds_name else {})))
    if os.path.exists(tmp): os.remove(tmp)
    doc["timing"] = dict(load_s=round(t_load, 1), layout_s=round(t_layout, 2), ocr_s=round(t_ocr, 2), total_s=round(time.time() - t0, 1))
    common.save_json(doc, os.path.join(out_dir, "oxr.json"))
    document.write_markdown(doc, os.path.join(out_dir, "document.md")); return doc

if __name__ == "__main__":
    d = run(sys.argv[1], sys.argv[2]); print(json.dumps(d["timing"]))
