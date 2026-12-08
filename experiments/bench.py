"""Compară OXR actual vs OXR cu îndreptare pe setul fictiv. Folosire: python bench.py <baseline|deskew|blocks> [imagini...]
Scrie rezultate în experiments/out/<mod>/<imagine>/ (imaginile originale nu se ating)."""
import os, sys, json, re, difflib, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from PIL import Image
import common, oxr, presidio_bert, preview

TS = os.path.join(HERE, "testset"); GT = json.load(open(os.path.join(TS, "gt.json")))
norm = lambda s: re.sub(r"\s+", "", s).lower()

def run_one(mode, name):
    out = os.path.join(HERE, "out", mode, name); src = os.path.join(TS, name + ".png")
    if mode == "baseline": doc = oxr.run(src, out)
    else:
        import oxr_deskew; doc = oxr_deskew.run(src, out, blocks=(mode == "blocks"))
    r = presidio_bert.run_doc(doc, out); return doc, r, out

def score(name, doc, r, out):
    lab = np.array(Image.open(os.path.join(TS, name + "_gt.png"))); ents = [e for e in r["entities"] if e["kind"] == "text"]
    res = []; used = set()
    for g in GT["entities"]:
        m = [i for i, e in enumerate(ents) if i not in used and e["type"] == g["type"] and (norm(g["text"]) in norm(e["text"]) or norm(e["text"]) in norm(g["text"]))]
        if not m: res.append(dict(g, found=False, pos=0.0)); continue
        i = m[0]; used.add(i); mask = lab == g["id"]; cover = np.zeros_like(mask); inside = tot = 0
        for b in ents[i]["boxes"]:
            x0, y0, x1, y1 = [max(0, int(v)) for v in b]; cover[y0:y1, x0:x1] = True
            tot += max(0, y1-y0) * max(0, x1-x0); inside += mask[y0:y1, x0:x1].sum()
        rec = (cover & mask).sum() / max(1, mask.sum()); prec = inside / max(1, tot)
        res.append(dict(g, found=True, got=ents[i]["text"], cover=round(float(rec), 2), prec=round(float(prec), 2), pos=round(float(min(rec, prec)), 2)))
    extra = [dict(type=e["type"], text=e["text"]) for i, e in enumerate(ents) if i not in used]
    # citire: similaritate caractere cu textul adevărat (în ordinea paginii)
    truth = " ".join(t for t, *_ in __import__("make_testset").LINES); got = " ".join(b["text"] for p in doc["pages"] for b in p["blocks"])
    sim = difflib.SequenceMatcher(None, norm(truth), norm(got), autojunk=False).ratio()
    pg = doc["pages"][0]; img = open(os.path.join(out, pg["image"]), "rb").read()
    orig = open(os.path.join(TS, name + ".png"), "rb").read()
    preview.entities_preview(orig, pg, r["entities"]).save(os.path.join(out, "preview_entities.png"))
    preview.oxr_preview(orig, pg).save(os.path.join(out, "preview_blocks.png"))
    return dict(name=name, found=sum(x["found"] for x in res), total=len(res), pos_ok=sum(x["found"] and x["pos"] >= 0.5 for x in res), extra=extra,
                read_sim=round(sim, 3), blocks=len(pg["blocks"]), detail=res, timing=doc["timing"])

if __name__ == "__main__":
    mode = sys.argv[1]; names = sys.argv[2:] or sorted(f[:-4] for f in os.listdir(TS) if f.endswith(".png") and not f.endswith("_gt.png"))
    allr = []
    for n in names:
        doc, r, out = run_one(mode, n); s = score(n, doc, r, out); allr.append(s)
        print(f"{mode:9} {n:24} găsite {s['found']}/{s['total']}  poziție ok {s['pos_ok']}/{s['total']}  extra {len(s['extra'])}  citire {s['read_sim']}  blocuri {s['blocks']}  {s['timing']['total_s']}s", flush=True)
    json.dump(allr, open(os.path.join(HERE, "out", f"result_{mode}.json"), "w"), ensure_ascii=False, indent=1)
