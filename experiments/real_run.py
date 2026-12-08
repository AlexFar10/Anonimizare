"""Rulează OXR (cu/fără deskew) pe un document real; salvează previzualizările în experiments/out/real/<nume>_<mod>/. Folosire: python real_run.py <cale> <nume> <baseline|deskew>"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import oxr, deskew, presidio_bert, preview, common
path, name, mode = sys.argv[1:4]; out = os.path.join(HERE, "out", "real", f"{name}_{mode}")
doc = oxr.run(path, out, pre=None if mode == "baseline" else (lambda im: deskew.deskew_page(im)))
r = presidio_bert.run_doc(doc, out); pg = doc["pages"][0]; img = open(os.path.join(out, pg["image"]), "rb").read()
preview.oxr_preview(img, pg).save(os.path.join(out, "preview_blocks.png")); preview.entities_preview(img, pg, r["entities"]).save(os.path.join(out, "preview_entities.png"))
print(pg.get("deskew", {}).get("angle"), [a for a in pg.get("deskew", {}).get("local", [])])
for b in pg["blocks"]: print(b["id"], b["type"], repr(b["text"][:110]))
for e in r["entities"]:
    if e["kind"] == "text": print("  ENT", e["type"], repr(e["text"]), e["boxes"])
