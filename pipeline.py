"""Modul 3 – pipeline complet: OXR -> Presidio cu BERT.
Folosire: python pipeline.py input.(png|jpg|pdf) out_dir
Ieșire: document.md (original, editabil), oxr.json (poziții), entities.json, anonymized.md (text anonimizat). Imaginile nu se modifică."""
import os, sys, json, time
import common, oxr, presidio_bert

def run(input_path, out_dir):
    t = time.time(); doc = oxr.run(input_path, out_dir); r = presidio_bert.run_doc(doc, out_dir)
    r["timing"] = dict(oxr=doc["timing"], presidio=r["timing"], total_s=round(time.time() - t, 1))
    common.save_json(r["timing"], os.path.join(out_dir, "timing.json")); return doc, r

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])[1]["timing"]))
