"""Modul 3 – pipeline complet: OXR -> Presidio cu BERT.

Folosire: python pipeline.py input.(png|jpg|pdf) out_dir
Ieșire: document.md, oxr.json, entities.json, anonymized.md, timing.json. Imaginile nu se modifică.
"""
import json
import os
import sys
import time

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend(d.path for d in os.scandir(SRC) if d.is_dir() and d.name != "__pycache__")

import output
import oxr
import presidio_bert


def run(input_path, out_dir):
    start = time.time()
    doc = oxr.run(input_path, out_dir)
    result = presidio_bert.run_doc(doc, out_dir)
    result["timing"] = dict(oxr=doc["timing"], presidio=result["timing"], total_s=round(time.time() - start, 1))
    output.save_json(result["timing"], os.path.join(out_dir, "timing.json"))
    return doc, result


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])[1]["timing"]))
