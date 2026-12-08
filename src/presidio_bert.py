"""Modul 2 – Presidio cu BERT: text (sau oxr.json) -> entități + text anonimizat.
Recognizere: bert-base-romanian-ner (nume, locații, organizații, date) + regex românești validate. Fără spaCy/OpenMed.
Folosire: python presidio_bert.py input.(txt|md|json) out_dir     (json = oxr.json din modulul 1)
Ieșire: entities.json, anonymized.txt (sau anonymized.md pentru oxr.json)."""
import os, sys, re, time, json, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
import config, common

TITLES = re.compile(r"^(subsemnatul|subsemnata|domnul|doamna|dl\.?|dna\.?|dumnealui)\s+", re.I)
STOP_PERSON = {"martori", "martor", "reprezentant", "angajați", "angajat", "subsemnatul", "subsemnata", "declarant", "petent", "semnătura", "posesor", "titular"}
REGEX_TYPES = {"RO_CNP", "IBAN_CODE", "PHONE_NUMBER", "CREDIT_CARD", "RO_CI", "EMAIL_ADDRESS", "ADDRESS", "POSTAL_CODE"}

_engine = None
def get_engine():
    """AnalyzerEngine Presidio doar cu BERT + regex (NLP engine gol: nu se încarcă niciun model spaCy)."""
    global _engine
    if _engine: return _engine
    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NoOpNlpEngine
    from recognizers import RegexRO, BertNerRO
    reg = RecognizerRegistry(supported_languages=["ro"])
    reg.add_recognizer(RegexRO()); reg.add_recognizer(BertNerRO(config.BERT_NER_MODEL))
    _engine = AnalyzerEngine(nlp_engine=NoOpNlpEngine(models=[{"lang_code": "ro", "model_name": "none"}]), registry=reg, supported_languages=["ro"])
    return _engine

def analyze_text(text):
    """-> listă de dict(type, start, end, score, text, label) după uniune, curățare și rezolvarea suprapunerilor."""
    res = get_engine().analyze(text=text, language="ro", score_threshold=0.0)
    items = [dict(type=r.entity_type, start=r.start, end=r.end, score=round(float(r.score), 3)) for r in res if r.entity_type in config.ENTITY_LABELS]
    split = []                                         # o entitate NER nu traversează linii (ex. „Batran\n\nMircea" = două intrări)
    for it in items:
        if it["type"] in REGEX_TYPES or "\n" not in text[it["start"]:it["end"]]: split.append(it); continue
        for m in re.finditer(r"[^\n]+", text[it["start"]:it["end"]]):
            s, e = it["start"] + m.start(), it["start"] + m.end()
            if text[s:e].strip(): split.append(dict(it, start=s, end=e))
    items = split
    for it in items:                                   # NER: extinde la limitele cuvântului
        if it["type"] not in REGEX_TYPES:
            while it["start"] > 0 and text[it["start"]-1].isalnum() and text[it["start"]].isalnum(): it["start"] -= 1
            while it["end"] < len(text) and text[it["end"]].isalnum() and text[it["end"]-1].isalnum(): it["end"] += 1
    for it in items:                                   # „data de 01.12.2026" -> doar data
        if it["type"] == "DATE_TIME":
            m = re.match(r"^(?:la\s+)?(?:data(?:\s+de)?|din|pe)\s+(?=\d)", text[it["start"]:it["end"]], re.I)
            if m: it["start"] += m.end()
    for it in items:                                   # curățare nume: scoate titluri / cuvinte-stop
        if it["type"] == "PERSON":
            m = TITLES.match(text[it["start"]:it["end"]])
            if m: it["start"] += m.end()
        it["text"] = text[it["start"]:it["end"]]
    items = [i for i in items if i["end"] > i["start"] and i["score"] >= config.MIN_SCORE
             and not (i["type"] == "PERSON" and i["text"].strip(" ,.").lower() in STOP_PERSON)]
    merged = []                                        # același tip + suprapunere -> unul
    for it in sorted(items, key=lambda i: (i["type"], i["start"])):
        if merged and merged[-1]["type"] == it["type"] and it["start"] <= merged[-1]["end"]:
            m = merged[-1]; m["end"] = max(m["end"], it["end"]); m["score"] = max(m["score"], it["score"])
        else: merged.append(dict(it))
    keep = []                                          # tipuri diferite suprapuse: regex validat > NER, apoi scor
    for it in sorted(merged, key=lambda i: (i["type"] not in REGEX_TYPES, -i["score"], -(i["end"] - i["start"]))):
        if all(it["end"] <= k["start"] or it["start"] >= k["end"] for k in keep): keep.append(it)
    for k in keep: k["text"] = text[k["start"]:k["end"]]; k["label"] = config.ENTITY_LABELS[k["type"]]
    return sorted(keep, key=lambda i: i["start"])

def replace_entities(text, ents):
    for e in sorted(ents, key=lambda e: -e["start"]): text = text[:e["start"]] + e["label"] + text[e["end"]:]
    return text

def anonymize_text(text):
    """Text -> dict(entities, anonymized)."""
    ents = analyze_text(text); return dict(entities=ents, anonymized=replace_entities(text, ents))

def entity_boxes(block, ent, key="box"):
    """Pozițiile entității în pagină (o casetă pe linie), din casetele cuvintelor. Doar informație; imaginea nu se modifică."""
    per = {}
    for w in block["words"]:
        a, b = max(ent["start"], w["start"]), min(ent["end"], w["end"])
        if a >= b: continue
        if b < w["end"]: b = min(w["end"], b + 1)
        x0, y0, x1, y1 = w.get(key, w["box"]); n = max(1, w["end"] - w["start"]); W = x1 - x0
        pd = 0.06 * W if block.get("align") == "proportional" else 0
        bx = [x0 + W * (a - w["start"]) / n - pd, y0, x0 + W * (b - w["start"]) / n + pd, y1]
        cur = per.setdefault(w["line"], bx)
        cur[0], cur[1], cur[2], cur[3] = min(cur[0], bx[0]), min(cur[1], bx[1]), max(cur[2], bx[2]), max(cur[3], bx[3])
    return [[int(v) for v in b] for _, b in sorted(per.items())]

def analyze_doc(doc):
    """Structura OXR -> listă de entități cu bloc, pagină și poziții."""
    ents = []
    for pg in doc["pages"]:
        for b in pg["blocks"]:
            if b["kind"] == "nontext":
                ents.append(dict(page=pg["page"], block=b["id"], type=b["type"], kind="nontext", label=config.NONTEXT_LABELS.get(b["type"], "<IMAGINE>"), boxes=[b["box"]], text="", score=b["layout_score"]))
                continue
            for e in analyze_text(b["text"]):
                ents.append(dict(page=pg["page"], block=b["id"], type=e["type"], kind="text", label=e["label"], text=e["text"],
                                 start=e["start"], end=e["end"], score=e["score"], align=b["align"], boxes=entity_boxes(b, e), boxes_ds=entity_boxes(b, e, "box_ds")))
    return ents

def run_text(text, out_dir=None):
    t0 = time.time(); r = anonymize_text(text); r["timing"] = dict(total_s=round(time.time() - t0, 2))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); common.save_json(r, os.path.join(out_dir, "entities.json"))
        open(os.path.join(out_dir, "anonymized.txt"), "w", encoding="utf-8").write(r["anonymized"])
    return r

def run_doc(doc, out_dir=None):
    import document
    t0 = time.time(); ents = analyze_doc(doc); md = document.to_markdown(doc, ents)
    r = dict(entities=ents, anonymized=md, timing=dict(total_s=round(time.time() - t0, 2)))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True); common.save_json(dict(entities=ents, timing=r["timing"]), os.path.join(out_dir, "entities.json"))
        open(os.path.join(out_dir, "anonymized.md"), "w", encoding="utf-8").write(md)
    return r

def run(input_path, out_dir):
    if input_path.lower().endswith(".json"): return run_doc(common.load_json(input_path), out_dir)
    return run_text(open(input_path, encoding="utf-8").read(), out_dir)

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])["timing"]))
