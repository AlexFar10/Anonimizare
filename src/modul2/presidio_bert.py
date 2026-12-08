"""Modul 2 – Presidio cu BERT: text (sau oxr.json) -> entități + text anonimizat.

Recognizere: bert-base-romanian-ner (nume, locații, organizații, date) + regex românești validate.
Folosire: python presidio_bert.py input.(txt|md|json) out_dir   (json = oxr.json din modulul 1)
Ieșire: entities.json și anonymized.txt (anonymized.md pentru oxr.json).
"""
import json
import logging
import os
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.extend(d.path for d in os.scandir(SRC) if d.is_dir() and d.name != "__pycache__")

import common
import config

TITLES = re.compile(r"^(subsemnatul|subsemnata|domnul|doamna|dl\.?|dna\.?|dumnealui)\s+", re.I)
STOP_PERSON = {"martori", "martor", "reprezentant", "angajați", "angajat", "subsemnatul", "subsemnata",
               "declarant", "petent", "semnătura", "posesor", "titular"}
REGEX_TYPES = {"RO_CNP", "IBAN_CODE", "PHONE_NUMBER", "CREDIT_CARD", "RO_CI", "EMAIL_ADDRESS", "ADDRESS", "POSTAL_CODE"}
DATE_PREFIX = re.compile(r"^(?:la\s+)?(?:data(?:\s+de)?|din|pe)\s+(?=\d)", re.I)

_engine = None


def get_engine():
    """AnalyzerEngine Presidio doar cu BERT + regex (fără modele spaCy)."""
    global _engine
    if _engine:
        return _engine

    from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
    from presidio_analyzer.nlp_engine import NoOpNlpEngine

    from recognizers import BertNerRO, RegexRO

    registry = RecognizerRegistry(supported_languages=["ro"])
    registry.add_recognizer(RegexRO())
    registry.add_recognizer(BertNerRO(config.BERT_NER_MODEL))

    nlp = NoOpNlpEngine(models=[{"lang_code": "ro", "model_name": "none"}])
    _engine = AnalyzerEngine(nlp_engine=nlp, registry=registry, supported_languages=["ro"])
    return _engine


# --- text -> entități ---

def analyze_text(text):
    """-> [dict(type, start, end, score, text, label)] după curățare și rezolvarea suprapunerilor."""
    results = get_engine().analyze(text=text, language="ro", score_threshold=0.0)
    items = [dict(type=r.entity_type, start=r.start, end=r.end, score=round(float(r.score), 3))
             for r in results if r.entity_type in config.ENTITY_LABELS]

    items = _split_on_newlines(items, text)
    _extend_to_word_boundaries(items, text)
    _strip_date_prefix(items, text)
    _strip_person_titles(items, text)

    items = [i for i in items
             if i["end"] > i["start"] and i["score"] >= config.MIN_SCORE
             and not (i["type"] == "PERSON" and i["text"].strip(" ,.").lower() in STOP_PERSON)]

    keep = _resolve_overlaps(_merge_same_type(items))
    for item in keep:
        item["text"] = text[item["start"]:item["end"]]
        item["label"] = config.ENTITY_LABELS[item["type"]]
    return sorted(keep, key=lambda i: i["start"])


def _split_on_newlines(items, text):
    """O entitate NER nu traversează linii (ex. „Batran\\n\\nMircea" = două intrări)."""
    out = []
    for item in items:
        span = text[item["start"]:item["end"]]
        if item["type"] in REGEX_TYPES or "\n" not in span:
            out.append(item)
            continue
        for m in re.finditer(r"[^\n]+", span):
            start, end = item["start"] + m.start(), item["start"] + m.end()
            if text[start:end].strip():
                out.append(dict(item, start=start, end=end))
    return out


def _extend_to_word_boundaries(items, text):
    """Entitățile NER se extind la limitele cuvântului."""
    for item in items:
        if item["type"] in REGEX_TYPES:
            continue
        while item["start"] > 0 and text[item["start"] - 1].isalnum() and text[item["start"]].isalnum():
            item["start"] -= 1
        while item["end"] < len(text) and text[item["end"]].isalnum() and text[item["end"] - 1].isalnum():
            item["end"] += 1


def _strip_date_prefix(items, text):
    """„data de 01.12.2026" -> doar data."""
    for item in items:
        if item["type"] == "DATE_TIME":
            m = DATE_PREFIX.match(text[item["start"]:item["end"]])
            if m:
                item["start"] += m.end()


def _strip_person_titles(items, text):
    """Scoate „Subsemnatul", „Domnul" etc. din nume și completează textul entității."""
    for item in items:
        if item["type"] == "PERSON":
            m = TITLES.match(text[item["start"]:item["end"]])
            if m:
                item["start"] += m.end()
        item["text"] = text[item["start"]:item["end"]]


def _merge_same_type(items):
    """Același tip + suprapunere -> o singură entitate."""
    merged = []
    for item in sorted(items, key=lambda i: (i["type"], i["start"])):
        last = merged[-1] if merged else None
        if last and last["type"] == item["type"] and item["start"] <= last["end"]:
            last["end"] = max(last["end"], item["end"])
            last["score"] = max(last["score"], item["score"])
        else:
            merged.append(dict(item))
    return merged


def _resolve_overlaps(items):
    """Tipuri diferite suprapuse: regex validat > NER, apoi scorul mai mare, apoi lungimea."""
    keep = []
    for item in sorted(items, key=lambda i: (i["type"] not in REGEX_TYPES, -i["score"], -(i["end"] - i["start"]))):
        if all(item["end"] <= k["start"] or item["start"] >= k["end"] for k in keep):
            keep.append(item)
    return keep


def replace_entities(text, entities):
    for e in sorted(entities, key=lambda e: -e["start"]):
        text = text[:e["start"]] + e["label"] + text[e["end"]:]
    return text


def anonymize_text(text):
    """Text -> dict(entities, anonymized)."""
    entities = analyze_text(text)
    return dict(entities=entities, anonymized=replace_entities(text, entities))


# --- document OXR -> entități cu poziții ---

def entity_boxes(block, entity, key="box"):
    """Pozițiile entității în pagină (o casetă pe linie), din casetele cuvintelor. Doar informație."""
    per_line = {}
    for word in block["words"]:
        a, b = max(entity["start"], word["start"]), min(entity["end"], word["end"])
        if a >= b:
            continue
        if b < word["end"]:
            b = min(word["end"], b + 1)

        x0, y0, x1, y1 = word.get(key, word["box"])
        chars = max(1, word["end"] - word["start"])
        width = x1 - x0
        pad = 0.06 * width if block.get("align") == "proportional" else 0
        box = [x0 + width * (a - word["start"]) / chars - pad, y0,
               x0 + width * (b - word["start"]) / chars + pad, y1]

        current = per_line.setdefault(word["line"], box)
        current[0], current[1] = min(current[0], box[0]), min(current[1], box[1])
        current[2], current[3] = max(current[2], box[2]), max(current[3], box[3])
    return [[int(v) for v in box] for _, box in sorted(per_line.items())]


def analyze_doc(doc):
    """Structura OXR -> entități cu bloc, pagină și poziții."""
    entities = []
    for page in doc["pages"]:
        for block in page["blocks"]:
            if block["kind"] == "nontext":
                entities.append(_nontext_entity(page, block))
                continue
            for e in analyze_text(block["text"]):
                entities.append(dict(
                    page=page["page"], block=block["id"], type=e["type"], kind="text", label=e["label"],
                    text=e["text"], start=e["start"], end=e["end"], score=e["score"], align=block["align"],
                    boxes=entity_boxes(block, e), boxes_ds=entity_boxes(block, e, "box_ds")))
    return entities


def _nontext_entity(page, block):
    return dict(page=page["page"], block=block["id"], type=block["type"], kind="nontext",
                label=config.NONTEXT_LABELS.get(block["type"], "<IMAGINE>"),
                boxes=[block["box"]], text="", score=block["layout_score"])


# --- rulare ---

def run_text(text, out_dir=None):
    start = time.time()
    result = anonymize_text(text)
    result["timing"] = dict(total_s=round(time.time() - start, 2))
    if out_dir:
        _write(out_dir, "entities.json", result, "anonymized.txt", result["anonymized"])
    return result


def run_doc(doc, out_dir=None):
    import document

    start = time.time()
    entities = analyze_doc(doc)
    markdown = document.to_markdown(doc, entities)
    result = dict(entities=entities, anonymized=markdown, timing=dict(total_s=round(time.time() - start, 2)))
    if out_dir:
        _write(out_dir, "entities.json", dict(entities=entities, timing=result["timing"]), "anonymized.md", markdown)
    return result


def _write(out_dir, json_name, data, text_name, text):
    os.makedirs(out_dir, exist_ok=True)
    common.save_json(data, os.path.join(out_dir, json_name))
    with open(os.path.join(out_dir, text_name), "w", encoding="utf-8") as f:
        f.write(text)


def run(input_path, out_dir):
    if input_path.lower().endswith(".json"):
        return run_doc(common.load_json(input_path), out_dir)
    with open(input_path, encoding="utf-8") as f:
        return run_text(f.read(), out_dir)


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])["timing"]))
