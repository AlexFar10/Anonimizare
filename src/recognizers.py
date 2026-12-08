"""Recognizere românești pentru Presidio: regex cu validare (CNP strict, telefon cu context,
adrese, cod poștal etc.) + BERT NER (RONEC). Fără spaCy, fără OpenMed."""
import re
from presidio_analyzer import EntityRecognizer, RecognizerResult

def cnp_ok(c):
    w = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]; s = sum(int(a) * b for a, b in zip(c[:12], w)) % 11
    return int(c[12]) == (1 if s == 10 else s)

# --- validare CNP strict (dată reală, județ valid, nr. de ordine != 000) ---
import datetime as _dt
CNP_COUNTIES = set(range(1, 47)) | {51, 52, 70}
CNP_CENTURY = {1: 1900, 2: 1900, 3: 1800, 4: 1800, 5: 2000, 6: 2000}

def cnp_strict(c):
    """Cifră de control + dată reală (nu în viitor) + județ valid + nr. de ordine != 000."""
    if not cnp_ok(c): return False
    return cnp_structure_ok(c)

def cnp_structure_ok(c):
    n = [int(x) for x in c]
    # 7/8 = rezidenți străini: data din CNP e reală, dar secolul nu e codat -> verificăm doar luna/ziua
    try:
        if n[0] in CNP_CENTURY: 
            if _dt.date(CNP_CENTURY[n[0]] + n[1]*10 + n[2], n[3]*10 + n[4], n[5]*10 + n[6]) > _dt.date.today(): return False
        elif n[0] in (7, 8): _dt.date(2000 + n[1]*10 + n[2], n[3]*10 + n[4], n[5]*10 + n[6])
        else: return False
    except ValueError: return False
    return (n[7]*10 + n[8]) in CNP_COUNTIES and (n[9]*100 + n[10]*10 + n[11]) != 0

def near_ctx(text, start, end, words, before=40, after=15):
    """Cuvinte de context lângă entitate (ca în OpenMed: context_words + context_boost)."""
    w = text[max(0, start - before):start].lower() + " " + text[end:end + after].lower()
    return any(x in w for x in words)

CTX_CNP = ["cnp", "cod numeric personal", "act de identitate", "buletin", "carte de identitate"]
CTX_TEL = ["telefon", "tel", "mobil", "contact", "gsm"]
CTX_POSTAL = ["cod postal", "cod poștal", "cod poştal", "cp", "adresa", "adresă"]

def luhn_ok(d):
    s, alt = 0, False
    for ch in reversed(d):
        n = int(ch)
        if alt: n = n * 2 - 9 if n * 2 > 9 else n * 2
        s += n; alt = not alt
    return s % 10 == 0

def iban_ok(i):
    r = i[4:] + i[:4]; n = "".join(str(int(c, 36)) for c in r)
    return int(n) % 97 == 1

class RegexRO(EntityRecognizer):
    """Un singur recognizer cu mai multe pattern-uri validate."""
    def __init__(self):
        super().__init__(supported_entities=["PERSON", "RO_CNP", "IBAN_CODE", "PHONE_NUMBER", "CREDIT_CARD", "RO_CI", "EMAIL_ADDRESS", "ADDRESS", "POSTAL_CODE"],
                         name="RegexRO", supported_language="ro")
    def load(self): pass
    def analyze(self, text, entities, nlp_artifacts=None):
        out = []
        def add(t, m, sc, g=0): out.append(RecognizerResult(t, m.start(g), m.end(g), sc))
        for m in re.finditer(r"(?<!\d)[1-8]\d{12}(?!\d)", text):
            c = m.group(); ctx = near_ctx(text, m.start(), m.end(), CTX_CNP)
            if cnp_strict(c): add("RO_CNP", m, 1.0 if ctx else 0.95)
            elif cnp_structure_ok(c): add("RO_CNP", m, 0.8 if ctx else 0.6)    # control greșit: probabil eroare OCR
            elif ctx and 1 <= int(c[3:5]) <= 12: add("RO_CNP", m, 0.6)        # doar cu cuvânt de context
        for m in re.finditer(r"\bRO\d{2}\s?[A-Z]{4}(?:\s?[\dA-Z]{4}){4}\b", text):
            add("IBAN_CODE", m, 1.0 if iban_ok(re.sub(r"\s", "", m.group())) else 0.6)
        for m in re.finditer(r"(?<![\d\w])(?:\+40|0040|0)\s?[237]\d{2}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)", text):
            add("PHONE_NUMBER", m, 0.95 if near_ctx(text, m.start(), m.end(), CTX_TEL, 15, 0) else 0.85)
        # telefon cu cuvânt de context (ex. „telefon 0987…"): acceptă orice număr de 10 cifre care începe cu 0, nu doar prefixe românești valide
        for m in re.finditer(r"(?<![\d\w])0\d{3}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)", text):
            if near_ctx(text, m.start(), m.end(), CTX_TEL, 25, 0): add("PHONE_NUMBER", m, 0.8)
        # câmpuri de formular: „Nume: Mircea", „Prenume: Batran", „Nume și prenume: Ion Popescu"
        for m in re.finditer(r"\b(?:prenume(?:le)?|nume(?:le)?(?:\s+(?:și|si)\s+prenume(?:le)?)?)[ \t]*:[ \t]*"
                             r"([^\W\d_][\w'’\-]*(?:[ \t]+(?!(?:prenume|nume)\b)[^\W\d_][\w'’\-]*){0,3})", text, re.I):
            if not re.search(r"\b(?:SRL|SA|SC|S\.C\.|PFA|ONG)\b", m.group(1)): add("PERSON", m, 0.85, 1)
        for m in re.finditer(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)", text):
            d = re.sub(r"\D", "", m.group())
            if 13 <= len(d) <= 19 and luhn_ok(d) and not (len(d) == 13 and d[0] in "12345678" and cnp_ok(d)): add("CREDIT_CARD", m, 0.9)
        for m in re.finditer(r"\b(?:seria|serie|CI|C\.I\.|BI)\s*:?\s*([A-Z]{2})\s*,?\s*(?:nr\.?|nr|număr(?:ul)?)?\s*:?\s*(\d{6})\b", text, re.I):
            add("RO_CI", m, 0.85)
        # adrese stradale (adaptat după OpenMed): Str./Bd./Calea/Șoseaua/Aleea/Piața/Intrarea + nume + nr.
        for m in re.finditer(r"\b(?:Str\.?|Strada|Bd\.?|Bdul|Bulevardul|Calea|Aleea|(?:[SȘŞ]|S[\u0326\u0327])oseaua|Splaiul|"
                             r"Pia(?:[TȚŢ]|T[\u0326\u0327])a|Intrarea)\s+[^\W\d_](?:[\u0300-\u036f])?(?:[^\W_]|[\u0300-\u036f .'-]){1,60}?\s+"
                             r"(?:nr\.?\s*)?\d{1,5}[A-Za-z]?\b", text, re.I):
            add("ADDRESS", m, 0.85)
        # cod poștal: 6 cifre, doar cu cuvânt de context
        for m in re.finditer(r"(?<!\d)\d{6}(?!\d)", text):
            if near_ctx(text, m.start(), m.end(), CTX_POSTAL, 18, 0): add("POSTAL_CODE", m, 0.7)
        for m in re.finditer(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+", text):
            add("EMAIL_ADDRESS", m, 1.0)
        return out

BERT_MAP = {"PERSON": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION", "FACILITY": "LOCATION",
            "ORG": "ORGANIZATION", "DATETIME": "DATE_TIME"}
BERT_LABELS = ['O','B-PERSON','I-PERSON','B-ORG','I-ORG','B-GPE','I-GPE','B-LOC','I-LOC','B-NAT_REL_POL','I-NAT_REL_POL','B-EVENT','I-EVENT','B-LANGUAGE','I-LANGUAGE','B-WORK_OF_ART','I-WORK_OF_ART','B-DATETIME','I-DATETIME','B-PERIOD','I-PERIOD','B-MONEY','I-MONEY','B-QUANTITY','I-QUANTITY','B-NUMERIC','I-NUMERIC','B-ORDINAL','I-ORDINAL','B-FACILITY','I-FACILITY']

class BertNerRO(EntityRecognizer):
    def __init__(self, path):
        self.path = path
        super().__init__(supported_entities=sorted(set(BERT_MAP.values())), name="BertNerRO", supported_language="ro")
    def load(self):
        from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
        tok = AutoTokenizer.from_pretrained(self.path); m = AutoModelForTokenClassification.from_pretrained(self.path)
        m.config.id2label = dict(enumerate(BERT_LABELS)); m.config.label2id = {l: i for i, l in enumerate(BERT_LABELS)}
        self.pipe = pipeline("token-classification", model=m, tokenizer=tok, aggregation_strategy="simple")
    def analyze(self, text, entities, nlp_artifacts=None):
        out, pos = [], 0
        while pos < len(text):                       # bucăți ≤1200 caractere (limita de 512 tokeni)
            end = min(len(text), pos + 1200)
            if end < len(text) and " " in text[pos:end]: end = pos + text[pos:end].rfind(" ")
            for e in self.pipe(text[pos:end]):
                t = BERT_MAP.get(e["entity_group"])
                if t: out.append(RecognizerResult(t, pos + e["start"], pos + e["end"], float(e["score"])))
            pos = max(end, pos + 1)
        return out
