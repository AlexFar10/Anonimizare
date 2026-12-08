"""Recognizere românești pentru Presidio: regex cu validare (CNP, telefon, adrese etc.) + BERT NER."""
import datetime
import re

from presidio_analyzer import EntityRecognizer, RecognizerResult

CNP_COUNTIES = set(range(1, 47)) | {51, 52, 70}
CNP_CENTURY = {1: 1900, 2: 1900, 3: 1800, 4: 1800, 5: 2000, 6: 2000}
CNP_WEIGHTS = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]

CTX_CNP = ["cnp", "cod numeric personal", "act de identitate", "buletin", "carte de identitate"]
CTX_TEL = ["telefon", "tel", "mobil", "contact", "gsm"]
CTX_POSTAL = ["cod postal", "cod poștal", "cod poştal", "cp", "adresa", "adresă"]


# --- validări ---

def cnp_ok(c):
    """Cifra de control a CNP-ului."""
    s = sum(int(a) * b for a, b in zip(c[:12], CNP_WEIGHTS)) % 11
    return int(c[12]) == (1 if s == 10 else s)


def cnp_structure_ok(c):
    """Dată reală (nu în viitor), județ valid, număr de ordine diferit de 000."""
    n = [int(x) for x in c]
    month, day = n[3] * 10 + n[4], n[5] * 10 + n[6]
    year = n[1] * 10 + n[2]
    try:
        if n[0] in CNP_CENTURY:
            if datetime.date(CNP_CENTURY[n[0]] + year, month, day) > datetime.date.today():
                return False
        elif n[0] in (7, 8):    # rezidenți străini: secolul nu e codat, verificăm doar luna și ziua
            datetime.date(2000 + year, month, day)
        else:
            return False
    except ValueError:
        return False
    return (n[7] * 10 + n[8]) in CNP_COUNTIES and (n[9] * 100 + n[10] * 10 + n[11]) != 0


def cnp_strict(c):
    return cnp_ok(c) and cnp_structure_ok(c)


def luhn_ok(digits):
    total, alternate = 0, False
    for ch in reversed(digits):
        n = int(ch)
        if alternate:
            n = n * 2 - 9 if n * 2 > 9 else n * 2
        total += n
        alternate = not alternate
    return total % 10 == 0


def iban_ok(iban):
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def near_ctx(text, start, end, words, before=40, after=15):
    """Există un cuvânt de context lângă entitate?"""
    around = text[max(0, start - before):start].lower() + " " + text[end:end + after].lower()
    return any(w in around for w in words)


# --- regex ---

FORM_FIELD = re.compile(
    r"\b(?:prenume(?:le)?|nume(?:le)?(?:\s+(?:și|si)\s+prenume(?:le)?)?)[ \t]*:[ \t]*"
    r"([^\W\d_][\w'’\-]*(?:[ \t]+(?!(?:prenume|nume)\b)[^\W\d_][\w'’\-]*){0,3})", re.I)
COMPANY = re.compile(r"\b(?:SRL|SA|SC|S\.C\.|PFA|ONG)\b")
CI_SERIES = re.compile(r"\b(?:seria|serie|CI|C\.I\.|BI)\s*:?\s*([A-Z]{2})\s*,?\s*(?:nr\.?|nr|număr(?:ul)?)?\s*:?\s*(\d{6})\b", re.I)
STREET = re.compile(
    r"\b(?:Str\.?|Strada|Bd\.?|Bdul|Bulevardul|Calea|Aleea|(?:[SȘŞ]|S[̧̦])oseaua|Splaiul|"
    r"Pia(?:[TȚŢ]|T[̧̦])a|Intrarea)\s+[^\W\d_](?:[̀-ͯ])?(?:[^\W_]|[̀-ͯ .'-]){1,60}?\s+"
    r"(?:nr\.?\s*)?\d{1,5}[A-Za-z]?\b", re.I)


class RegexRO(EntityRecognizer):
    """Un recognizer cu mai multe pattern-uri validate."""

    def __init__(self):
        super().__init__(
            supported_entities=["PERSON", "RO_CNP", "IBAN_CODE", "PHONE_NUMBER", "CREDIT_CARD",
                                "RO_CI", "EMAIL_ADDRESS", "ADDRESS", "POSTAL_CODE"],
            name="RegexRO", supported_language="ro")

    def load(self):
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        out = []
        for find in (self._cnp, self._iban, self._phone, self._phone_with_context, self._form_names,
                     self._card, self._ci, self._address, self._postal_code, self._email):
            out += find(text)
        return out

    @staticmethod
    def _result(entity, match, score, group=0):
        return RecognizerResult(entity, match.start(group), match.end(group), score)

    def _cnp(self, text):
        out = []
        for m in re.finditer(r"(?<!\d)[1-8]\d{12}(?!\d)", text):
            cnp = m.group()
            ctx = near_ctx(text, m.start(), m.end(), CTX_CNP)
            if cnp_strict(cnp):
                out.append(self._result("RO_CNP", m, 1.0 if ctx else 0.95))
            elif cnp_structure_ok(cnp):         # cifră de control greșită: probabil eroare OCR
                out.append(self._result("RO_CNP", m, 0.8 if ctx else 0.6))
            elif ctx and 1 <= int(cnp[3:5]) <= 12:
                out.append(self._result("RO_CNP", m, 0.6))
        return out

    def _iban(self, text):
        out = []
        for m in re.finditer(r"\bRO\d{2}\s?[A-Z]{4}(?:\s?[\dA-Z]{4}){4}\b", text):
            valid = iban_ok(re.sub(r"\s", "", m.group()))
            out.append(self._result("IBAN_CODE", m, 1.0 if valid else 0.6))
        return out

    def _phone(self, text):
        out = []
        for m in re.finditer(r"(?<![\d\w])(?:\+40|0040|0)\s?[237]\d{2}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)", text):
            ctx = near_ctx(text, m.start(), m.end(), CTX_TEL, 15, 0)
            out.append(self._result("PHONE_NUMBER", m, 0.95 if ctx else 0.85))
        return out

    def _phone_with_context(self, text):
        """Cu cuvânt de context („telefon 0987…") se acceptă orice număr de 10 cifre care începe cu 0."""
        return [self._result("PHONE_NUMBER", m, 0.8)
                for m in re.finditer(r"(?<![\d\w])0\d{3}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)", text)
                if near_ctx(text, m.start(), m.end(), CTX_TEL, 25, 0)]

    def _form_names(self, text):
        """Câmpuri de formular: „Nume: Mircea", „Prenume: Batran", „Nume și prenume: Ion Popescu"."""
        return [self._result("PERSON", m, 0.85, 1)
                for m in FORM_FIELD.finditer(text) if not COMPANY.search(m.group(1))]

    def _card(self, text):
        out = []
        for m in re.finditer(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)", text):
            digits = re.sub(r"\D", "", m.group())
            looks_like_cnp = len(digits) == 13 and digits[0] in "12345678" and cnp_ok(digits)
            if 13 <= len(digits) <= 19 and luhn_ok(digits) and not looks_like_cnp:
                out.append(self._result("CREDIT_CARD", m, 0.9))
        return out

    def _ci(self, text):
        return [self._result("RO_CI", m, 0.85) for m in CI_SERIES.finditer(text)]

    def _address(self, text):
        return [self._result("ADDRESS", m, 0.85) for m in STREET.finditer(text)]

    def _postal_code(self, text):
        """Cod poștal: 6 cifre, doar cu cuvânt de context."""
        return [self._result("POSTAL_CODE", m, 0.7)
                for m in re.finditer(r"(?<!\d)\d{6}(?!\d)", text)
                if near_ctx(text, m.start(), m.end(), CTX_POSTAL, 18, 0)]

    def _email(self, text):
        return [self._result("EMAIL_ADDRESS", m, 1.0) for m in re.finditer(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+", text)]


# --- BERT NER ---

BERT_MAP = {"PERSON": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION", "FACILITY": "LOCATION",
            "ORG": "ORGANIZATION", "DATETIME": "DATE_TIME"}
BERT_LABELS = ["O", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG", "B-GPE", "I-GPE", "B-LOC", "I-LOC",
               "B-NAT_REL_POL", "I-NAT_REL_POL", "B-EVENT", "I-EVENT", "B-LANGUAGE", "I-LANGUAGE",
               "B-WORK_OF_ART", "I-WORK_OF_ART", "B-DATETIME", "I-DATETIME", "B-PERIOD", "I-PERIOD",
               "B-MONEY", "I-MONEY", "B-QUANTITY", "I-QUANTITY", "B-NUMERIC", "I-NUMERIC",
               "B-ORDINAL", "I-ORDINAL", "B-FACILITY", "I-FACILITY"]
CHUNK = 1200    # caractere pe bucată (limita de 512 tokeni)


class BertNerRO(EntityRecognizer):
    def __init__(self, path):
        self.path = path
        super().__init__(supported_entities=sorted(set(BERT_MAP.values())), name="BertNerRO", supported_language="ro")

    def load(self):
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(self.path)
        model = AutoModelForTokenClassification.from_pretrained(self.path)
        model.config.id2label = dict(enumerate(BERT_LABELS))
        model.config.label2id = {label: i for i, label in enumerate(BERT_LABELS)}
        self.pipe = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

    def analyze(self, text, entities, nlp_artifacts=None):
        out, pos = [], 0
        while pos < len(text):
            end = min(len(text), pos + CHUNK)
            if end < len(text) and " " in text[pos:end]:
                end = pos + text[pos:end].rfind(" ")
            for e in self.pipe(text[pos:end]):
                entity = BERT_MAP.get(e["entity_group"])
                if entity:
                    out.append(RecognizerResult(entity, pos + e["start"], pos + e["end"], float(e["score"])))
            pos = max(end, pos + 1)
        return out
