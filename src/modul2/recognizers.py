"""Recognizere românești pentru Presidio: regex cu validare (CNP, telefon, adrese etc.) + BERT NER."""
import datetime
import re
from presidio_analyzer import EntityRecognizer, RecognizerResult
from src.comun import config


# --- validări ---

def cnp_ok(c):
    """Cifra de control a CNP-ului."""
    s = sum(int(a) * b for a, b in zip(c[:12], config.CNP_WEIGHTS)) % 11
    return int(c[12]) == (1 if s == 10 else s)


def cnp_structure_ok(c):
    """Dată reală (nu în viitor), județ valid, număr de ordine diferit de 000."""
    n = [int(x) for x in c]
    month, day = n[3] * 10 + n[4], n[5] * 10 + n[6]
    year = n[1] * 10 + n[2]
    try:
        if n[0] in config.CNP_CENTURY:
            if datetime.date(config.CNP_CENTURY[n[0]] + year, month, day) > datetime.date.today():
                return False
        elif n[0] in (7, 8):    # rezidenți străini: secolul nu e codat, verificăm doar luna și ziua
            datetime.date(2000 + year, month, day)
        else:
            return False
    except ValueError:
        return False
    return (n[7] * 10 + n[8]) in config.CNP_COUNTIES and (n[9] * 100 + n[10] * 10 + n[11]) != 0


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


def near_ctx(text, start, end, words, before=config.CTX_WINDOW[0], after=config.CTX_WINDOW[1]):
    """Există un cuvânt de context lângă entitate?"""
    around = text[max(0, start - before):start].lower() + " " + text[end:end + after].lower()
    return any(w in around for w in words)


# --- regex ---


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
        for m in config.RE_CNP.finditer(text):
            cnp = m.group()
            ctx = near_ctx(text, m.start(), m.end(), config.CTX_CNP)
            if cnp_strict(cnp):
                out.append(self._result("RO_CNP", m, config.SCORE_CNP[0] if ctx else config.SCORE_CNP[1]))
            elif cnp_structure_ok(cnp):         # cifră de control greșită: probabil eroare OCR
                out.append(self._result("RO_CNP", m, config.SCORE_CNP_BAD_CHECK[0] if ctx else config.SCORE_CNP_BAD_CHECK[1]))
            elif ctx and 1 <= int(cnp[3:5]) <= 12:
                out.append(self._result("RO_CNP", m, config.SCORE_CNP_CONTEXT_ONLY))
        return out

    def _iban(self, text):
        out = []
        for m in config.RE_IBAN.finditer(text):
            valid = iban_ok(re.sub(r"\s", "", m.group()))
            out.append(self._result("IBAN_CODE", m, config.SCORE_IBAN[0] if valid else config.SCORE_IBAN[1]))
        return out

    def _phone(self, text):
        out = []
        for m in config.RE_PHONE.finditer(text):
            ctx = near_ctx(text, m.start(), m.end(), config.CTX_TEL, *config.CTX_WINDOW_PHONE)
            out.append(self._result("PHONE_NUMBER", m, config.SCORE_PHONE[0] if ctx else config.SCORE_PHONE[1]))
        return out

    def _phone_with_context(self, text):
        """Cu cuvânt de context („telefon 0987…") se acceptă orice număr de 10 cifre care începe cu 0."""
        return [self._result("PHONE_NUMBER", m, config.SCORE_PHONE_CONTEXT)
                for m in config.RE_PHONE_CONTEXT.finditer(text)
                if near_ctx(text, m.start(), m.end(), config.CTX_TEL, *config.CTX_WINDOW_PHONE_LOOSE)]

    def _form_names(self, text):
        """Câmpuri de formular: „Nume: Mircea", „Prenume: Batran", „Nume și prenume: Ion Popescu"."""
        return [self._result("PERSON", m, config.SCORE_FORM_NAME, 1)
                for m in config.FORM_FIELD.finditer(text) if not config.COMPANY.search(m.group(1))]

    def _card(self, text):
        out = []
        for m in config.RE_CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            looks_like_cnp = len(digits) == 13 and digits[0] in "12345678" and cnp_ok(digits)
            if 13 <= len(digits) <= 19 and luhn_ok(digits) and not looks_like_cnp:
                out.append(self._result("CREDIT_CARD", m, config.SCORE_CARD))
        return out

    def _ci(self, text):
        return [self._result("RO_CI", m, config.SCORE_CI) for m in config.CI_SERIES.finditer(text)]

    def _address(self, text):
        return [self._result("ADDRESS", m, config.SCORE_ADDRESS) for m in config.STREET.finditer(text)]

    def _postal_code(self, text):
        """Cod poștal: 6 cifre, doar cu cuvânt de context."""
        return [self._result("POSTAL_CODE", m, config.SCORE_POSTAL)
                for m in config.RE_POSTAL.finditer(text)
                if near_ctx(text, m.start(), m.end(), config.CTX_POSTAL, *config.CTX_WINDOW_POSTAL)]

    def _email(self, text):
        return [self._result("EMAIL_ADDRESS", m, config.SCORE_EMAIL) for m in config.RE_EMAIL.finditer(text)]


# --- BERT NER ---


class BertNerRO(EntityRecognizer):
    def __init__(self, path):
        self.path = path
        super().__init__(supported_entities=sorted(set(config.BERT_MAP.values())), name="BertNerRO", supported_language="ro")

    def load(self):
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(self.path)
        model = AutoModelForTokenClassification.from_pretrained(self.path)
        model.config.id2label = dict(enumerate(config.BERT_LABELS))
        model.config.label2id = {label: i for i, label in enumerate(config.BERT_LABELS)}
        self.pipe = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

    def analyze(self, text, entities, nlp_artifacts=None):
        out, pos = [], 0
        while pos < len(text):
            end = min(len(text), pos + config.BERT_CHUNK)
            if end < len(text) and " " in text[pos:end]:
                end = pos + text[pos:end].rfind(" ")
            for e in self.pipe(text[pos:end]):
                entity = config.BERT_MAP.get(e["entity_group"])
                if entity:
                    out.append(RecognizerResult(entity, pos + e["start"], pos + e["end"], float(e["score"])))
            pos = max(end, pos + 1)
        return out
