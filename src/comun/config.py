"""Configurare comună: căi, etichete, praguri, regex-uri și liste de cuvinte pentru detecție (tot ce se poate edita e aici)."""
import re
import os

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)

MODELS = os.path.join(ROOT, "models")

# Modelele nu sunt în repo: se pun în models/ sau se indică prin variabile de mediu.
OXR_MLX = os.environ.get("OXR_MLX_DIR", os.path.join(MODELS, "OXR_mlx"))
LAYOUT_DIR = os.path.join(OXR_MLX, "layout")
LAYOUT_WEIGHTS = os.path.join(LAYOUT_DIR, "weights", "last.pth")
MLX_MODEL = os.path.join(OXR_MLX, "models", "OXR-1.0-mlx-bf16")
BERT_NER_MODEL = os.environ.get("BERT_NER_DIR", os.path.join(MODELS, "models_ner", "bert-base-romanian-ner"))

# tip entitate -> etichetă din textul anonimizat (editabil)
ENTITY_LABELS = {
    "PERSON": "<NUME>",
    "LOCATION": "<LOCAȚIE>",
    "ORGANIZATION": "<ORGANIZAȚIE>",
    "DATE_TIME": "<DATĂ>",
    "PHONE_NUMBER": "<TELEFON>",
    "EMAIL_ADDRESS": "<EMAIL>",
    "RO_CNP": "<CNP>",
    "IBAN_CODE": "<IBAN>",
    "CREDIT_CARD": "<CARD>",
    "RO_CI": "<SERIE_CI>",
    "ADDRESS": "<ADRESĂ>",
    "POSTAL_CODE": "<COD_POȘTAL>",
}

# blocuri nețextuale din layout -> marcaj în fișierul editabil
NONTEXT_LABELS = {"Stamp": "<ȘTAMPILĂ>", "Picture": "<IMAGINE/SEMNĂTURĂ>"}

MIN_SCORE = 0.5           # prag minim pentru o entitate
LAYOUT_MIN_SCORE = 0.3    # prag minim pentru casetele de layout
PDF_DPI = 200
MAX_PAGES = 50            # limită pagini PDF
MAX_PIXELS = 25_000_000   # limită pixeli pe pagină (peste: se micșorează randarea)


# --- detecție: Presidio + BERT ---

# titluri tăiate din începutul unei persoane și cuvinte de formular care nu sunt nume
TITLES = re.compile(r"^(subsemnatul|subsemnata|domnul|doamna|dl\.?|dna\.?|dumnealui)\s+", re.I)
STOP_PERSON = {"martori", "martor", "reprezentant", "angajați", "angajat", "subsemnatul", "subsemnata",
               "declarant", "petent", "semnătura", "posesor", "titular"}
DATE_PREFIX = re.compile(r"^(?:la\s+)?(?:data(?:\s+de)?|din|pe)\s+(?=\d)", re.I)
REGEX_TYPES = {"RO_CNP", "IBAN_CODE", "PHONE_NUMBER", "CREDIT_CARD", "RO_CI", "EMAIL_ADDRESS", "ADDRESS", "POSTAL_CODE"}

# CNP
CNP_COUNTIES = set(range(1, 47)) | {51, 52, 70}
CNP_CENTURY = {1: 1900, 2: 1900, 3: 1800, 4: 1800, 5: 2000, 6: 2000}
CNP_WEIGHTS = [2, 7, 9, 1, 4, 6, 3, 5, 8, 2, 7, 9]

# cuvinte de context (căutate lângă entitate)
CTX_CNP = ["cnp", "cod numeric personal", "act de identitate", "buletin", "carte de identitate"]
CTX_TEL = ["telefon", "tel", "mobil", "contact", "gsm"]
CTX_POSTAL = ["cod postal", "cod poștal", "cod poştal", "cp", "adresa", "adresă"]

# regex-uri
RE_CNP = re.compile(r"(?<!\d)[1-8]\d{12}(?!\d)")
RE_IBAN = re.compile(r"\bRO\d{2}\s?[A-Z]{4}(?:\s?[\dA-Z]{4}){4}\b")
RE_PHONE = re.compile(r"(?<![\d\w])(?:\+40|0040|0)\s?[237]\d{2}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)")
RE_PHONE_CONTEXT = re.compile(r"(?<![\d\w])0\d{3}[\s.\-]?\d{3}[\s.\-]?\d{3}(?!\d)")
RE_CARD = re.compile(r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)")
RE_POSTAL = re.compile(r"(?<!\d)\d{6}(?!\d)")
RE_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
FORM_FIELD = re.compile(
    r"\b(?:prenume(?:le)?|nume(?:le)?(?:\s+(?:și|si)\s+prenume(?:le)?)?)[ \t]*:[ \t]*"
    r"([^\W\d_][\w'’\-]*(?:[ \t]+(?!(?:prenume|nume)\b)[^\W\d_][\w'’\-]*){0,3})", re.I)
COMPANY = re.compile(r"\b(?:SRL|SA|SC|S\.C\.|PFA|ONG)\b")
CI_SERIES = re.compile(r"\b(?:seria|serie|CI|C\.I\.|BI)\s*:?\s*([A-Z]{2})\s*,?\s*(?:nr\.?|nr|număr(?:ul)?)?\s*:?\s*(\d{6})\b", re.I)
STREET = re.compile(
    r"\b(?:Str\.?|Strada|Bd\.?|Bdul|Bulevardul|Calea|Aleea|(?:[SȘŞ]|S[̧̦])oseaua|Splaiul|"
    r"Pia(?:[TȚŢ]|T[̧̦])a|Intrarea)\s+[^\W\d_](?:[̀-ͯ])?(?:[^\W_]|[̀-ͯ .'-]){1,60}?\s+"
    r"(?:nr\.?\s*)?\d{1,5}[A-Za-z]?\b", re.I)

# BERT NER
BERT_MAP = {"PERSON": "PERSON", "GPE": "LOCATION", "LOC": "LOCATION", "FACILITY": "LOCATION",
            "ORG": "ORGANIZATION", "DATETIME": "DATE_TIME"}
BERT_LABELS = ["O", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG", "B-GPE", "I-GPE", "B-LOC", "I-LOC",
               "B-NAT_REL_POL", "I-NAT_REL_POL", "B-EVENT", "I-EVENT", "B-LANGUAGE", "I-LANGUAGE",
               "B-WORK_OF_ART", "I-WORK_OF_ART", "B-DATETIME", "I-DATETIME", "B-PERIOD", "I-PERIOD",
               "B-MONEY", "I-MONEY", "B-QUANTITY", "I-QUANTITY", "B-NUMERIC", "I-NUMERIC",
               "B-ORDINAL", "I-ORDINAL", "B-FACILITY", "I-FACILITY"]
BERT_CHUNK = 1200    # caractere pe bucată (limita de 512 tokeni)
