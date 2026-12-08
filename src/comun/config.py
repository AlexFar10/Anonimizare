"""Configurare comună: căi, etichete, praguri, regex-uri și liste de cuvinte pentru detecție (tot ce se poate edita e aici)."""
import re
import os

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SRC)

MODELS = os.path.join(ROOT, "models")

# Modelele nu sunt în repo: se pun în models/ sau se indică prin variabile de mediu.
OXR_MLX = os.environ.get("OXR_MLX_DIR", os.path.join(MODELS, "OXR_mlx"))
LAYOUT_DIR = os.path.join(OXR_MLX, "layout")
LAYOUT_DEVICE = "cpu"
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


# --- GUI ---

PAGE_TITLE = "Anonimizare documente"
DOC_TYPES = ["pdf", "png", "jpg", "jpeg"]
MODES = ["1 · OXR", "2 · Presidio cu BERT", "3 · Pipeline complet"]
DEFAULT_MODE = "3 · Pipeline complet"

# previzualizare
BOX_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#800000", "#808000", "#000075"]
FONT_PATHS = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
              "/Library/Fonts/Arial Unicode.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
MD_COLORS = ["red", "orange", "green", "blue", "violet", "gray"]
MD_ESCAPE_CHARS = "\\`*_{}[]()#+-.!|<>~$:&"
BOX_THICKNESS = 3
LABEL_MIN_SIZE = 14       # mărimea etichetei: max(minim, lățimea paginii // divizor)
LABEL_PAGE_DIVISOR = 70


# --- OXR ---

TEXT_PROMPT = "Recognize the content of the image."
BLOCK_PROMPTS = {
    "Formula": "Recognize the formula of the image into KaTex format.",
    "Code Block": "Recognize the code of the image into markdown code format.",
}
NONTEXT_TYPES = {"Picture", "Stamp", "Chemical Structure"}
OCR_MAX_TOKENS = 2048
DUPLICATE_IOU = 0.7           # peste: două casete sunt aceeași regiune
INSIDE_FRACTION = 0.85        # cât din aria unei casete trebuie să fie în alta ca să fie „înăuntru"
INNER_COVERAGE = 0.6          # un bloc mare cu text înăuntru se elimină doar dacă cele mici îi acoperă atât
READING_ROW_HEIGHT = 25       # blocurile din aceeași bandă de atâția pixeli se ordonează stânga -> dreapta
PROPORTIONAL_PAD = 0.06       # marjă la casetele cuvintelor estimate proporțional


# --- aliniere cuvinte ---

GAP_RATIOS = (0.16, 0.12, 0.14, 0.19, 0.22, 0.26, 0.30, 0.10)
BODY_FRACTION = 0.86          # părțile de jos ale rândului (sublinieri, cozi) nu intră în căutarea golurilor
FALLBACK_GAP_RATIO = 0.16
ROW_INK_FRACTION = 0.004      # un rând de pixeli e „rând de text" dacă are atâta cerneală
ROW_MIN_HEIGHT = 3
RED_MIN_DIFF = 14             # cât mai mult roșu decât verde/albastru, ca pixelul să fie roșu
RED_DARK_BELOW = 160
RED_MIN_GRAY = 70
RED_MAX_SHARE = 0.35          # dacă mai mult din cerneală e roșie, roșul e textul însuși și nu se șterge


# --- îndreptare (deskew) ---

DESKEW_MIN_ANGLE = 0.15       # sub acest unghi pagina se consideră dreaptă
SKEW_MAX_ANGLE = 10.0
SKEW_COARSE = 0.5
SKEW_FINE = 0.1
SKEW_WIDTH = 800              # imaginea se micșorează la această lățime pentru estimare
SKEW_MIN_INK = 50
LINE_MAX_ANGLE = 6.0
LINE_MIN_WIDTH_FRAC = 0.15
LINE_MIN_HEIGHT = 8
LINE_MAX_HEIGHT_FRAC = 0.08
LINE_KERNEL = (15, 5, 45)     # (lățime minimă, înălțime, divizor al lățimii paginii) pentru închiderea morfologică
LINE_LIMIT_MARGIN = 0.6       # unghi lipit de limită = nesigur
LINE_MIN_ANCHORS = 3          # sub atâtea rânduri se trece la benzi
LOCAL_MIN_ANGLE = 0.4         # sub acest unghi local nu se face corecție pe rânduri
STRIPS = 8
STRIP_FINE = 0.25
STRIP_MIN_INK = 0.5           # benzile cu mai puțin de jumătate din cerneala mediană se ignoră
WHITE = (255, 255, 255)


# --- scoruri detecție ---

CTX_WINDOW = (40, 15)           # caractere de căutat înainte / după entitate
CTX_WINDOW_PHONE = (15, 0)
CTX_WINDOW_PHONE_LOOSE = (25, 0)
CTX_WINDOW_POSTAL = (18, 0)
SCORE_CNP = (1.0, 0.95)         # valid: (cu context, fără)
SCORE_CNP_BAD_CHECK = (0.8, 0.6)    # structură bună, cifră de control greșită
SCORE_CNP_CONTEXT_ONLY = 0.6
SCORE_IBAN = (1.0, 0.6)         # (valid, nevalid)
SCORE_PHONE = (0.95, 0.85)      # (cu context, fără)
SCORE_PHONE_CONTEXT = 0.8
SCORE_FORM_NAME = 0.85
SCORE_CARD = 0.9
SCORE_CI = 0.85
SCORE_ADDRESS = 0.85
SCORE_POSTAL = 0.7
SCORE_EMAIL = 1.0
