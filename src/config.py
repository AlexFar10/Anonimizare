"""Configurare comună: căi, etichete (editabile), praguri."""
import os

SRC = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.dirname(SRC)                 # rădăcina proiectului (main.py, models/, docs/)
MODELS = os.path.join(ROOT, "models")
# Modelele nu sunt în repo; se pun în models/ sau se indică prin variabile de mediu.
OXR_MLX = os.environ.get("OXR_MLX_DIR", os.path.join(MODELS, "OXR_mlx"))
LAYOUT_DIR = os.path.join(OXR_MLX, "layout")
LAYOUT_WEIGHTS = os.path.join(LAYOUT_DIR, "weights", "last.pth")
MLX_MODEL = os.path.join(OXR_MLX, "models", "OXR-1.0-mlx-bf16")
BERT_NER_MODEL = os.environ.get("BERT_NER_DIR", os.path.join(MODELS, "models_ner", "bert-base-romanian-ner"))

# tip entitate -> etichetă din textul anonimizat (EDITABIL)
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
MIN_SCORE = 0.5          # prag minim pentru o entitate
LAYOUT_MIN_SCORE = 0.3   # prag minim pentru casetele de layout
PDF_DPI = 200
MAX_PAGES = 50           # limită pagini PDF
MAX_PIXELS = 25_000_000  # limită pixeli pe pagină (peste: se micșorează randarea)
