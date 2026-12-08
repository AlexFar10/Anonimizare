# Anonimizare

Pipeline simplu: **OXR** (citirea documentului) → **Presidio cu BERT** (detectarea datelor personale). Imaginile nu se modifică; anonimizarea se face doar pe text / fișierul editabil.

## Trei moduri (fiecare rulează separat)

1. **OXR** – imagine/PDF → `document.md` (editabil) + `oxr.json` (tip, poziții, text, cuvinte pe blocuri)
   `python oxr.py input.pdf out_dir`
2. **Presidio cu BERT** – text (`.txt`/`.md`) sau `oxr.json` → `entities.json` + text anonimizat
   `python presidio_bert.py input.txt out_dir`
3. **Pipeline complet** – imagine/PDF → OXR → Presidio+BERT
   `python pipeline.py input.pdf out_dir`

GUI (toate cele trei moduri): `streamlit run main.py`

## Module

- `main.py` – doar interfața Streamlit
- `oxr.py` – modul 1; `document.py` – export Markdown; `common.py` – pagini, JSON, aliniere cuvinte→casete
- `presidio_bert.py` – modul 2; `recognizers.py` – regex românești (CNP strict, telefon cu context, adrese, cod poștal, IBAN, card, CI, email) + BERT NER
- `pipeline.py` – modul 3; `config.py` – căi, etichete, praguri

## Modele (nu sunt în repo)

Pune lângă cod (sau indică prin variabile de mediu):
- `OXR_mlx/` (`layout/`, `models/OXR-1.0-mlx-bf16`) – `OXR_MLX_DIR`
- `models_ner/bert-base-romanian-ner/` – `BERT_NER_DIR`

Instalare: `pip install -r requirements.txt` (OXR cere Apple Silicon / MLX).

Rezultatele testelor: [docs/ISTORIC_TESTE.md](docs/ISTORIC_TESTE.md).
