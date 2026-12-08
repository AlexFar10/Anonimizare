# Anonimizare

Pipeline simplu: **OXR** (citirea documentului) → **Presidio cu BERT** (detectarea datelor personale). Imaginile nu se modifică; anonimizarea se face doar pe text / fișierul editabil.

## Trei moduri (fiecare rulează separat)

1. **OXR** – imagine/PDF → `document.md` (editabil) + `oxr.json` (tip, poziții, text, cuvinte pe blocuri)
   `python src/oxr.py input.pdf out_dir`
2. **Presidio cu BERT** – text (`.txt`/`.md`) sau `oxr.json` → `entities.json` + text anonimizat
   `python src/presidio_bert.py input.txt out_dir`
3. **Pipeline complet** – imagine/PDF → OXR → Presidio+BERT
   `python src/pipeline.py input.pdf out_dir`

GUI (toate cele trei moduri): `streamlit run main.py`

## Text înclinat (deskew)

OXR îndreaptă pagina înainte de citire, pe o **copie temporară în memorie** (`deskew.py`, adaptat din proiectul de la Procesarea Imaginilor: varianța profilului de proiecție orizontală). Se corectează un unghi pe pagină, apoi înclinarea fiecărui rând (pagini fotografiate/curbate). Casetele se mapează înapoi pe originalul neatins (`box`, plus poligonul `quad` pe bloc) și rămân și în coordonatele paginii îndreptate (`box_deskewed`, `box_ds`). În GUI, previzualizarea arată implicit pagina îndreptată; comutatorul „Arată originalul înclinat" o arată pe cea originală. `oxr.run(..., pre=None)` oprește îndreptarea.

Teste: vezi `docs/ISTORIC_TESTE.md`.

## Structură

```
main.py            GUI Streamlit (singurul script din rădăcină)
src/               modulele componente (oxr, presidio_bert, pipeline, deskew, common, preview, recognizers, config, document)
models/            modelele (nu sunt în repo): OXR_mlx/ și models_ner/
docs/              istoricul testelor
```

## Module (în `src/`)

- `main.py` – doar interfața Streamlit
- `oxr.py` – modul 1; `deskew.py` – îndreptare; `document.py` – export Markdown; `common.py` – pagini, JSON; `words.py` – aliniere cuvinte→casete
- `presidio_bert.py` – modul 2; `recognizers.py` – regex românești (CNP strict, telefon cu context, adrese, cod poștal, IBAN, card, CI, email) + BERT NER
- `pipeline.py` – modul 3; `config.py` – căi, etichete, praguri

## Modele (nu sunt în repo)

Pune în `models/` (sau indică prin variabile de mediu):
- `models/OXR_mlx/` (`layout/`, `models/OXR-1.0-mlx-bf16`) – `OXR_MLX_DIR`
- `models/models_ner/bert-base-romanian-ner/` – `BERT_NER_DIR`

Instalare: `pip install -r requirements.txt` (OXR cere Apple Silicon / MLX).

Rezultatele testelor: [docs/ISTORIC_TESTE.md](docs/ISTORIC_TESTE.md).
