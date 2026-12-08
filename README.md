# Anonimizare

Pipeline simplu: **OXR** (citirea documentului) → **Presidio cu BERT** (detectarea datelor personale). Imaginile nu se modifică; anonimizarea se face doar pe text / fișierul editabil.

## Trei moduri (fiecare rulează separat)

1. **OXR** – imagine/PDF → `document.md` (editabil) + `oxr.json` (tip, poziții, text, cuvinte pe blocuri)
   `python -m src.modul1.oxr input.pdf out_dir`
2. **Presidio cu BERT** – text (`.txt`/`.md`) sau `oxr.json` → `entities.json` + text anonimizat
   `python -m src.modul2.presidio_bert input.txt out_dir`
3. **Pipeline complet** – imagine/PDF → OXR → Presidio+BERT
   `python -m src.modul3.pipeline input.pdf out_dir`

Comenzile se rulează din rădăcina proiectului.

GUI (toate cele trei moduri): `streamlit run main.py`

## Text înclinat (deskew)

OXR îndreaptă pagina înainte de citire, pe o **copie temporară în memorie** (`deskew.py`, adaptat din proiectul de la Procesarea Imaginilor: varianța profilului de proiecție orizontală). Se corectează un unghi pe pagină, apoi înclinarea fiecărui rând (pagini fotografiate/curbate). Casetele se mapează înapoi pe originalul neatins (`box`, plus poligonul `quad` pe bloc) și rămân și în coordonatele paginii îndreptate (`box_deskewed`, `box_ds`). În GUI, previzualizarea arată implicit pagina îndreptată; comutatorul „Arată originalul înclinat" o arată pe cea originală. `oxr.run(..., pre=None)` oprește îndreptarea.

Teste: vezi `docs/ISTORIC_TESTE.md`.

## Structură

```
main.py            GUI Streamlit (singurul script din rădăcină)
src/modul1/        OXR: oxr.py, deskew.py, words.py, document.py
src/modul2/        Presidio + BERT: presidio_bert.py, recognizers.py
src/modul3/        pipeline complet: pipeline.py
src/comun/         folosite de mai multe module: config.py, common.py, output.py, preview.py
models/            modelele (nu sunt în repo): OXR_mlx/ și models_ner/
docs/              istoricul testelor
```

## Module (în `src/`)

- `main.py` (în rădăcină) – doar interfața Streamlit
- `modul1/` – OXR: `oxr.py` (citire pagină), `deskew.py` (îndreptare), `words.py` (aliniere cuvinte→casete), `document.py` (export Markdown)
- `modul2/` – Presidio + BERT: `presidio_bert.py` (detecție și anonimizare), `recognizers.py` (regex românești + BERT NER)
- `modul3/` – `pipeline.py` (OXR → Presidio cu BERT)
- `comun/` – `config.py` (toate constantele: căi, etichete, praguri, regex-uri, liste de cuvinte, scoruri, parametri de îndreptare și de aliniere, setări GUI; fișierele de cod au doar importuri și funcții), `common.py` (încărcare pagini, casete), `output.py` (scriere/citire JSON și text), `preview.py` (previzualizare)

## Modele (nu sunt în repo)

Pune în `models/` (sau indică prin variabile de mediu):
- `models/OXR_mlx/` (`layout/`, `models/OXR-1.0-mlx-bf16`) – `OXR_MLX_DIR`
- `models/models_ner/bert-base-romanian-ner/` – `BERT_NER_DIR`

Instalare: `pip install -r requirements.txt` (OXR cere Apple Silicon / MLX).

Rezultatele testelor: [docs/ISTORIC_TESTE.md](docs/ISTORIC_TESTE.md).
