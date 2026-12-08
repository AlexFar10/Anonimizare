"""GUI Streamlit. Pornire: streamlit run main.py

Trei moduri independente: 1) OXR  2) Presidio cu BERT  3) Pipeline complet (OXR -> Presidio cu BERT).
Logica e în src/: oxr.py, presidio_bert.py, pipeline.py.
"""
import importlib
import json
import os
import shutil
import sys
import tempfile

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.extend(d.path for d in os.scandir(SRC) if d.is_dir() and d.name != "__pycache__")

import pandas as pd
import streamlit as st

import config
import preview

importlib.reload(preview)   # modul fără stare: modificările se văd fără restart


# --- fișiere ---

def save_upload(uploaded):
    """Salvează fișierul încărcat într-un folder temporar -> (folder, cale)."""
    folder = tempfile.mkdtemp(prefix="anon_")
    path = os.path.join(folder, "input" + os.path.splitext(uploaded.name)[1].lower())
    with open(path, "wb") as f:
        f.write(uploaded.getvalue())
    return folder, path


def read(path, binary=False):
    with open(path, "rb" if binary else "r", **({} if binary else {"encoding": "utf-8"})) as f:
        return f.read()


def collect(out, doc):
    """Citește rezultatele în memorie și șterge folderul temporar.
    -> (markdown, oxr.json, [(pagina originală, pagina îndreptată sau None)])."""
    images = []
    for page in doc["pages"]:
        original = read(os.path.join(out, page["image"]), binary=True)
        straight = page.get("image_deskewed")
        images.append((original, read(os.path.join(out, straight), binary=True) if straight else None))

    result = (read(os.path.join(out, "document.md")), read(os.path.join(out, "oxr.json")), images)
    shutil.rmtree(os.path.dirname(out), ignore_errors=True)
    return result


def render_pages(uploaded, count):
    """Paginile randate din documentul original (previzualizare în modul 2); folderul temporar se șterge imediat."""
    import common

    folder, path = save_upload(uploaded)
    try:
        return [(read(p, binary=True), None) for p in common.load_pages(path, folder)][:count]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# --- afișare ---

def show_entities(entities):
    rows = [dict(pagina=e.get("page"), bloc=e.get("block"), tip=e["type"], text=e["text"], scor=e["score"], eticheta=e["label"])
            for e in entities]
    st.dataframe(pd.DataFrame(rows).dropna(axis=1, how="all"), width="stretch")   # pagina/bloc lipsesc pentru text simplu


def show_preview(doc, images, entities=None, key="pv"):
    """Pagina cu ce s-a detectat, desenat pe o copie în memorie: îndreptată (implicit) sau originală înclinată."""
    count = len(doc["pages"])
    index = st.slider("Pagina", 1, count, key=f"{key}_p") - 1 if count > 1 else 0
    page = doc["pages"][index]
    original, straight = images[index] if isinstance(images[index], tuple) else (images[index], None)

    image_col, list_col = st.columns([3, 2])
    with image_col:
        show_original = _show_original(straight, key)
        base, drawn_page, drawn_entities = (original, page, entities) if show_original else (straight, *preview.straightened(page, entities))
        caption = f"Pagina {index + 1} ({'original' if show_original else 'îndreptată'})"

        if entities is None:
            words = st.toggle("Arată și casetele cuvintelor", key=f"{key}_w")
            st.image(preview.oxr_preview(base, drawn_page, words), caption=f"{caption}: casetele blocurilor", width="stretch")
        else:
            st.image(preview.entities_preview(base, drawn_page, drawn_entities), caption=f"{caption}: entități detectate", width="stretch")

    with list_col:
        if entities is None:
            blocks = [dict(bloc=b["id"], tip=b["type"], text=b["text"]) for b in page["blocks"]]
            st.dataframe(pd.DataFrame(blocks), width="stretch")
        else:
            show_entities([e for e in entities if e["page"] == page["page"]])


def _show_original(straight, key):
    """Comutatorul „originalul înclinat" (apare doar dacă există o pagină îndreptată)."""
    if not straight:
        return True
    return st.toggle("Arată originalul înclinat", key=f"{key}_o",
                     help="Implicit se vede pagina îndreptată (copie temporară în memorie), pe care a citit OXR. Originalul nu e modificat.")


def show_oxr(doc, md, js, images):
    timing = doc["timing"]
    columns = st.columns(3)
    columns[0].metric("Pagini", len(doc["pages"]))
    columns[1].metric("Blocuri", sum(len(p["blocks"]) for p in doc["pages"]))
    columns[2].metric("Timp total", f"{timing['total_s']} s")

    row = st.container(horizontal=True)
    row.download_button("Document editabil (.md)", md, "document.md", icon=":material/download:")
    row.download_button("Poziții (oxr.json)", js, "oxr.json", icon=":material/download:")

    st.subheader("Previzualizare")
    show_preview(doc, images, key="oxr")
    with st.expander("Document editabil"):
        st.markdown(md)

    blocks = [dict(pagina=p["page"], bloc=b["id"], tip=b["type"], aliniere=b["align"], text=b["text"])
              for p in doc["pages"] for b in p["blocks"]]
    st.dataframe(pd.DataFrame(blocks), width="stretch")


def show_highlighted(source, entities, doc):
    """Textul cu entitățile evidențiate; pentru oxr.json, pe blocuri."""
    types = {e["type"] for e in entities}
    if doc is None:
        st.markdown(preview.highlight_markdown(source, entities, types))
        return

    for page in doc["pages"]:
        for block in page["blocks"]:
            if block["kind"] == "text":
                mine = [e for e in entities if e["block"] == block["id"]]
                st.markdown(preview.highlight_markdown(block["text"], mine, types))


def show_presidio(result, name, source, doc=None, images=None):
    """Previzualizare pagină (dacă avem imaginea), text evidențiat, entități, text anonimizat."""
    entities = [e for e in result["entities"] if e.get("kind", "text") == "text"]
    st.metric("Entități", len(entities))

    names = (["Previzualizare pagină"] if images else []) + ["Text evidențiat", "Entități", "Text anonimizat"]
    tabs = dict(zip(names, st.tabs(names)))
    if images:
        with tabs["Previzualizare pagină"]:
            show_preview(doc, images, result["entities"], key=f"pv_{name}")
    with tabs["Text evidențiat"]:
        show_highlighted(source, entities, doc)
    with tabs["Entități"]:
        show_entities(entities)
    with tabs["Text anonimizat"]:
        st.text_area("Text anonimizat", result["anonymized"], height=300, key=f"ta_{name}", label_visibility="collapsed")

    row = st.container(horizontal=True)
    extension = "txt" if doc is None else "md"
    row.download_button("Text anonimizat", result["anonymized"], f"anonymized_{name}.{extension}",
                        icon=":material/download:", key=f"dl1_{name}")
    row.download_button("Entități (json)", json.dumps(dict(entities=result["entities"]), ensure_ascii=False, indent=1),
                        f"entities_{name}.json", icon=":material/download:", key=f"dl2_{name}")


# --- moduri ---

def mode_oxr():
    st.caption("Imagine / PDF → fișier editabil (.md) + JSON cu pozițiile blocurilor și cuvintelor. Imaginea nu este modificată.")
    uploaded = st.file_uploader("Document (PDF, PNG, JPG)", type=config.DOC_TYPES, key="f1")
    if st.button("Rulează OXR", type="primary", disabled=uploaded is None):
        import oxr

        folder, path = save_upload(uploaded)
        out = os.path.join(folder, "out")
        with st.spinner("OXR rulează…"):
            doc = oxr.run(path, out)
            st.session_state.r1 = (doc, *collect(out, doc))
    if st.session_state.get("r1"):
        show_oxr(*st.session_state.r1)


def mode_presidio():
    st.caption("Fișier text (.txt / .md) sau oxr.json (din modulul 1) → entități + text anonimizat. "
               "Cu oxr.json poți încărca și documentul original, pentru previzualizarea paginii.")
    uploaded = st.file_uploader("Text sau oxr.json", type=["txt", "md", "json"], key="f2")
    is_json = uploaded is not None and uploaded.name.lower().endswith(".json")
    original = st.file_uploader("Documentul original (opțional, doar împreună cu oxr.json, pentru previzualizarea paginii)",
                                type=config.DOC_TYPES, key="f2o")
    if original is not None and not is_json:
        st.info("Documentul original e folosit doar cu oxr.json (are pozițiile); cu text simplu nu se poate desena pe pagină.")

    if st.button("Detectează și anonimizează", type="primary", disabled=uploaded is None):
        import presidio_bert

        with st.spinner("Presidio + BERT…"):
            if is_json:
                st.session_state.r2 = _presidio_on_oxr_json(uploaded, original)
            else:
                text = uploaded.getvalue().decode("utf-8", "replace")
                st.session_state.r2 = (presidio_bert.run_text(text), "txt", text, None, None)
    if st.session_state.get("r2"):
        show_presidio(*st.session_state.r2)


def _presidio_on_oxr_json(uploaded, original):
    import presidio_bert

    doc = json.loads(uploaded.getvalue())
    images = render_pages(original, len(doc["pages"])) if original else None
    if images is not None and len(images) != len(doc["pages"]):
        images = None
        st.warning("Numărul de pagini din document nu corespunde cu oxr.json; fără previzualizare de pagină.")
    return (presidio_bert.run_doc(doc), "doc", None, doc, images)


def mode_pipeline():
    st.caption("Imagine / PDF → OXR → Presidio cu BERT. Rezultat: document editabil anonimizat + JSON cu entități și poziții. "
               "Imaginea nu este modificată.")
    uploaded = st.file_uploader("Document (PDF, PNG, JPG)", type=config.DOC_TYPES, key="f3")
    if st.button("Rulează pipeline-ul", type="primary", disabled=uploaded is None):
        import pipeline

        folder, path = save_upload(uploaded)
        out = os.path.join(folder, "out")
        with st.spinner("OXR + Presidio rulează…"):
            doc, result = pipeline.run(path, out)
            st.session_state.r3 = (doc, result, *collect(out, doc))

    if st.session_state.get("r3"):
        doc, result, md, js, images = st.session_state.r3
        st.caption(f"Timp total: {result['timing']['total_s']} s")
        show_presidio(result, "doc", None, doc, images)
        with st.expander("Rezultatul OXR (fără anonimizare)"):
            show_oxr(doc, md, js, images)


def main():
    st.set_page_config(page_title=config.PAGE_TITLE, layout="wide")
    st.title(config.PAGE_TITLE)
    mode = st.segmented_control("Mod", config.MODES, default=config.DEFAULT_MODE, label_visibility="collapsed")
    dict(zip(config.MODES, (mode_oxr, mode_presidio, mode_pipeline)))[mode or config.DEFAULT_MODE]()


main()
