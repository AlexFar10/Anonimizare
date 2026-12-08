"""GUI Streamlit. Pornire:  streamlit run main.py
Trei moduri independente: 1) OXR  2) Presidio cu BERT  3) Pipeline complet (OXR -> Presidio cu BERT).
Logica e în module separate: oxr.py, presidio_bert.py, pipeline.py."""
import os, sys, json, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))   # modulele componente sunt în src/
import streamlit as st, pandas as pd
import importlib, preview
importlib.reload(preview)   # modul mic, fără stare: se reîncarcă la fiecare rulare, ca modificările să se vadă fără restart

st.set_page_config(page_title="Anonimizare documente", layout="wide")
st.title("Anonimizare documente")
S = st.session_state

def save_upload(f):
    d = tempfile.mkdtemp(prefix="anon_"); p = os.path.join(d, "input" + os.path.splitext(f.name)[1].lower())
    open(p, "wb").write(f.getvalue()); return d, p

def read(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f: return f.read()

def show_entities(ents):
    df = pd.DataFrame([dict(pagina=e.get("page"), bloc=e.get("block"), tip=e["type"], text=e["text"], scor=e["score"], eticheta=e["label"]) for e in ents])
    st.dataframe(df.dropna(axis=1, how="all"), width="stretch")   # pagina/bloc dispar când intrarea e text simplu

def collect(out, doc):
    """Citește rezultatele (și paginile randate, pentru previzualizare) în memorie și șterge folderul temporar."""
    r = (read(os.path.join(out, "document.md")), read(os.path.join(out, "oxr.json")),
         [(read(os.path.join(out, p["image"]), "rb"), read(os.path.join(out, p["image_deskewed"]), "rb") if p.get("image_deskewed") else None) for p in doc["pages"]])   # (original, îndreptată sau None)
    shutil.rmtree(os.path.dirname(out), ignore_errors=True); return r

def show_preview(doc, images, entities=None, key="pv"):
    """Fereastră de previzualizare: pagina originală cu ce s-a detectat (desenat doar pe o copie în memorie)."""
    n = len(doc["pages"]); i = st.slider("Pagina", 1, n, key=f"{key}_p") - 1 if n > 1 else 0
    page = doc["pages"][i]; img_col, list_col = st.columns([3, 2])
    orig, ds = images[i] if isinstance(images[i], tuple) else (images[i], None)
    with img_col:
        show_orig = st.toggle("Arată originalul înclinat", key=f"{key}_o", disabled=ds is None, help="Implicit se vede pagina îndreptată (copie temporară în memorie), pe care a citit OXR. Originalul nu e modificat.") if ds else True
        base, pg, ents = (orig, page, entities) if show_orig else (ds, *preview.straightened(page, entities))
        tag = "original" if show_orig else "îndreptată"
        if entities is None:
            words = st.toggle("Arată și casetele cuvintelor", key=f"{key}_w")
            st.image(preview.oxr_preview(base, pg, words), caption=f"Pagina {i+1} ({tag}): casetele blocurilor", width="stretch")
        else: st.image(preview.entities_preview(base, pg, ents), caption=f"Pagina {i+1} ({tag}): entități detectate", width="stretch")
    with list_col:
        if entities is None: st.dataframe(pd.DataFrame([dict(bloc=b["id"], tip=b["type"], text=b["text"]) for b in page["blocks"]]), width="stretch")
        else: show_entities([e for e in entities if e["page"] == page["page"]])

def show_oxr(doc, md, js, images):
    t = doc["timing"]; c = st.columns(3)
    c[0].metric("Pagini", len(doc["pages"])); c[1].metric("Blocuri", sum(len(p["blocks"]) for p in doc["pages"])); c[2].metric("Timp total", f"{t['total_s']} s")
    c = st.container(horizontal=True)
    c.download_button("Document editabil (.md)", md, "document.md", icon=":material/download:")
    c.download_button("Poziții (oxr.json)", js, "oxr.json", icon=":material/download:")
    st.subheader("Previzualizare"); show_preview(doc, images, key="oxr")
    with st.expander("Document editabil"): st.markdown(md)
    st.dataframe(pd.DataFrame([dict(pagina=p["page"], bloc=b["id"], tip=b["type"], aliniere=b["align"], text=b["text"]) for p in doc["pages"] for b in p["blocks"]]), width="stretch")

def show_highlighted(source, ents, doc):
    """Textul cu entitățile evidențiate. Pentru oxr.json: pe blocuri, în ordinea paginilor."""
    if doc is None: st.markdown(preview.highlight_markdown(source, ents, {e["type"] for e in ents}))
    else:
        types = {e["type"] for e in ents}
        for p in doc["pages"]:
            for b in p["blocks"]:
                if b["kind"] == "text": st.markdown(preview.highlight_markdown(b["text"], [e for e in ents if e["block"] == b["id"]], types))

def show_presidio(r, name, source, doc=None, images=None):
    """Rezultat Presidio: previzualizare pagină (dacă avem imaginea), text evidențiat, entități, text anonimizat."""
    ents = [e for e in r["entities"] if e.get("kind", "text") == "text"]
    st.metric("Entități", len(ents))
    names = (["Previzualizare pagină"] if images else []) + ["Text evidențiat", "Entități", "Text anonimizat"]
    tabs = dict(zip(names, st.tabs(names)))
    if images:
        with tabs["Previzualizare pagină"]: show_preview(doc, images, r["entities"], key=f"pv_{name}")
    with tabs["Text evidențiat"]: show_highlighted(source, ents, doc)
    with tabs["Entități"]: show_entities(ents)
    with tabs["Text anonimizat"]: st.text_area("Text anonimizat", r["anonymized"], height=300, key=f"ta_{name}", label_visibility="collapsed")
    c = st.container(horizontal=True)
    c.download_button("Text anonimizat", r["anonymized"], f"anonymized_{name}.txt" if doc is None else f"anonymized_{name}.md", icon=":material/download:", key=f"dl1_{name}")
    c.download_button("Entități (json)", json.dumps(dict(entities=r["entities"]), ensure_ascii=False, indent=1), f"entities_{name}.json", icon=":material/download:", key=f"dl2_{name}")

def render_pages(f, n):
    """Pagini randate din documentul original (previzualizare la modul 2 cu oxr.json); folderul temporar se șterge imediat."""
    import common
    d, p = save_upload(f)
    try: return [(read(q, "rb"), None) for q in common.load_pages(p, d)][:n]
    finally: shutil.rmtree(d, ignore_errors=True)

mode = st.segmented_control("Mod", ["1 · OXR", "2 · Presidio cu BERT", "3 · Pipeline complet"], default="3 · Pipeline complet", label_visibility="collapsed")

if mode == "1 · OXR":
    st.caption("Imagine / PDF → fișier editabil (.md) + JSON cu pozițiile blocurilor și cuvintelor. Imaginea nu este modificată.")
    f = st.file_uploader("Document (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"], key="f1")
    if st.button("Rulează OXR", type="primary", disabled=f is None):
        import oxr
        d, p = save_upload(f); out = os.path.join(d, "out")
        with st.spinner("OXR rulează…"): doc = oxr.run(p, out); S.r1 = (doc, *collect(out, doc))
    if S.get("r1"): show_oxr(*S.r1)

elif mode == "2 · Presidio cu BERT":
    st.caption("Fișier text (.txt / .md) sau oxr.json (din modulul 1) → entități + text anonimizat. Cu oxr.json poți încărca și documentul original, pentru previzualizarea paginii.")
    f = st.file_uploader("Text sau oxr.json", type=["txt", "md", "json"], key="f2")
    is_json = f is not None and f.name.lower().endswith(".json")
    orig = st.file_uploader("Documentul original (opțional, doar împreună cu oxr.json, pentru previzualizarea paginii)", type=["pdf", "png", "jpg", "jpeg"], key="f2o")
    if orig is not None and not is_json: st.info("Documentul original e folosit doar cu oxr.json (are pozițiile); cu text simplu nu se poate desena pe pagină.")
    if st.button("Detectează și anonimizează", type="primary", disabled=f is None):
        import presidio_bert
        with st.spinner("Presidio + BERT…"):
            if is_json:
                doc = json.loads(f.getvalue()); imgs = render_pages(orig, len(doc["pages"])) if orig else None
                if imgs is not None and len(imgs) != len(doc["pages"]): imgs = None; st.warning("Numărul de pagini din document nu corespunde cu oxr.json; fără previzualizare de pagină.")
                S.r2 = (presidio_bert.run_doc(doc), "doc", None, doc, imgs)
            else:
                text = f.getvalue().decode("utf-8", "replace"); S.r2 = (presidio_bert.run_text(text), "txt", text, None, None)
    if S.get("r2"): show_presidio(*S.r2)

else:
    st.caption("Imagine / PDF → OXR → Presidio cu BERT. Rezultat: document editabil anonimizat + JSON cu entități și poziții. Imaginea nu este modificată.")
    f = st.file_uploader("Document (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"], key="f3")
    if st.button("Rulează pipeline-ul", type="primary", disabled=f is None):
        import pipeline
        d, p = save_upload(f); out = os.path.join(d, "out")
        with st.spinner("OXR + Presidio rulează…"): doc, r = pipeline.run(p, out); S.r3 = (doc, r, *collect(out, doc))
    if S.get("r3"):
        doc, r, md, js, images = S.r3
        st.caption(f"Timp total: {r['timing']['total_s']} s")
        show_presidio(r, "doc", None, doc, images)
        with st.expander("Rezultatul OXR (fără anonimizare)"): show_oxr(doc, md, js, images)
