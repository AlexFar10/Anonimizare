"""GUI Streamlit. Pornire:  streamlit run main.py
Trei moduri independente: 1) OXR  2) Presidio cu BERT  3) Pipeline complet (OXR -> Presidio cu BERT).
Logica e în module separate: oxr.py, presidio_bert.py, pipeline.py."""
import os, json, shutil, tempfile
import streamlit as st, pandas as pd
import preview

st.set_page_config(page_title="Anonimizare documente", layout="wide")
st.title("Anonimizare documente")
S = st.session_state

def save_upload(f):
    d = tempfile.mkdtemp(prefix="anon_"); p = os.path.join(d, "input" + os.path.splitext(f.name)[1].lower())
    open(p, "wb").write(f.getvalue()); return d, p

def read(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as f: return f.read()

def show_entities(ents):
    st.dataframe(pd.DataFrame([dict(pagina=e.get("page", ""), bloc=e.get("block", ""), tip=e["type"], text=e["text"], scor=e["score"], eticheta=e["label"]) for e in ents]),
                 width="stretch")

def collect(out, doc):
    """Citește rezultatele (și paginile randate, pentru previzualizare) în memorie și șterge folderul temporar."""
    r = (read(os.path.join(out, "document.md")), read(os.path.join(out, "oxr.json")), [read(os.path.join(out, p["image"]), "rb") for p in doc["pages"]])
    shutil.rmtree(os.path.dirname(out), ignore_errors=True); return r

def show_preview(doc, images, entities=None, key="pv"):
    """Fereastră de previzualizare: pagina originală cu ce s-a detectat (desenat doar pe o copie în memorie)."""
    n = len(doc["pages"]); i = st.slider("Pagina", 1, n, key=f"{key}_p") - 1 if n > 1 else 0
    page = doc["pages"][i]; img_col, list_col = st.columns([3, 2])
    with img_col:
        if entities is None:
            words = st.toggle("Arată și casetele cuvintelor", key=f"{key}_w")
            st.image(preview.oxr_preview(images[i], page, words), caption=f"Pagina {i+1}: casetele blocurilor", width="stretch")
        else: st.image(preview.entities_preview(images[i], page, entities), caption=f"Pagina {i+1}: entități detectate", width="stretch")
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

def show_presidio(r, name):
    st.metric("Entități", len(r["entities"]))
    show_entities([e for e in r["entities"] if e.get("kind", "text") == "text"])
    st.text_area("Text anonimizat", r["anonymized"], height=300, key=f"ta_{name}")
    c = st.container(horizontal=True)
    c.download_button("Text anonimizat", r["anonymized"], f"anonymized_{name}.txt" if name == "txt" else f"anonymized_{name}.md", icon=":material/download:", key=f"dl1_{name}")
    c.download_button("Entități (json)", json.dumps(dict(entities=r["entities"]), ensure_ascii=False, indent=1), f"entities_{name}.json", icon=":material/download:", key=f"dl2_{name}")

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
    st.caption("Fișier text (.txt / .md) sau oxr.json (din modulul 1) → entități + text anonimizat.")
    f = st.file_uploader("Text sau oxr.json", type=["txt", "md", "json"], key="f2")
    if st.button("Detectează și anonimizează", type="primary", disabled=f is None):
        import presidio_bert, common
        with st.spinner("Presidio + BERT…"):
            if f.name.lower().endswith(".json"): S.r2 = (presidio_bert.run_doc(json.loads(f.getvalue())), "doc")
            else: S.r2 = (presidio_bert.run_text(f.getvalue().decode("utf-8", "replace")), "txt")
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
        st.metric("Timp total", f"{r['timing']['total_s']} s")
        show_presidio(r, "doc")
        st.subheader("Previzualizare"); show_preview(doc, images, r["entities"], key="pl")
        with st.expander("Rezultatul OXR (fără anonimizare)"): show_oxr(doc, md, js, images)
