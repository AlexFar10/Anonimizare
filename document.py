"""Export în fișier editabil (Markdown) din structura OXR, cu sau fără entități înlocuite de etichete."""
import config

def esc(t):  # etichetele <NUME> nu devin tag-uri HTML
    return t.replace("<", "\\<").replace(">", "\\>")

def block_text(block, entities=()):
    """Textul blocului, cu entitățile (dacă sunt date) înlocuite de etichete."""
    t = block["text"]
    for e in sorted((e for e in entities if e["block"] == block["id"] and e["kind"] == "text"), key=lambda e: -e["start"]):
        t = t[:e["start"]] + e["label"] + t[e["end"]:]
    return t

def to_markdown(doc, entities=()):
    md = [f"<!-- sursă: {doc['source']} · motor: {doc['engine']} -->"]
    for pg in doc["pages"]:
        md.append(f"\n---\n\n*Pagina {pg['page']}*\n")
        for b in pg["blocks"]:
            if b["kind"] == "nontext":
                md.append(esc(config.NONTEXT_LABELS.get(b["type"], "<IMAGINE>"))); continue
            t = esc(block_text(b, entities)).replace("\n", "  \n")
            md.append({"Title": "# " + t, "Section-header": "## " + t}.get(b["type"], t))
    return "\n\n".join(md) + "\n"

def write_markdown(doc, path, entities=()):
    with open(path, "w", encoding="utf-8") as f: f.write(to_markdown(doc, entities))
