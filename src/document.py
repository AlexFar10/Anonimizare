"""Export Markdown (editabil) din structura OXR, cu sau fără entități înlocuite de etichete."""
import config


def esc(text):
    """Etichetele <NUME> nu trebuie să devină tag-uri HTML."""
    return text.replace("<", "\\<").replace(">", "\\>")


def block_text(block, entities=()):
    """Textul blocului, cu entitățile date înlocuite de etichete."""
    text = block["text"]
    mine = [e for e in entities if e["block"] == block["id"] and e["kind"] == "text"]
    for e in sorted(mine, key=lambda e: -e["start"]):
        text = text[:e["start"]] + e["label"] + text[e["end"]:]
    return text


def to_markdown(doc, entities=()):
    parts = [f"<!-- sursă: {doc['source']} · motor: {doc['engine']} -->"]
    for page in doc["pages"]:
        parts.append(f"\n---\n\n*Pagina {page['page']}*\n")
        for block in page["blocks"]:
            if block["kind"] == "nontext":
                parts.append(esc(config.NONTEXT_LABELS.get(block["type"], "<IMAGINE>")))
                continue
            text = esc(block_text(block, entities)).replace("\n", "  \n")
            parts.append({"Title": "# " + text, "Section-header": "## " + text}.get(block["type"], text))
    return "\n\n".join(parts) + "\n"


def write_markdown(doc, path, entities=()):
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_markdown(doc, entities))
