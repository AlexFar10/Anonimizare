"""Ieșirile: formatarea Markdown (editabil, cu sau fără entități înlocuite de etichete) și scrierea/citirea fișierelor."""
import json
import os
from src.comun import config


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_text(text, path):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def save_result(out_dir, json_name, data, text_name, text):
    """JSON + text în același folder (creat dacă lipsește)."""
    os.makedirs(out_dir, exist_ok=True)
    save_json(data, os.path.join(out_dir, json_name))
    save_text(text, os.path.join(out_dir, text_name))


# --- Markdown ---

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

