"""Scrierea și citirea fișierelor de ieșire (JSON, text)."""
import json
import os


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
