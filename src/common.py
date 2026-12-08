"""Utilitare: încărcare pagini (imagine/PDF), JSON, aliniere cuvinte -> casete."""
import os, re, json
import numpy as np, cv2
from PIL import Image
import config

def load_pages(path, out_dir):
    """Imagine sau PDF -> listă de căi PNG (pagini) salvate în out_dir/pages. Limite: MAX_PAGES, MAX_PIXELS."""
    pdir = os.path.join(out_dir, "pages"); os.makedirs(pdir, exist_ok=True)
    paths = []
    if path.lower().endswith(".pdf"):
        import fitz
        doc = fitz.open(path)
        if len(doc) > config.MAX_PAGES: raise ValueError(f"PDF cu prea multe pagini ({len(doc)} > {config.MAX_PAGES})")
        for i, pg in enumerate(doc):
            z = config.PDF_DPI / 72
            px = pg.rect.width * pg.rect.height * z * z
            if px > config.MAX_PIXELS: z *= (config.MAX_PIXELS / px) ** 0.5   # pagină uriașă: micșorează randarea
            p = os.path.join(pdir, f"page_{i+1}.png")
            pg.get_pixmap(matrix=fitz.Matrix(z, z), alpha=False).save(p); paths.append(p)
    else:
        im = Image.open(path).convert("RGB")
        if im.width * im.height > config.MAX_PIXELS:
            f = (config.MAX_PIXELS / (im.width * im.height)) ** 0.5; im = im.resize((int(im.width * f), int(im.height * f)))
        p = os.path.join(pdir, "page_1.png"); im.save(p); paths.append(p)
    return paths

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=1)
def load_json(path):
    with open(path, encoding="utf-8") as f: return json.load(f)

def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1-x0) * max(0, y1-y0); u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i/u if u else 0

def _runs(mask, min_len=1):
    runs, s = [], None
    for i, v in enumerate(mask):
        if v and s is None: s = i
        if not v and s is not None:
            if i - s >= min_len: runs.append((s, i))
            s = None
    if s is not None and len(mask) - s >= min_len: runs.append((s, len(mask)))
    return runs

def _lines_and_words(gray, k):
    ink = (cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0)
    rows = _runs(ink.sum(1) > max(1, 0.004 * ink.shape[1]), 3)
    lines = []
    for y0, y1 in rows:
        h = y1 - y0
        cols = _runs(ink[y0:y0 + max(2, int(0.86 * h))].sum(0) > 0, 1)   # fără zona de jos (sublinieri ondulate, cozi) care lipește cuvintele
        if not cols: continue
        words, cur = [], list(cols[0])
        for a, b in cols[1:]:
            if a - cur[1] > k * h: words.append(tuple(cur)); cur = [a, b]
            else: cur[1] = b
        words.append(tuple(cur)); lines.append((y0, y1, words))
    return lines

def _per_line_words(lines, toks, ox, oy):
    """Distribuie cuvintele pe rânduri: estimare după lățime, apoi limitele rândurilor se ajustează (±3 cuvinte) unde golurile de cuvânt ies cel mai clar în evidență."""
    n = len(toks); L = len(lines); wid = [ws[-1][1] - ws[0][0] for _, _, ws in lines]; tot = sum(wid)
    chars = np.array([len(t) + 1 for t, _, _ in toks], float); mid = (np.cumsum(chars) - chars / 2) / chars.sum(); edges = np.cumsum(wid) / tot
    bounds = [int(np.sum(mid < e)) for e in edges[:-1]]                      # bounds[i] = câte cuvinte sunt înainte de sfârșitul rândului i
    gaps = [sorted((ws[g + 1][0] - ws[g][1] for g in range(len(ws) - 1)), reverse=True) + [0] for _, _, ws in lines]
    hs = [y1 - y0 for y0, y1, _ in lines]
    def margin(li, k):
        if k < 1 or k > len(gaps[li]): return -1e9
        g = gaps[li]; return (0.5 * hs[li] - g[0]) if k == 1 else (g[k - 2] - g[k - 1])
    def counts(b): e = [0] + list(b) + [n]; return [e[i + 1] - e[i] for i in range(L)]
    for _ in range(2):
        for bi in range(L - 1):
            best = None
            for d in range(-3, 4):
                b = list(bounds); b[bi] += d; c = counts(b)
                if any(x < 1 for x in c) or sorted(b) != b: continue
                s = margin(bi, c[bi]) + margin(bi + 1, c[bi + 1])
                if best is None or s > best[0]: best = (s, b)
            if best: bounds = best[1]
    cnt = counts(bounds); flat = []
    if any(k < 1 or k > len(ws) for k, (_, _, ws) in zip(cnt, lines)): return None
    for li, ((y0, y1, ws), k) in enumerate(zip(lines, cnt)):
        cuts = sorted(sorted(range(len(ws) - 1), key=lambda g: -(ws[g + 1][0] - ws[g][1]))[:k - 1]); a = ws[0][0]
        for g in cuts + [len(ws) - 1]:
            flat.append((li, y0, y1, a, ws[g][1])); a = ws[g + 1][0] if g + 1 < len(ws) else a
    if len(flat) != n: return None
    return [dict(text=t, start=s, end=e, line=li, box=[ox + a, oy + y0, ox + b, oy + y1]) for (t, s, e), (li, y0, y1, a, b) in zip(toks, flat)]

def align_words(crop_rgb, text, off):
    """Aliniază cuvintele din `text` la casete în decupaj. Returnează (words, mod).
    mod: 'exact' (nr. de cuvinte detectate = nr. de cuvinte din text) sau 'proportional'."""
    toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    arr = np.array(crop_rgb); gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    a = arr.astype(int); red = (a[..., 0] - np.maximum(a[..., 1], a[..., 2])) > 14     # sublinierea roșie ondulată (corectură ortografică) leagă cuvintele între ele
    dark = gray < 160
    red &= gray > 70
    if red.sum() and (red & dark).sum() < 0.35 * max(1, dark.sum()): gray[red] = 255  # doar dacă roșul nu e textul însuși
    ox, oy = off
    if not toks: return [], "none"
    ml = _lines_and_words(gray, 0.0)
    if len(ml) >= 2:                             # bloc cu mai multe rânduri: cuvintele se distribuie întâi pe rânduri (după lățime), apoi se aleg golurile mari DOAR în fiecare rând
        res = _per_line_words(ml, toks, ox, oy)  # (numărarea „exactă" pe tot blocul poate nimeri numărul de cuvinte din întâmplare, cu cuvinte lipite/rupte)
        if res: return res, "ranked-line"
    for k in (0.16, 0.12, 0.14, 0.19, 0.22, 0.26, 0.30, 0.10):
        lines = _lines_and_words(gray, k)
        if sum(len(l[2]) for l in lines) == len(toks):
            flat = [(li, y0, y1, a, b) for li, (y0, y1, ws) in enumerate(lines) for a, b in ws]
            return [dict(text=t, start=s, end=e, line=li, box=[ox+a, oy+y0, ox+b, oy+y1])
                    for (t, s, e), (li, y0, y1, a, b) in zip(toks, flat)], "exact"
    lines = _lines_and_words(gray, 0.0)          # toate golurile dintre componente
    if lines and sum(len(l[2]) for l in lines) - len(lines) >= len(toks) - len(lines) >= 0:
        gaps = sorted(((ws[i+1][0] - ws[i][1]) / (y1 - y0), li, i) for li, (y0, y1, ws) in enumerate(lines) for i in range(len(ws)-1))
        need = len(toks) - len(lines)                # câte goluri-de-cuvânt trebuie alese (restul = interior de cuvânt)
        if need >= 0:
            cut = {(li, i) for _, li, i in (gaps[-need:] if need else [])}
            flat = []
            for li, (y0, y1, ws) in enumerate(lines):
                a = ws[0][0]
                for i in range(len(ws)):
                    if i == len(ws)-1 or (li, i) in cut: flat.append((li, y0, y1, a, ws[i][1])); a = ws[i+1][0] if i+1 < len(ws) else a
            if len(flat) == len(toks):
                return [dict(text=t, start=s, end=e, line=li, box=[ox+a, oy+y0, ox+b, oy+y1])
                        for (t, s, e), (li, y0, y1, a, b) in zip(toks, flat)], "ranked"
    lines = _lines_and_words(gray, 0.16)
    if not lines:
        h, w = gray.shape
        lines = [(0, h, [(0, w)])]
    spans = [(y0, y1, ws[0][0], ws[-1][1]) for y0, y1, ws in lines]
    total = sum(s[3]-s[2] for s in spans); n = max(1, len(text)); out = []
    for t, s, e in toks:
        c0, c1 = s/n*total, e/n*total; acc = 0
        for li, (y0, y1, a, b) in enumerate(spans):
            w = b - a
            if c0 < acc + w or li == len(spans)-1:
                x0 = a + max(0, c0-acc); x1 = a + min(w, max(c1-acc, c0-acc+2))
                out.append(dict(text=t, start=s, end=e, line=li, box=[ox+int(x0), oy+y0, ox+int(max(x1, x0+2)), oy+y1])); break
            acc += w
    return out, "proportional"

def sort_reading_order(blocks):
    """Ordine aproximativă: sus->jos, apoi stânga->dreapta (nu e ordine reală de coloane)."""
    return sorted(blocks, key=lambda b: (round(b["box"][1] / 25), b["box"][0]))
