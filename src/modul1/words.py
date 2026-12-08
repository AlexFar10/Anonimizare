"""Aliniază cuvintele din textul OCR la casete în imaginea blocului."""
import re
import cv2
import numpy as np
from src.comun import config


def align_words(crop_rgb, text, offset):
    """-> (cuvinte cu casete în pagină, mod). Mod: ranked-line, exact, ranked sau proportional."""
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not tokens:
        return [], "none"

    gray = _gray_without_red_underline(crop_rgb)
    ox, oy = offset

    all_gaps = _lines_and_words(gray, 0.0)
    if len(all_gaps) >= 2:
        # numărarea „exactă" pe tot blocul poate nimeri din întâmplare numărul de cuvinte, cu cuvinte lipite sau rupte
        words = _per_line_words(all_gaps, tokens)
        if words:
            return _place(words, ox, oy), "ranked-line"

    for ratio in config.GAP_RATIOS:
        lines = _lines_and_words(gray, ratio)
        if sum(len(ws) for _, _, ws in lines) == len(tokens):
            return _place(_flatten(tokens, lines), ox, oy), "exact"

    words = _ranked_words(tokens, all_gaps)
    if words:
        return _place(words, ox, oy), "ranked"

    return _proportional_words(gray, text, tokens, ox, oy), "proportional"


def _gray_without_red_underline(crop_rgb):
    """Gri, fără sublinierea roșie de corectură (leagă cuvintele), dacă roșul nu e textul însuși."""
    rgb = np.array(crop_rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    channels = rgb.astype(int)
    red = (channels[..., 0] - np.maximum(channels[..., 1], channels[..., 2])) > config.RED_MIN_DIFF
    dark = gray < config.RED_DARK_BELOW
    red &= gray > config.RED_MIN_GRAY
    if red.sum() and (red & dark).sum() < config.RED_MAX_SHARE * max(1, dark.sum()):
        gray[red] = 255
    return gray


def _runs(mask, min_len=1):
    """Intervalele [start, end) de valori adevărate consecutive."""
    runs, start = [], None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        if not value and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def _lines_and_words(gray, gap_ratio):
    """-> [(y0, y1, [(x0, x1), ...])]: rânduri de cerneală și componentele lor pe orizontală.
    Componentele separate printr-un gol mai mic de gap_ratio * înălțimea rândului se unesc."""
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0
    rows = _runs(ink.sum(1) > max(1, config.ROW_INK_FRACTION * ink.shape[1]), config.ROW_MIN_HEIGHT)

    lines = []
    for y0, y1 in rows:
        height = y1 - y0
        body = ink[y0:y0 + max(2, int(config.BODY_FRACTION * height))]
        columns = _runs(body.sum(0) > 0, 1)
        if not columns:
            continue

        words, current = [], list(columns[0])
        for a, b in columns[1:]:
            if a - current[1] > gap_ratio * height:
                words.append(tuple(current))
                current = [a, b]
            else:
                current[1] = b
        words.append(tuple(current))
        lines.append((y0, y1, words))
    return lines


def _word(token, line, y0, y1, x0, x1):
    text, start, end = token
    return dict(text=text, start=start, end=end, line=line, box=[x0, y0, x1, y1])


def _place(words, ox, oy):
    """Mută casetele din coordonatele blocului în cele ale paginii."""
    for word in words:
        x0, y0, x1, y1 = word["box"]
        word["box"] = [ox + x0, oy + y0, ox + x1, oy + y1]
    return words


def _flatten(tokens, lines):
    boxes = [(li, y0, y1, a, b) for li, (y0, y1, ws) in enumerate(lines) for a, b in ws]
    return [_word(t, li, y0, y1, a, b) for t, (li, y0, y1, a, b) in zip(tokens, boxes)]


def _largest_gaps(words, count):
    """Indicii (sortați) celor mai mari `count` goluri dintre componentele unui rând."""
    by_size = sorted(range(len(words) - 1), key=lambda g: -(words[g + 1][0] - words[g][1]))
    return sorted(by_size[:count])


def _cut_line(line_index, y0, y1, components, tokens):
    """Împarte un rând în len(tokens) cuvinte, tăind la cele mai mari goluri."""
    cuts = _largest_gaps(components, len(tokens) - 1)
    boxes, left = [], components[0][0]
    for g in cuts + [len(components) - 1]:
        boxes.append((left, components[g][1]))
        left = components[g + 1][0] if g + 1 < len(components) else left
    return [_word(t, line_index, y0, y1, a, b) for t, (a, b) in zip(tokens, boxes)]


# --- bloc cu mai multe rânduri: cuvintele se împart pe rânduri, apoi pe goluri în fiecare rând ---

def _per_line_words(lines, tokens):
    counts = _words_per_line(lines, tokens)
    if any(k < 1 or k > len(ws) for k, (_, _, ws) in zip(counts, lines)):
        return None

    words, first = [], 0
    for li, ((y0, y1, components), k) in enumerate(zip(lines, counts)):
        words += _cut_line(li, y0, y1, components, tokens[first:first + k])
        first += k
    return words


def _words_per_line(lines, tokens):
    """Estimare după lățimea rândurilor, apoi limitele se ajustează (±3 cuvinte) unde golurile ies cel mai clar în evidență."""
    n, rows = len(tokens), len(lines)
    widths = [ws[-1][1] - ws[0][0] for _, _, ws in lines]
    chars = np.array([len(t) + 1 for t, _, _ in tokens], float)
    middle = (np.cumsum(chars) - chars / 2) / chars.sum()
    edges = np.cumsum(widths) / sum(widths)
    bounds = [int(np.sum(middle < e)) for e in edges[:-1]]

    gaps = [sorted((ws[g + 1][0] - ws[g][1] for g in range(len(ws) - 1)), reverse=True) + [0] for _, _, ws in lines]
    heights = [y1 - y0 for y0, y1, _ in lines]

    def margin(row, k):
        if k < 1 or k > len(gaps[row]):
            return -1e9
        g = gaps[row]
        return 0.5 * heights[row] - g[0] if k == 1 else g[k - 2] - g[k - 1]

    def counts_for(b):
        edges_ = [0] + list(b) + [n]
        return [edges_[i + 1] - edges_[i] for i in range(rows)]

    for _ in range(2):
        for i in range(rows - 1):
            best = None
            for shift in range(-3, 4):
                candidate = list(bounds)
                candidate[i] += shift
                counts = counts_for(candidate)
                if any(c < 1 for c in counts) or sorted(candidate) != candidate:
                    continue
                score = margin(i, counts[i]) + margin(i + 1, counts[i + 1])
                if best is None or score > best[0]:
                    best = (score, candidate)
            if best:
                bounds = best[1]
    return counts_for(bounds)


# --- rezerve: goluri alese global, apoi proporțional cu lungimea textului ---

def _ranked_words(tokens, lines):
    """Alege global cele mai mari goluri ca limite de cuvânt (restul golurilor = interior de cuvânt)."""
    if not lines:
        return None
    components = sum(len(ws) for _, _, ws in lines)
    needed = len(tokens) - len(lines)
    if needed < 0 or components - len(lines) < needed:
        return None

    gaps = sorted(((ws[i + 1][0] - ws[i][1]) / (y1 - y0), li, i)
                  for li, (y0, y1, ws) in enumerate(lines) for i in range(len(ws) - 1))
    cut = {(li, i) for _, li, i in (gaps[-needed:] if needed else [])}

    boxes = []
    for li, (y0, y1, ws) in enumerate(lines):
        left = ws[0][0]
        for i in range(len(ws)):
            if i == len(ws) - 1 or (li, i) in cut:
                boxes.append((li, y0, y1, left, ws[i][1]))
                left = ws[i + 1][0] if i + 1 < len(ws) else left

    if len(boxes) != len(tokens):
        return None
    return [_word(t, li, y0, y1, a, b) for t, (li, y0, y1, a, b) in zip(tokens, boxes)]


def _proportional_words(gray, text, tokens, ox, oy):
    lines = _lines_and_words(gray, config.FALLBACK_GAP_RATIO)
    if not lines:
        height, width = gray.shape
        lines = [(0, height, [(0, width)])]

    spans = [(y0, y1, ws[0][0], ws[-1][1]) for y0, y1, ws in lines]
    total = sum(right - left for _, _, left, right in spans)
    length = max(1, len(text))

    words = []
    for token in tokens:
        _, start, end = token
        c0, c1 = start / length * total, end / length * total
        consumed = 0
        for li, (y0, y1, left, right) in enumerate(spans):
            width = right - left
            if c0 < consumed + width or li == len(spans) - 1:
                x0 = left + max(0, c0 - consumed)
                x1 = left + min(width, max(c1 - consumed, c0 - consumed + 2))
                words.append(_word(token, li, y0, y1, int(x0), int(max(x1, x0 + 2))))
                break
            consumed += width
    return _place(words, ox, oy)
