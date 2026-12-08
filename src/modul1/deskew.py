"""Îndreptarea paginii înainte de OCR (varianța profilului de proiecție orizontală, grosier -> fin).

Lucrează pe o copie în memorie. Pași: (1) rotire cu un unghi global, (2) înclinare locală pe rânduri
(forfecare variabilă pe verticală), pentru pagini fotografiate sau curbate. Returnează și o funcție
`back` care mapează casete din imaginea îndreptată înapoi pe pagina originală.
"""
import cv2
import numpy as np
from PIL import Image
from src.comun import config


def deskew_page(image, local=True, min_angle=config.DESKEW_MIN_ANGLE):
    """image: PIL RGB -> (imagine îndreptată, back, info). back(casetă) -> casetă pe originalul neatins."""
    page = np.array(image)
    height, width = page.shape[:2]
    angle = detect_skew(binarize(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY)))
    info = dict(angle=angle, local=[])

    rotated, to_original = _rotate_without_crop(page, angle)
    profile = _local_profile(rotated, info) if local else None

    new_h, new_w = rotated.shape[:2]
    grid_y, grid_x = np.mgrid[0:new_h, 0:new_w].astype(np.float32)
    if profile is not None:
        # punctul (x, y) din imaginea îndreptată provine din (x, y - (x - cx) * tan(a(y))) a celei rotite
        shear = np.tan(np.radians(profile))[:, None].astype(np.float32)
        grid_y = grid_y - (grid_x - new_w / 2) * shear

    src_x = to_original[0, 0] * grid_x + to_original[0, 1] * grid_y + to_original[0, 2]
    src_y = to_original[1, 0] * grid_x + to_original[1, 1] * grid_y + to_original[1, 2]
    straight = cv2.remap(page, src_x.astype(np.float32), src_y.astype(np.float32), cv2.INTER_CUBIC, borderValue=config.WHITE)

    info["applied"] = bool(abs(angle) >= min_angle or profile is not None)
    back = _BackMapper(src_x, src_y, width, height)
    return Image.fromarray(straight), back, info


class _BackMapper:
    """Mapează casete din imaginea îndreptată pe original. Apelabil; `.quad` dă poligonul de 4 colțuri."""

    def __init__(self, src_x, src_y, width, height):
        self.src_x, self.src_y, self.width, self.height = src_x, src_y, width, height

    def _corners(self, box, rounded):
        h, w = self.src_x.shape
        x0, y0, x1, y1 = [int(round(v)) if rounded else int(v) for v in box]
        x0, x1 = np.clip([x0, x1], 0, w - 1)
        y0, y1 = np.clip([y0, y1], 0, h - 1)
        return x0, y0, x1, y1

    def __call__(self, box):
        x0, y0, x1, y1 = self._corners(box, True)
        rows, cols = [y0, y0, y1, y1], [x0, x1, x0, x1]
        xs, ys = self.src_x[rows, cols], self.src_y[rows, cols]
        return [int(max(0, xs.min())), int(max(0, ys.min())), int(min(self.width, xs.max())), int(min(self.height, ys.max()))]

    def quad(self, box):
        x0, y0, x1, y1 = self._corners(box, False)
        return [[int(self.src_x[y, x]), int(self.src_y[y, x])] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def _rotate_without_crop(page, angle):
    """-> (pagina rotită pe o pânză mai mare, matricea care duce coordonatele rotite în cele originale)."""
    h, w = page.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    rotated = cv2.warpAffine(page, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=config.WHITE)
    return rotated, cv2.invertAffineTransform(matrix)


def _local_profile(rotated, info):
    """Unghiul de corecție pe fiecare rând al paginii rotite, interpolat pe verticală (None dacă pagina e dreaptă)."""
    binary = binarize(cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY))
    anchors = _line_angles(binary)
    if len(anchors) < config.LINE_MIN_ANCHORS:
        anchors = _strip_angles(binary)
    info["local"] = [(int(y), a) for y, a in anchors]

    if len(anchors) < 2 or max(abs(a) for _, a in anchors) < config.LOCAL_MIN_ANGLE:
        return None
    ys = np.array([y for y, _ in anchors])
    angles = np.array([a for _, a in anchors])
    return np.interp(np.arange(rotated.shape[0]), ys, angles)


# --- estimarea unghiului ---

def binarize(gray):
    """Cerneala = 1, fundal = 0."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return (cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).astype(np.uint8)


def _projection_variance(small, angle):
    h, w = small.shape
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(small, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return float(np.var(rotated.sum(1, dtype=np.float64)))


def detect_skew(binary, max_angle=config.SKEW_MAX_ANGLE, coarse=config.SKEW_COARSE, fine=config.SKEW_FINE, width=config.SKEW_WIDTH):
    """Unghiul (grade, sens cv2) cu care trebuie rotită imaginea ca rândurile să fie orizontale."""
    h, w = binary.shape
    small = binary
    if w > width:
        small = cv2.resize(binary, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    small = (small > 0).astype(np.uint8)
    if small.sum() < config.SKEW_MIN_INK:
        return 0.0

    best = max(np.arange(-max_angle, max_angle + coarse, coarse), key=lambda a: _projection_variance(small, float(a)))
    refined = max(np.arange(best - coarse - fine, best + coarse + fine + 1e-6, fine),
                  key=lambda a: _projection_variance(small, float(a)))
    return round(float(refined), 2)


def _line_angles(binary, min_width_frac=config.LINE_MIN_WIDTH_FRAC, max_angle=config.LINE_MAX_ANGLE):
    """[(y centru, unghi de corecție)] pentru fiecare rând lung: componente după închidere morfologică orizontală."""
    h, w = binary.shape
    min_width, height, divisor = config.LINE_KERNEL
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(min_width, w // divisor), height))
    closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)

    out = []
    for i in range(1, count):
        x, y, bw, bh, _ = stats[i]
        if bw < min_width_frac * w or bh < config.LINE_MIN_HEIGHT or bh > config.LINE_MAX_HEIGHT_FRAC * h:    # doar rânduri lungi și subțiri
            continue
        line = (binary[y:y + bh, x:x + bw] * (labels[y:y + bh, x:x + bw] == i)).astype(np.uint8)
        padded = np.pad(line, ((bh, bh), (0, 0)))                  # loc pentru rotirea de test
        angle = detect_skew(padded, max_angle, config.SKEW_COARSE, config.SKEW_FINE)
        if abs(angle) >= max_angle - config.LINE_LIMIT_MARGIN:                           # lipit de limită = nesigur (semnătură, desen)
            continue
        out.append((float(centroids[i][1]), angle))
    return sorted(out)


def _strip_angles(binary, strips=config.STRIPS, max_angle=config.LINE_MAX_ANGLE):
    """[(y centru, unghi)] pe benzi orizontale cu suficient text."""
    h = binary.shape[0]
    bounds = [(int(i * h / strips), int((i + 1) * h / strips)) for i in range(strips)]
    ink = [binary[y0:y1].sum() for y0, y1 in bounds]
    median = np.median([v for v in ink if v > 0] or [1])
    return [((y0 + y1) / 2, detect_skew(binary[y0:y1], max_angle, config.SKEW_COARSE, config.STRIP_FINE))
            for (y0, y1), amount in zip(bounds, ink) if amount >= config.STRIP_MIN_INK * median]
