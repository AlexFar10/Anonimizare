"""Îndreptare (deskew) pentru OCR, adaptată din preprocessing.py al studentului (varianța profilului de proiecție orizontală, grosier->fin).
Lucrează doar pe o COPIE în memorie; returnează și o funcție `back` care mapează casete din imaginea îndreptată înapoi pe pagina originală.
Pași: (1) unghi global (rotire), (2) înclinare locală pe benzi orizontale (forfecare variabilă pe verticală), pentru pagini fotografiate/curbate."""
import numpy as np, cv2
from PIL import Image

def binarize(gray):
    return (cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0).astype(np.uint8)

def _var(small, angle):
    h, w = small.shape; M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return float(np.var(r.sum(1, dtype=np.float64)))

def detect_skew(binary, max_angle=10.0, coarse=0.5, fine=0.1, width=800):
    """Unghiul (grade) cu care trebuie rotită imaginea (cv2, + = trigonometric) ca rândurile să fie orizontale."""
    h, w = binary.shape
    small = cv2.resize(binary, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA) if w > width else binary
    small = (small > 0).astype(np.uint8)
    if small.sum() < 50: return 0.0
    c = max(np.arange(-max_angle, max_angle + coarse, coarse), key=lambda a: _var(small, float(a)))
    f = max(np.arange(c - coarse - fine, c + coarse + fine + 1e-6, fine), key=lambda a: _var(small, float(a)))
    return round(float(f), 2)

def _strip_angles(binary, n=8, max_angle=6.0):
    """Unghiul de corecție pe n benzi orizontale (None dacă banda are prea puțin text)."""
    h, w = binary.shape; ink = [binary[int(i * h / n):int((i + 1) * h / n)].sum() for i in range(n)]
    med = np.median([v for v in ink if v > 0] or [1]); out = []
    for i in range(n):                                # bandă fără text suficient (ex. doar semnătură) -> nu se estimează
        y0, y1 = int(i * h / n), int((i + 1) * h / n)
        out.append(((y0 + y1) / 2, detect_skew(binary[y0:y1], max_angle, 0.5, 0.25) if ink[i] >= 0.5 * med else None))
    return out

def _line_angles(binary, min_w_frac=0.15, max_angle=6.0):
    """Unghi de corecție pentru fiecare rând lung (componentă după închidere morfologică orizontală, ca în segmentation.py al studentului). -> [(y_centru, unghi)]"""
    h, w = binary.shape; k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 45), 5))
    closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(closed, connectivity=8); out = []
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        if bw < min_w_frac * w or bh < 8 or bh > 0.08 * h: continue      # doar rânduri lungi și subțiri (nu imagini/blocuri mari)
        crop = (binary[y:y + bh, x:x + bw] * (lab[y:y + bh, x:x + bw] == i)).astype(np.uint8)
        pad = np.pad(crop, ((bh, bh), (0, 0)))                               # loc pentru rotire de test
        a = detect_skew(pad, max_angle, 0.5, 0.1)
        if abs(a) >= max_angle - 0.6: continue                                # estimare lipită de limită = nesigură (semnătură, ștampilă, desen)
        out.append((float(cen[i][1]), a))
    return sorted(out)

def deskew_page(im, local=True, min_angle=0.15):
    """im: PIL RGB. -> (im_îndreptat, back, info). back([x0,y0,x1,y1]) -> casetă pe imaginea originală."""
    a = np.array(im); gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); h, w = gray.shape
    ang = detect_skew(binarize(gray)); info = dict(angle=ang, local=[])
    # pânza îndreptată: rotire globală fără tăiere
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1]); W2, H2 = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += W2 / 2 - w / 2; M[1, 2] += H2 / 2 - h / 2; Minv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(a, M, (W2, H2), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    prof = None                                       # a(y): corecție locală pe benzi, interpolată
    if local:
        bin_rot = binarize(cv2.cvtColor(rot, cv2.COLOR_RGB2GRAY)); good = _line_angles(bin_rot)           # 1) pe fiecare rând
        if len(good) < 3: good = [(y, v) for y, v in _strip_angles(bin_rot) if v is not None]               # 2) altfel, pe benzi
        info["local"] = [(int(y), v) for y, v in good]
        if len(good) >= 2 and max(abs(v) for _, v in good) >= 0.4:
            ys = np.array([g[0] for g in good]); vs = np.array([g[1] for g in good])
            prof = np.interp(np.arange(H2), ys, vs)
    gy, gx = np.mgrid[0:H2, 0:W2].astype(np.float32)
    if prof is not None:
        # forfecare: punct (x,y) din imaginea îndreptată provine din (x, y - (x-cx)*tan(a(y))) a imaginii rotite
        ry = gy - (gx - W2 / 2) * np.tan(np.radians(prof))[:, None].astype(np.float32); rx = gx
    else: rx, ry = gx, gy
    ox = Minv[0, 0] * rx + Minv[0, 1] * ry + Minv[0, 2]; oy = Minv[1, 0] * rx + Minv[1, 1] * ry + Minv[1, 2]   # coordonate în originalul
    out = cv2.remap(a, ox.astype(np.float32), oy.astype(np.float32), cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    info["applied"] = bool(abs(ang) >= min_angle or prof is not None)
    def back(box):
        x0, y0, x1, y1 = [int(round(v)) for v in box]; x0, x1 = np.clip([x0, x1], 0, W2 - 1); y0, y1 = np.clip([y0, y1], 0, H2 - 1)
        xs = ox[[y0, y0, y1, y1], [x0, x1, x0, x1]]; ys = oy[[y0, y0, y1, y1], [x0, x1, x0, x1]]
        return [int(max(0, xs.min())), int(max(0, ys.min())), int(min(w, xs.max())), int(min(h, ys.max()))]
    def back_quad(box):   # cele 4 colțuri (sus-stânga, sus-dreapta, jos-dreapta, jos-stânga) pe originalul: poligonul real al blocului înclinat
        x0, y0, x1, y1 = [int(v) for v in box]; x0, x1 = np.clip([x0, x1], 0, W2 - 1); y0, y1 = np.clip([y0, y1], 0, H2 - 1)
        return [[int(ox[y, x]), int(oy[y, x])] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    back.quad = back_quad
    return Image.fromarray(out), back, info
