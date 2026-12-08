"""Generează pagini fictive (A4, 200 dpi) cu text drept + variante înclinate. Ground truth în gt.json.
Folosire: python make_testset.py out_dir"""
import sys, os, json, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

W, H = 1654, 2339
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
def cnp(s, aa, ll, zz, jj, nnn):
    d = f"{s}{aa:02}{ll:02}{zz:02}{jj:02}{nnn:03}"; w = "279146358279"
    c = sum(int(a) * int(b) for a, b in zip(d, w)) % 11; return d + str(1 if c == 10 else c)

CNP = cnp(1, 85, 3, 12, 40, 1); CNP2 = cnp(2, 90, 7, 24, 22, 5)
LINES = [  # (text, size, x, y, bold-ish)
 ("DECLARAȚIE", 54, 600, 150),
 ("Nr. 4521 din 03.12.2026", 30, 560, 235),
 ("Subsemnatul Popescu Ion-Andrei, născut la data de 12.03.1985, domiciliat în", 32, 130, 340),
 ("București, Str. Victoriei nr. 25, sector 1, posesor al CI seria RX nr. 123456,", 32, 130, 392),
 (f"CNP {CNP}, declar pe propria răspundere că datele de mai jos sunt reale.", 32, 130, 444),
 ("Societatea Tehnoserv Construct SRL, reprezentată de Ionescu Maria, a încheiat", 32, 130, 530),
 ("contractul cu domnul Georgescu Vasile din Cluj-Napoca, în data de 15.11.2026.", 32, 130, 582),
 ("Plata se va face în contul IBAN RO49AAAA1B31007593840000.", 32, 130, 634),
 ("Date de contact:", 32, 130, 760),
 ("Email: ion.popescu@example.com", 32, 130, 812),
 ("Telefon: 0722 123 456", 32, 130, 864),
 (f"CNP: {CNP2}", 32, 130, 916),
 ("Martori: Dumitrescu Elena și Stoica Radu, ambii din Timișoara.", 32, 130, 1040),
 ("Prezenta declarație a fost dată astăzi, 03.12.2026, în două exemplare originale,", 32, 130, 1092),
 ("câte unul pentru fiecare parte, fiecare având aceeași valoare juridică.", 32, 130, 1144),
 ("Semnătura,", 32, 1100, 1450),
]
GT = {"PERSON": ["Popescu Ion-Andrei", "Ionescu Maria", "Georgescu Vasile", "Dumitrescu Elena", "Stoica Radu"],
      "LOCATION": ["București", "Cluj-Napoca", "Timișoara"], "RO_CNP": [CNP, CNP2], "PHONE_NUMBER": ["0722 123 456"],
      "EMAIL_ADDRESS": ["ion.popescu@example.com"], "IBAN_CODE": ["RO49AAAA1B31007593840000"], "DATE_TIME": ["12.03.1985", "15.11.2026"]}

def page():
    im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im)
    for t, sz, x, y in LINES: d.text((x, y), t, font=ImageFont.truetype(FONT, sz), fill=(20, 20, 20))
    pts = [(1080, 1560), (1130, 1500), (1190, 1620), (1240, 1520), (1310, 1640), (1380, 1540), (1470, 1600)]   # semnătură
    d.line(pts, fill=(25, 25, 90), width=4, joint="curve")
    return im

def label_map():
    """Hartă de etichete (id entitate GT în pixeli) pe pagina dreaptă; se deformează la fel ca pagina -> poziții GT corecte."""
    lab = Image.new("L", (W, H), 0); d = ImageDraw.Draw(lab); ents = []
    for typ, vals in GT.items():
        for v in vals:
            for t, sz, x, y in LINES:
                if v in t:
                    f = ImageFont.truetype(FONT, sz); x0 = x + f.getlength(t[:t.index(v)]); x1 = x0 + f.getlength(v)
                    ents.append(dict(id=len(ents) + 1, type=typ, text=v)); d.rectangle([x0, y, x1, y + int(sz * 1.2)], fill=len(ents)); break
    return lab, ents

def rot(im, deg, interp=cv2.INTER_CUBIC):
    a = np.array(im); M = cv2.getRotationMatrix2D((W/2, H/2), deg, 1.0)
    return Image.fromarray(cv2.warpAffine(a, M, (W, H), flags=interp, borderValue=(255, 255, 255) if a.ndim == 3 else 0))

def local_tilt(im, top_deg, bot_deg, interp=cv2.INTER_CUBIC):
    """Înclinare diferită pe verticală: unghiul crește liniar de sus (top_deg) la jos (bot_deg) — ca pagina fotografiată/curbată."""
    a = np.array(im); ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = np.radians(top_deg + (bot_deg - top_deg) * ys / H); cx = W / 2
    ymap = ys + (xs - cx) * np.tan(ang)          # deplasare verticală proporțională cu x -> rândurile se înclină local
    return Image.fromarray(cv2.remap(a, xs, ymap, interp, borderValue=(255, 255, 255) if a.ndim == 3 else 0))

def top_lines_tilt(im, bands, interp=cv2.INTER_CUBIC):
    """Ca în captura lui Alex: primele rânduri înclinate diferit. Fiecare bandă (y0,y1,grade) se rotește singură pe pânza întreagă (fără tăiere), restul rămâne drept."""
    a = np.array(im); rgb = a.ndim == 3; bg = 255 if rgb else 0; out = a.copy()
    for y0, y1, deg in bands: out[y0:y1] = bg
    for y0, y1, deg in bands:
        canvas = np.full_like(a, bg); canvas[y0:y1] = a[y0:y1]
        r = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((W/2, (y0+y1)/2), deg, 1.0), (W, H), flags=interp, borderValue=(255, 255, 255) if rgb else 0)
        out = np.minimum(out, r) if rgb else np.maximum(out, r)
    return Image.fromarray(out)

def scan_noise(im, seed=0):
    a = np.array(im).astype(np.float32); rng = np.random.default_rng(seed)
    a = cv2.GaussianBlur(a, (0, 0), 0.8) + rng.normal(0, 4, a.shape); return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); base = page()
    lab, ents = label_map(); N = cv2.INTER_NEAREST
    ops = {"00_drept": lambda im, i=cv2.INTER_CUBIC: im, "01_rot2": lambda im, i=cv2.INTER_CUBIC: rot(im, 2.0, i), "02_rot-3.5": lambda im, i=cv2.INTER_CUBIC: rot(im, -3.5, i),
           "03_rot5": lambda im, i=cv2.INTER_CUBIC: rot(im, 5.0, i), "04_local_sus_inclinat": lambda im, i=cv2.INTER_CUBIC: local_tilt(im, 4.0, 0.0, i),
           "06_primele_randuri": lambda im, i=cv2.INTER_CUBIC: top_lines_tilt(im, [(320, 375, 2.5), (375, 430, 1.2)], i),
           "05_local_mixt": lambda im, i=cv2.INTER_CUBIC: local_tilt(rot(im, 1.5, i), 3.0, -2.0, i)}
    for k, f in ops.items():
        scan_noise(f(base)).save(os.path.join(out, k + ".png")); Image.fromarray(np.array(f(lab, N)).astype(np.uint8)).save(os.path.join(out, k + "_gt.png"))
    json.dump(dict(entities=ents, types=GT), open(os.path.join(out, "gt.json"), "w"), ensure_ascii=False, indent=1); print(list(ops), len(ents))
