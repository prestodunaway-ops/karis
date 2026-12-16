"""'What if Betelgeuse exploded?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
usage: python3 render.py BUILD [--stills t1,t2] [--workers N] [--one]"""
import sys, os, math, json, time, argparse, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "black-hole-fall"))
import assets  # procedural textures from the black-hole Short

W, H, FPS = 1080, 1920, 60
f32 = np.float32
TAU = 2 * math.pi
ap = argparse.ArgumentParser()
ap.add_argument("build"); ap.add_argument("--stills"); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--one", action="store_true")
args = ap.parse_args()
B = args.build
TL = json.load(open(f"{B}/timeline.json"))
DUR, CL = TL["duration"], TL["clauses"]
SCENES = []
for c in CL:
    if not SCENES or SCENES[-1]["name"] != c["scene"]:
        SCENES.append({"name": c["scene"], "start": 0.0 if not SCENES else c["start"] - 0.12, "cl": []})
    SCENES[-1]["cl"].append(c["start"])
for i, s in enumerate(SCENES):
    s["end"] = SCENES[i + 1]["start"] if i + 1 < len(SCENES) else DUR
SC = {s["name"]: s for s in SCENES}


def sm(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ease(x):
    return float(sm(x))


# ------------------------------------------------------------------ assets
fbm = assets.fbm
RIDGE_Y = 1500


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.4), int(H * 1.4), seed=17)}
    A["gran1"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=61, wrap_x=True)
    A["gran2"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=62, wrap_x=True)
    A["cells1"] = fbm(512, 1024, 7, 4, 5, 0.55, seed=81, wrap_x=True)
    A["cells2"] = fbm(512, 1024, 7, 4, 5, 0.55, seed=82, wrap_x=True)
    A["fil"] = fbm(512, 1024, 24, 6, 6, 0.62, seed=71, wrap_x=True)
    A["fil2"] = fbm(512, 1024, 8, 3, 5, 0.55, seed=72, wrap_x=True)
    # landscape: ridge line + pine trees, as masks
    r = np.random.default_rng(5)
    ridge = RIDGE_Y - 110 * fbm(16, W, 5, 2, 6, 0.5, seed=73)[8]
    land = (np.arange(H)[:, None] >= ridge[None, :]).astype(f32)
    trees = np.zeros((H, W), np.uint8); shadows = np.zeros((H, W), np.uint8)
    for x in sorted(r.uniform(-20, W + 20, 46)):
        xi = int(np.clip(x, 0, W - 1)); base = int(ridge[xi]) + 6
        hgt = r.uniform(70, 210); wid = hgt * r.uniform(0.28, 0.38)
        for k in range(4):
            y0 = base - hgt * (0.18 + 0.22 * k); y1 = y0 - hgt * 0.42; w_ = wid * (1 - 0.2 * k)
            cv2.fillPoly(trees, [np.array([[x - w_ / 2, y0], [x + w_ / 2, y0], [x, y1]], np.int32)], 1)
        cv2.rectangle(trees, (int(x - 3), int(base - hgt * 0.2)), (int(x + 3), base + 4), 1, -1)
        L = hgt * 1.3
        cv2.fillPoly(shadows, [np.array([[x - wid * 0.3, base], [x + wid * 0.3, base], [x + L * 0.9 + wid * 0.2, base + L * 0.55], [x + L * 0.9 - wid * 0.4, base + L * 0.62]], np.int32)], 1)
    A["land"] = np.maximum(land, trees.astype(f32))
    A["trees"] = trees.astype(f32)
    A["shadow"] = cv2.GaussianBlur((shadows.astype(f32) * land * (1 - trees)), (0, 0), 2.5)
    A["ground"] = land * (1 - trees)
    A["gnoise"] = fbm(H, W, 30, 50, 5, 0.6, seed=74)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
LAND, TREES, GROUND, SHADOW, GN = A["land"][..., None], A["trees"][..., None], A["ground"][..., None], A["shadow"][..., None], A["gnoise"][..., None]


def sky(tg, gain=1.0, drift=(4, -3), zoom=1.0):
    s = A["sky"]; sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * tg; oy = (sh - H) / 2 + drift[1] * tg
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def region(cx, cy, R, pad=1.15):
    m = int(R * pad) + 4
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    return x0, x1, y0, y1


def glow(img, x, y, r, col, amp):
    x0, x1, y0, y1 = region(x, y, r, 4.0)
    if x1 <= x0 or y1 <= y0 or amp <= 0:
        return
    d2 = ((XX[y0:y1, x0:x1] - x) ** 2 + (YY[y0:y1, x0:x1] - y) ** 2) / (r * r)
    img[y0:y1, x0:x1] += (np.exp(-d2) * amp)[..., None] * np.array(col, f32)


def spikes(img, x, y, L, amp, col=(1.0, 1.0, 1.0), ang=12):
    if amp <= 0:
        return
    lay = np.zeros((H, W), f32)
    for a in (ang, ang + 90):
        dx, dy = math.cos(math.radians(a)) * L, math.sin(math.radians(a)) * L
        cv2.line(lay, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), 1.0, 3, cv2.LINE_AA)
    fall = np.exp(-np.sqrt((XX - x) ** 2 + (YY - y) ** 2) / (L * 0.3))
    img += (cv2.GaussianBlur(lay, (0, 0), 2) * fall * amp)[..., None] * np.array(col, f32)


# ------------------------------------------------------------------ red supergiant & remnant
def draw_star(img, cx, cy, R, t, gain=1.0, col=(1.0, 0.22, 0.05), cell=0.0, halo=1.0):
    if R < 1 or gain <= 0:
        return
    x0, x1, y0, y1 = region(cx, cy, R, 1.9)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d = np.sqrt(x * x + y * y); inside = d < 1
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    lat = np.arcsin(np.clip(-y, -1, 1)); lon = np.arctan2(x, np.maximum(z, 1e-3))
    ta, tb = ("gran1", "gran2") if cell > 0.5 else ("cells1", "cells2")
    th, tw = A[ta].shape
    mx = ((((lon + t * 0.03) / TAU) % 1) * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    w = 0.5 + 0.5 * math.sin(t * 0.9)
    g = cv2.remap(A[ta], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * w + \
        cv2.remap(A[tb], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * (1 - w)
    g = sm((g - 0.25) / 0.55)
    limb = 0.18 + 0.82 * z ** 0.8
    surf = np.array(col, f32) * 0.95 * (limb * (0.3 + 1.0 * g))[..., None]
    surf += np.array([1.0, 0.55, 0.2], f32) * ((z ** 6) * g * 0.2)[..., None]
    corona = np.exp(-np.maximum(d - 1, 0) / 0.12) * (~inside) * halo
    out = img[y0:y1, x0:x1]
    out += corona[..., None] * np.array(col, f32) * 0.9 * gain
    out[:] = np.where(inside[..., None], surf * gain + out * (1 - gain), out)


def remnant(img, cx, cy, Rr, t, amp=1.0):
    if Rr < 2 or amp <= 0:
        return
    x0, x1, y0, y1 = region(cx, cy, Rr, 1.45)
    if x1 <= x0 or y1 <= y0:
        return
    x = XX[y0:y1, x0:x1] - cx; y = YY[y0:y1, x0:x1] - cy
    r = np.sqrt(x * x + y * y) / Rr; ang = (np.arctan2(y, x) / TAU) % 1
    fh, fw = A["fil"].shape
    mx = (ang * fw).astype(f32)
    f2 = cv2.remap(A["fil2"], mx, (np.clip(r, 0, 2) * 60 + 40).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    rr = r * (1 + 0.14 * (f2 - 0.5))
    f = cv2.remap(A["fil"], mx, (np.clip(rr, 0, 2) * 180 + t * 4).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fil = sm((f - 0.45) / 0.3) ** 1.5
    shell = np.exp(-((rr - 1) / 0.07) ** 2) * (0.35 + 1.6 * fil)
    inner = np.exp(-((rr - 0.78) / 0.16) ** 2) * fil * 1.1
    core = np.exp(-(rr / 0.45) ** 2) * (0.25 + 0.4 * fil)
    add = shell[..., None] * np.array([0.35, 0.8, 1.7], f32) + inner[..., None] * np.array([1.7, 0.35, 0.3], f32) + core[..., None] * np.array([0.7, 0.25, 0.6], f32)
    img[y0:y1, x0:x1] += add * amp


# ------------------------------------------------------------------ night landscape with Orion
BET = (360, 430)
ORION = {"Betelgeuse": (360, 430, 1.25, (1.0, 0.42, 0.16)), "Meissa": (545, 330, 0.55, (0.8, 0.85, 1.0)),
         "Bellatrix": (735, 480, 0.85, (0.75, 0.82, 1.0)), "Mintaka": (630, 810, 0.8, (0.8, 0.86, 1.0)),
         "Alnilam": (560, 850, 0.9, (0.8, 0.86, 1.0)), "Alnitak": (490, 890, 0.85, (0.8, 0.86, 1.0)),
         "Saiph": (420, 1215, 0.8, (0.75, 0.82, 1.0)), "Rigel": (775, 1165, 1.2, (0.68, 0.78, 1.0))}
EDGES = [("Betelgeuse", "Meissa"), ("Meissa", "Bellatrix"), ("Betelgeuse", "Alnitak"), ("Bellatrix", "Mintaka"),
         ("Mintaka", "Alnilam"), ("Alnilam", "Alnitak"), ("Alnitak", "Saiph"), ("Mintaka", "Rigel")]


def night(tg, sn=0.0, day=0.0, betel=1.0, lines=0.0, rem=0.0, ground_lit=0.0, zoom=1.0):
    img = sky(tg, 0.75 * (1 - day))
    g = (YY / H)[..., None]
    img += np.array([0.02, 0.035, 0.07], f32) * np.clip((g - 0.45) * 2.5, 0, 1) * (1 - day)
    if lines > 0:
        lay = np.zeros_like(img)
        for a, b in EDGES:
            if b == "Betelgeuse" or a == "Betelgeuse":
                k = betel
            else:
                k = 1.0
            pa, pb = ORION[a], ORION[b]
            cv2.line(lay, pa[:2], pb[:2], (0.35 * k, 0.45 * k, 0.8 * k), 2, cv2.LINE_AA)
        img += lay * lines * 0.6 * (1 - day)
    for name, (x, y, m, col) in ORION.items():
        b = m * (1 - day)
        if name == "Betelgeuse":
            b *= betel
        glow(img, x, y, 5 * m, col, 2.5 * b); glow(img, x, y, 18 * m, col, 0.25 * b)
    remnant(img, BET[0], BET[1], 70, tg, rem)
    if sn > 0:
        glow(img, BET[0], BET[1], 700, (0.35, 0.45, 0.75), 0.6 * sn)
        glow(img, BET[0], BET[1], 160, (0.8, 0.85, 1.0), 1.4 * sn)
        glow(img, BET[0], BET[1], 22, (1.0, 1.0, 1.0), 9.0 * sn)
        spikes(img, BET[0], BET[1], 420 * min(1, sn) + 60, 3.0 * min(sn, 1.3), (0.85, 0.9, 1.0))
    if day > 0:
        sk = np.array([0.06, 0.18, 0.55], f32) * (1 - g) + np.array([0.45, 0.62, 0.9], f32) * g
        img = img * (1 - day) + sk * day + img * day * 0.0
        if sn > 0:
            glow(img, BET[0], BET[1], 26, (1.0, 1.0, 1.0), 4.0 * sn * day)
            glow(img, BET[0], BET[1], 110, (0.9, 0.95, 1.0), 0.35 * sn * day)
    # landscape
    nightland = np.array([0.004, 0.005, 0.008], f32)
    lit = np.array([0.03, 0.04, 0.065], f32) * (0.7 + 0.6 * GN) * ground_lit * (1 - 0.9 * SHADOW)
    dayg = np.array([0.05, 0.09, 0.035], f32) * (0.7 + 0.6 * GN); dayt = np.array([0.012, 0.03, 0.014], f32)
    land = GROUND * (nightland + lit) + TREES * nightland
    land = land * (1 - day) + (GROUND * dayg + TREES * dayt) * day
    img = img * (1 - LAND) + land
    if zoom != 1.0:
        M = cv2.getRotationMatrix2D(BET, 0, zoom)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img


# ------------------------------------------------------------------ scenes (t local, d duration, c clause starts local)
def sc_hook(t, d, c, tg):
    z = 1 + 0.9 * ease((t - (d - 1.3)) / 1.3) ** 2
    img = night(tg, lines=ease((t - 0.3) / 1.2), zoom=z)
    if t > c[1]:
        a = ease((t - c[1]) / 0.3)
        cx, cy = W / 2 + (BET[0] - W / 2), BET[1]
        cv2.circle(img, (int(cx), int(cy)), int(38 + 5 * math.sin(t * 7)), (1.4 * a, 0.5 * a, 0.2 * a), 3, cv2.LINE_AA)
    return img


C0 = (540, 900); AU = 93.0


def sc_giant(t, d, c, tg):
    img = sky(tg, 0.6)
    grow = ease((t - c[1] - 0.3) / 1.4) ** 1.5
    R = 9 + (3.55 * AU - 9) * grow
    for rr, colr in ((1.0, (0.3, 0.55, 1.0)), (1.52, (1.0, 0.45, 0.3)), (5.2, (0.9, 0.75, 0.55))):
        cv2.circle(img, C0, int(rr * AU), tuple(0.5 * v for v in colr), 2, cv2.LINE_AA)
    for rr, colr, per, sz in ((1.0, (0.4, 0.7, 1.6), 4.0, 7), (1.52, (1.6, 0.6, 0.35), 6.0, 6), (5.2, (1.4, 1.1, 0.8), 14.0, 11)):
        a = tg * TAU / per + rr
        cv2.circle(img, (int(C0[0] + math.cos(a) * rr * AU), int(C0[1] + math.sin(a) * rr * AU)), sz, colr, -1, cv2.LINE_AA)
    col = tuple(np.array([1.0, 0.85, 0.5]) * (1 - grow) + np.array([1.0, 0.22, 0.05]) * grow)
    draw_star(img, C0[0], C0[1], R, tg, 1.0, col, cell=0.0 if grow > 0.5 else 1.0, halo=0.5 + 0.5 * grow)
    glow(img, C0[0], C0[1], 20, (1.0, 0.85, 0.5), 1.5 * (1 - grow))
    return img


def sc_collapse(t, d, c, tg):
    tc = c[1] + 0.45
    k = ease((t - tc) / 0.55)
    sh = 0 if t < tc else 14 * (1 - k) * math.sin(t * 90)
    img = sky(tg, 0.5)
    R = (560 + 25 * math.sin(t * 3)) * (1 - k ** 2) * (1 + 0.04 * ease(t / tc))
    dim = 1 - 0.35 * ease((t - c[0]) / (tc - c[0]))
    if R > 2:
        draw_star(img, W / 2 + sh, 900, R, tg, dim)
    if t > tc - 0.2:
        lay = np.zeros_like(img)
        rr = np.random.default_rng(3)
        for i in range(140):
            a = rr.random() * TAU; ph = rr.random()
            r1 = 900 * (1 - ((t * 1.8 + ph) % 1)); L = 90
            if r1 > 40:
                cv2.line(lay, (int(W / 2 + math.cos(a) * r1), int(900 + math.sin(a) * r1)), (int(W / 2 + math.cos(a) * (r1 + L)), int(900 + math.sin(a) * (r1 + L))), (1.2, 0.5, 0.2), 2, cv2.LINE_AA)
        img += lay * ease((t - tc + 0.2) / 0.3) * (1 - 0.6 * ease((t - tc - 0.6) / 1))
        core = ease((t - tc) / 0.5) * (1 + 1.5 * ease((t - (d - 0.6)) / 0.6))
        glow(img, W / 2, 900, 14, (0.8, 0.9, 1.0), 6 * core); glow(img, W / 2, 900, 90, (0.5, 0.6, 1.0), 0.8 * core)
    return img


def sc_boom(t, d, c, tg):
    s = 18 * math.exp(-t / 0.4)
    r = np.random.default_rng(int(tg * 600)).normal(size=2) * s
    img = sky(tg, 0.55, zoom=1 + 0.01 * t)
    cx, cy = W / 2 + r[0], 900 + r[1]
    Rr = 60 + 640 * (1 - math.exp(-t / 1.4))
    remnant(img, cx, cy, Rr, tg, 1.4 * (1 - 0.3 * ease(t / d)))
    glow(img, cx, cy, 260, (0.6, 0.7, 1.0), 2.5 * math.exp(-t / 1.2) + 0.4)
    glow(img, cx, cy, 30, (1.0, 1.0, 1.0), 10)
    spikes(img, cx, cy, 520, 2.2, (0.85, 0.9, 1.0), 30)
    return img + 8.0 * math.exp(-t / 0.1)


def sc_sky(t, d, c, tg):
    day = ease((t - c[3] - 0.2) / 1.0)
    gl = ease((t - c[2]) / 0.8)
    return night(tg, sn=1.0 + 0.05 * math.sin(t * 13), day=day, lines=0.0, ground_lit=0.35 + 0.65 * gl)


DIST_E = (250, 1120)


def sc_safe(t, d, c, tg):
    img = sky(tg, 0.7)
    BX = (800, 430)
    remnant(img, BX[0], BX[1], 60, tg, 1.4); glow(img, BX[0], BX[1], 12, (1, 1, 1), 6); glow(img, BX[0], BX[1], 120, (0.4, 0.5, 0.9), 0.5)
    glow(img, DIST_E[0], DIST_E[1], 8, (0.5, 0.75, 1.5), 4); glow(img, DIST_E[0], DIST_E[1], 30, (0.3, 0.5, 1.0), 0.5)
    k = ease((t - c[1]) / 1.2)
    if k > 0:
        p0 = np.array(DIST_E, float); p1 = np.array(BX, float)
        n = int(26 * k)
        for i in range(n):
            a = p0 + (p1 - p0) * (i / 26 + 0.004); b = p0 + (p1 - p0) * ((i + 0.6) / 26)
            cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (0.9, 0.9, 1.0), 3, cv2.LINE_AA)
    dz = ease((t - c[2]) / 0.6)
    if dz > 0:
        lay = np.zeros_like(img)
        dist = math.hypot(BX[0] - DIST_E[0], BX[1] - DIST_E[1]); rz = int(dist * 50 / 550 * 1.0)
        cv2.circle(lay, BX, rz, (0.7, 0.05, 0.03), -1, cv2.LINE_AA)
        img += lay * 0.5 * dz
        cv2.circle(img, BX, rz, (1.6 * dz, 0.2 * dz, 0.15 * dz), 3, cv2.LINE_AA)
    return img


def sc_after(t, d, c, tg):
    f = 1 - ease(t / (c[1] + 0.3))
    img = night(tg, sn=0.8 * f, betel=0.0, lines=ease((t - 0.2) / 0.6), rem=0.5 * ease((t - c[1]) / 1.0))
    return img


def sc_outro(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.03 * t)
    remnant(img, W / 2, 900, 380 + 25 * t, tg, 1.3)
    glow(img, W / 2, 900, 8, (1, 1, 1), 3)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(hook=sc_hook, giant=sc_giant, collapse=sc_collapse, boom=sc_boom, sky=sc_sky, safe=sc_safe, after=sc_after, outro=sc_outro)


def scene_img(i, tg):
    s = SCENES[i]
    return RENDER[s["name"]](tg - s["start"], s["end"] - s["start"], [x - s["start"] for x in s["cl"]], tg)


# ------------------------------------------------------------------ text overlay
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
_f = {}


def font(sz):
    if sz not in _f:
        _f[sz] = ImageFont.truetype(FONT, sz)
    return _f[sz]


CHUNKS = []
for c in CL:
    words = c["text"].upper().replace(",", "").replace("...", " ").replace(".", " ").split()
    groups, cur = [], []
    for w_ in words:
        cur.append(w_)
        if len(cur) == 3 or len(" ".join(cur)) > 13:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    tot = sum(len(" ".join(g)) + 3 for g in groups); t0 = c["start"]
    for g in groups:
        dt = (c["end"] - c["start"]) * (len(" ".join(g)) + 3) / tot
        CHUNKS.append([t0, t0 + dt, g]); t0 += dt
for i, ch in enumerate(CHUNKS):
    nxt = CHUNKS[i + 1][0] if i + 1 < len(CHUNKS) else ch[1] + 0.6
    ch[1] = min(nxt, ch[1] + 0.5)

HL = {"RED", "BETELGEUSE", "EXPLODE", "HUGE", "SUN", "MARS", "CORE", "COLLAPSES", "SECOND", "EXPLODES", "SUPERNOVA", "BILLIONS",
      "MOON", "SHADOWS", "DAYLIGHT", "PANIC", "FIVE", "HUNDRED", "FAR", "FADES", "SHOULDER", "FOLLOW", "ORION", "FOREVER"}


def overlay(fr, tg):
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    for t0, t1, words in CHUNKS:
        if t0 <= tg < t1:
            k = min(1, (tg - t0) / 0.08)
            size = int(112 * (1.2 - 0.2 * k))
            tot = sum(dr.textlength(w_, font=font(size)) for w_ in words) + size * 0.28 * (len(words) - 1)
            if tot > W * 0.88:
                size = int(size * W * 0.88 / tot); tot = W * 0.88
            x = W / 2 - tot / 2
            for w_ in words:
                colr = (255, 196, 40) if w_.strip("?!.,") in HL else (255, 255, 255)
                dr.text((x, H * 0.7), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, size // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=8, x=W / 2, anchor="mm"):
        dr.text((x, y), s, font=font(sz), anchor=anchor, fill=col, stroke_width=sw, stroke_fill=(0, 0, 0))
    hk, gi, co, bo, sk, sa, af, ou = (SC[n] for n in ("hook", "giant", "collapse", "boom", "sky", "safe", "after", "outro"))
    if tg < gi["start"]:
        big("WHAT IF BETELGEUSE", 160, 72); big("EXPLODED?", 250, 100, (255, 140, 60))
        if tg > hk["cl"][1] and tg < gi["start"] - 1.0:
            big("BETELGEUSE", 500, 40, (255, 150, 90), 5, x=BET[0])
    elif tg < co["start"]:
        grow = ease((tg - gi["cl"][1] - 0.3) / 1.4)
        if grow < 0.6:
            big("EARTH", C0[1] + AU + 26, 32, (130, 190, 255), 5, x=C0[0])
            big("MARS", C0[1] - 1.52 * AU - 24, 32, (255, 140, 100), 5, x=C0[0])
        big("JUPITER", C0[1] - 5.2 * AU - 30, 40, (240, 210, 160), 6, x=C0[0])
        if grow > 0.9:
            big("~750× WIDER", 200, 92, (255, 120, 70)); big("THAN THE SUN", 290, 60)
    elif tg < bo["start"]:
        if tg > co["cl"][2]:
            big("CORE COLLAPSE:", 200, 70, (255, 255, 255)); big("< 1 SECOND", 290, 96, (255, 196, 40))
    elif tg < sk["start"]:
        if tg > bo["cl"][1]:
            big("SUPERNOVA", 200, 120, (140, 200, 255), 10)
        if tg > bo["cl"][2]:
            n = 1e9 * ease((tg - bo["cl"][2]) / 1.3)
            big(f"{n:,.0f} SUNS", 310, 66, (255, 196, 40))
    elif tg < sa["start"]:
        if tg > sk["cl"][1] and tg < sk["cl"][3]:
            big("≈ FULL MOON", 200, 96, (200, 225, 255))
        if tg > sk["cl"][2] and tg < sk["cl"][3]:
            big("SHADOWS AT NIGHT", 300, 64)
        if tg > sk["cl"][3] + 0.3:
            big("VISIBLE IN DAYLIGHT", 200, 76, (255, 196, 40))
    elif tg < af["start"]:
        big("EARTH", DIST_E[1] - 50, 44, (130, 190, 255), 6, x=DIST_E[0])
        if tg > sa["cl"][1] + 0.6:
            big("~550 LIGHT-YEARS", 880, 58, (255, 255, 255), 7, x=W / 2 + 30)
        if tg > sa["cl"][2]:
            big("DANGER ZONE", 220, 56, (255, 90, 80), 7, x=800); big("~50 LY", 285, 50, (255, 90, 80), 6, x=800)
            big("SAFE", DIST_E[1] + 70, 70, (110, 255, 140), 8, x=DIST_E[0])
    elif tg < ou["start"]:
        if tg > af["cl"][1]:
            big("ORION:", 180, 70); big("-1 SHOULDER", 270, 90, (255, 140, 60))
    if tg > ou["start"] + 0.9:
        big("COMMENT BELOW ↓", 260, 76, (255, 196, 40))
    return np.asarray(im)


GRAIN = np.random.default_rng(9).normal(0, 1, (6, H // 2, W // 2)).astype(f32)


def post(img, fi):
    img = np.maximum(img, 0)
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(small - 0.7, 0)
    img = img + cv2.resize(cv2.GaussianBlur(br, (0, 0), 3) * 0.5 + cv2.GaussianBlur(br, (0, 0), 14) * 0.7, (W, H))
    x = img * VIG * 1.05
    x = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1) ** (1 / 2.2) + cv2.resize(GRAIN[fi % 6], (W, H), interpolation=cv2.INTER_NEAREST)[..., None] * 0.01
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def frame(fi):
    tg = fi / FPS
    i = max(k for k, s in enumerate(SCENES) if s["start"] <= tg or k == 0)
    img = scene_img(i, tg)
    s = SCENES[i]
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("boom",):
        a = (tg - s["start"]) / 0.2
        img = img * a + scene_img(i - 1, tg) * (1 - a)
    return overlay(post(img, fi), tg)


if __name__ == "__main__":
    if args.stills:
        os.makedirs(f"{B}/stills", exist_ok=True)
        for st in args.stills.split(","):
            t0 = time.time(); tg = float(st)
            cv2.imwrite(f"{B}/stills/{tg:06.2f}.jpg", cv2.cvtColor(frame(int(tg * FPS)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"{tg}: {time.time() - t0:.2f}s", flush=True)
        sys.exit()
    import multiprocessing as mp
    n = int(DUR * FPS); SEG = 600
    sd = f"{B}/segs"; os.makedirs(sd, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for si, s0 in enumerate(range(0, n, SEG)):
            out = f"{sd}/seg_{si:03d}.mp4"
            if os.path.exists(out):
                continue
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                                   "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
            for fr in pool.imap(frame, range(s0, min(s0 + SEG, n)), chunksize=4):
                ff.stdin.write(fr.tobytes())
            ff.stdin.close(); ff.wait(); os.rename(out + ".tmp.mp4", out)
            print(f"segment {si} done ({min(s0 + SEG, n)}/{n}) {time.time() - t0:.0f}s", flush=True)
            if args.one:
                sys.exit(0)
    segs = sorted(f for f in os.listdir(sd) if f.startswith("seg_") and f.endswith(".mp4") and "tmp" not in f)
    open(f"{sd}/list.txt", "w").write("".join(f"file '{f}'\n" for f in segs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{sd}/list.txt", "-c", "copy", f"{B}/video.mp4"], check=True)
    print("FINISHED", time.time() - t0)

