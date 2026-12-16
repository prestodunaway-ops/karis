"""'What if you touched a neutron star?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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


# ------------------------------------------------------------------ neutron star: field lines and beams
NSCOL = (0.62, 0.82, 1.6)


def basis(rot, obl=0.55, view=0.35):
    """Magnetic axis m (spinning about a tilted spin axis) and two perpendicular vectors, in camera space."""
    m = np.array([math.sin(obl) * math.cos(rot), math.cos(obl), math.sin(obl) * math.sin(rot)])
    c, s = math.cos(view), math.sin(view)
    m = np.array([m[0], m[1] * c - m[2] * s, m[1] * s + m[2] * c])
    a = np.cross(m, [0.0, 0.0, 1.0]); a /= np.linalg.norm(a) + 1e-9
    b = np.cross(m, a)
    return m, a, b


TH = np.linspace(0.02, math.pi - 0.02, 90)


def field_lines(img, cx, cy, R, rot, t, amp=1.0, n=12, Ls=(1.8, 2.6, 3.6, 5.0), col=(0.45, 0.6, 1.4), obl=0.55, view=0.35, flow=1.0):
    m, a, b = basis(rot, obl, view)
    lay = np.zeros_like(img)
    for L in Ls:
        r = L * np.sin(TH) ** 2
        ok = r >= 1.0
        for k in range(n):
            be = TAU * k / n + 0.3 * L
            d = np.outer(r * np.sin(TH), math.cos(be) * a + math.sin(be) * b) + np.outer(r * np.cos(TH), m)
            xs, ys, zs = cx + R * d[:, 0], cy - R * d[:, 1], d[:, 2]
            hid = (zs < 0) & ((d[:, 0] ** 2 + d[:, 1] ** 2) < 1)
            fr = 0.45 + 0.55 * np.clip(zs / L + 0.5, 0, 1)
            pulse = 0.6 + 0.4 * np.sin(TH * 10 - t * 6 * flow + k)
            for i in range(len(TH) - 1):
                if ok[i] and ok[i + 1] and not hid[i] and not hid[i + 1]:
                    bb = fr[i] * pulse[i] * amp / (0.6 + 0.25 * L)
                    cv2.line(lay, (int(xs[i]), int(ys[i])), (int(xs[i + 1]), int(ys[i + 1])), (col[0] * bb, col[1] * bb, col[2] * bb), 2, cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 5) * 0.8


def beams(img, cx, cy, R, rot, amp=1.0, L=1500, obl=0.55, view=0.35):
    m, a, b = basis(rot, obl, view)
    lay = np.zeros((H, W), f32)
    for sgn in (1, -1):
        d = np.array([m[0], -m[1]]) * sgn; ln = np.linalg.norm(d)
        if ln < 0.05:
            continue
        d /= ln; pp = np.array([-d[1], d[0]])
        Ld = L * ln; w0 = R * 0.25; w1 = Ld * math.tan(math.radians(7))
        p0 = np.array([cx, cy]) + d * R * 0.9
        pts = np.array([p0 + pp * w0, p0 + d * Ld + pp * w1, p0 + d * Ld - pp * w1, p0 - pp * w0], np.int32)
        cv2.fillPoly(lay, [pts], 0.8 if m[2] * sgn > 0 else 0.45, cv2.LINE_AA)
    dist = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
    lay = cv2.GaussianBlur(lay, (0, 0), 6) * np.exp(-dist / (L * 0.45))
    img += lay[..., None] * np.array([0.6, 0.75, 1.6], f32) * amp
    flash = max(m[2], -m[2]) ** 40
    if flash > 0.01:
        glow(img, cx, cy, 500, (0.55, 0.7, 1.3), 2.2 * flash * amp)
    return flash


def nstar(img, cx, cy, R, tg, rot, fl=1.0, bm=1.0, obl=0.55, view=0.35, Ls=(1.8, 2.6, 3.6, 5.0), col=(0.45, 0.6, 1.4)):
    glow(img, cx, cy, R * 2.2, (0.3, 0.45, 1.0), 0.6)
    f = 0.0
    if bm > 0:
        f = beams(img, cx, cy, R, rot, bm, obl=obl, view=view)
    if fl > 0:
        field_lines(img, cx, cy, R, rot, tg, fl, obl=obl, view=view, Ls=Ls, col=col)
    draw_star(img, cx, cy, R, tg * 3, 1.0, NSCOL, cell=1.0, halo=1.6)
    glow(img, cx, cy, R * 0.9, (0.7, 0.85, 1.4), 0.8)
    return f


# ------------------------------------------------------------------ scenes
def sc_hook(t, d, c, tg):
    img = sky(tg, 0.7, zoom=1 + 0.02 * t)
    z = ease(t / 0.9)
    R = 20 + 160 * z
    nstar(img, W / 2, 880, R, tg, tg * 1.6, fl=z, bm=z)
    if t > c[0] + 0.5:
        a = ease((t - c[0] - 0.5) / 0.4)
        y = int(880 + R + 70)
        cv2.line(img, (int(W / 2 - R), y), (int(W / 2 + R), y), (2 * a, 2 * a, 2 * a), 4, cv2.LINE_AA)
        for x in (W / 2 - R, W / 2 + R):
            cv2.line(img, (int(x), y - 18), (int(x), y + 18), (2 * a, 2 * a, 2 * a), 4, cv2.LINE_AA)
    return img


def spoon_mask(cx, cy, s):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(cx), int(cy)), (int(95 * s), int(140 * s)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    pts = np.array([[cx - 22 * s, cy + 120 * s], [cx + 22 * s, cy + 120 * s], [cx + 36 * s, cy + 520 * s], [cx - 36 * s, cy + 520 * s]], np.int32)
    cv2.fillPoly(m, [pts], 1, cv2.LINE_AA)
    cv2.ellipse(m, (int(cx), int(cy + 520 * s)), (int(36 * s), int(36 * s)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    return m.astype(f32)


SPN = None


def sc_spoon(t, d, c, tg):
    img = sky(tg, 0.6)
    td = c[2] + 0.55
    sh = 0.0 if t < td else 22 * math.exp(-(t - td) / 0.25) * math.sin(t * 80)
    nstar(img, W / 2, 700 + sh, 230, tg, tg * 1.6, fl=1 - 0.7 * ease((t - c[1]) / 0.6), bm=0.4)
    a = ease((t - c[1]) / 0.5)
    img *= 1 - 0.82 * a
    if a > 0:
        drop = 0 if t > td else -260 * (1 - ease((t - c[1]) / (td - c[1]))) ** 2
        cx, cy = W / 2, 520 + drop + sh
        msk = spoon_mask(cx, cy, 0.85)
        bowl = np.zeros((H, W), f32); cv2.ellipse(bowl, (int(cx), int(cy)), (int(78 * 0.85), int(120 * 0.85)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        bowl = cv2.GaussianBlur(bowl, (0, 0), 8)
        metal = (np.array([0.16, 0.17, 0.2], f32) + np.array([0.45, 0.45, 0.5], f32) * np.clip(1 - (XX - cx + 30) ** 2 / 9000, 0, 1)[..., None])
        hot = bowl[..., None] * np.array([0.9, 1.3, 2.8], f32) * (0.85 + 0.15 * math.sin(t * 14))
        img = img * (1 - msk[..., None] * a) + (metal * (1 - bowl[..., None]) + hot) * msk[..., None] * a
        glow(img, cx, cy, 150, (0.4, 0.6, 1.4), 0.45 * a)
        if t > td:
            k = t - td
            cv2.ellipse(img, (int(cx), int(cy + 470)), (int(80 + 900 * k), int(20 + 160 * k)), 0, 0, 360, (1.5 * math.exp(-k * 2), 1.7 * math.exp(-k * 2), 2.2 * math.exp(-k * 2)), 6, cv2.LINE_AA)
    return img


SURF_Y = 1460


def surface(img, tg, top=SURF_Y, R=2900, spin=0.02):
    draw_star(img, W / 2, top + R, R, tg * spin * 50, 1.0, NSCOL, cell=1.0, halo=0.8)


_sr = np.random.default_rng(31)
SPARK = _sr.random((260, 4))


def sc_drop(t, d, c, tg):
    t0, t1 = c[1] + 0.2, c[3] + 0.05
    k = np.clip((t - t0) / (t1 - t0), 0, 1)
    hit = t - t1
    sh = 0 if hit < 0 else 30 * math.exp(-hit / 0.35) * math.sin(t * 70)
    img = sky(tg, 0.6)
    glow(img, W / 2, SURF_Y + 200, 900, (0.25, 0.4, 0.9), 0.35)
    surface(img, tg, SURF_Y + sh)
    if hit < 0 and t > t0 - 0.4:
        y = -120 + (SURF_Y - 40 + 120) * k ** 2.2
        x = W / 2
        if k > 0.15:
            L = 900 * k ** 2
            lay = np.zeros_like(img)
            for i in range(5):
                cv2.line(lay, (int(x - 50 + i * 25), int(y - L)), (int(x - 50 + i * 25), int(y - 60)), (0.6, 0.6, 0.8), 3, cv2.LINE_AA)
            img += cv2.GaussianBlur(lay, (0, 0), 3) * k
        mm = np.zeros((H, W), np.uint8)
        cv2.rectangle(mm, (int(x - 60), int(y - 52)), (int(x + 60), int(y + 52)), 1, -1)
        mm = cv2.GaussianBlur(mm.astype(f32), (0, 0), 6)
        mm = np.clip((mm - 0.35) * 3, 0, 1)
        shade = np.clip(1.1 - (YY - y + 52) / 160, 0.45, 1.1)[..., None] * np.clip(0.75 + (XX - x + 60) / 240, 0.6, 1.2)[..., None]
        mcol = np.array([0.95, 0.82, 0.8], f32) * shade * 0.8
        img = img * (1 - mm[..., None]) + mcol * mm[..., None]
        glow(img, x, y + 40, 60, (0.6, 0.7, 1.4), 1.5 * k ** 3)
    if hit >= 0:
        fb = math.exp(-hit / 0.6)
        img += 9 * math.exp(-hit / 0.09)
        glow(img, W / 2, SURF_Y + sh, 140 + 420 * (1 - math.exp(-hit / 0.4)), (1.4, 1.0, 0.7), 4 * fb)
        glow(img, W / 2, SURF_Y + sh - 60 - 300 * (1 - math.exp(-hit / 0.5)), 180 + 200 * hit, (1.6, 0.6, 0.2), 1.6 * fb)
        rr = 60 + 1400 * (1 - math.exp(-hit / 0.5))
        cv2.ellipse(img, (int(W / 2), int(SURF_Y + sh + 8)), (int(rr), int(rr * 0.12)), 0, 180, 360, (2.5 * fb, 2.0 * fb, 1.6 * fb), 8, cv2.LINE_AA)
        lay = np.zeros_like(img)
        for (u, v, s, q) in SPARK:
            ang = math.pi * (0.1 + 0.8 * u); sp = 400 + 1600 * v
            px = W / 2 - math.cos(ang) * sp * hit; py = SURF_Y - math.sin(ang) * sp * hit + 900 * hit * hit
            if py < SURF_Y:
                b = (0.6 + q) * fb
                cv2.line(lay, (int(px), int(py)), (int(px + math.cos(ang) * 25), int(py + math.sin(ang) * 25)), (1.8 * b, 1.2 * b, 0.6 * b), 2, cv2.LINE_AA)
        img += lay
    return img


def sc_spin(t, d, c, tg):
    img = sky(tg, 0.55, zoom=1.05 - 0.04 * t / d)
    sp = 2.2 + 1.2 * ease(t / 2)
    f = nstar(img, W / 2, 860, 120, tg, tg * TAU * sp * 0.5, fl=0.8, bm=1.6, obl=0.9, view=0.85)
    return img


def sc_flat(t, d, c, tg):
    img = sky(tg, 0.6)
    glow(img, W / 2, 1150, 900, (0.25, 0.4, 0.9), 0.4)
    surface(img, tg, 1150, R=5200, spin=0.005)
    return img


MG = (540, 560); CARD = (540, 1050)


def sc_magnet(t, d, c, tg):
    img = sky(tg, 0.5)
    nstar(img, MG[0], MG[1], 80, tg, tg * 0.8, fl=2.2, bm=0.5, Ls=(1.6, 2.3, 3.2, 4.4, 6.0, 8.0), col=(0.9, 0.45, 1.6))
    wipe = ease((t - c[1] - 0.3) / 0.25)
    cx, cy = CARD; w, h = 330, 210
    card = np.zeros((H, W), np.uint8)
    cv2.rectangle(card, (cx - w // 2 + 20, cy - h // 2), (cx + w // 2 - 20, cy + h // 2), 1, -1)
    cv2.rectangle(card, (cx - w // 2, cy - h // 2 + 20), (cx + w // 2, cy + h // 2 - 20), 1, -1)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cv2.circle(card, (cx + sx * (w // 2 - 20), cy + sy * (h // 2 - 20)), 20, 1, -1, cv2.LINE_AA)
    cm = card.astype(f32)[..., None]
    base = np.array([0.08, 0.25, 0.65], f32) * (0.8 + 0.4 * ((XX - cx) / w + 0.5))[..., None]
    img = img * (1 - cm) + base * cm
    cv2.rectangle(img, (cx - w // 2, cy - h // 2 + 30), (cx + w // 2, cy - h // 2 + 70), (0.02, 0.02, 0.02), -1)
    cv2.rectangle(img, (cx - w // 2 + 30, cy - 5), (cx - w // 2 + 85, cy + 38), (0.9, 0.75, 0.3), -1)
    if wipe > 0:
        r = np.random.default_rng(int(tg * 30))
        y0, y1 = cy - h // 2, cy + h // 2
        for _ in range(int(14 * wipe)):
            a = int(r.integers(y0, y1)); b2 = min(y1, a + int(r.integers(4, 22))); s = int(r.integers(-60, 60))
            img[a:b2, cx - w // 2:cx + w // 2] = np.roll(img[a:b2, cx - w // 2:cx + w // 2], s, 1) * np.array([r.random() * 2, r.random(), r.random() * 2], f32)
        img[y0:y1, cx - w // 2:cx + w // 2] += r.normal(0, 0.25 * wipe, (y1 - y0, w, 1)).astype(f32)
    k = ease((t - c[2]) / 0.8)
    if k > 0:
        y0 = MG[1] + 120; y1 = cy - h // 2 - 20
        for i in range(int(12 * k)):
            ya = y0 + (y1 - y0) * i / 12; yb = ya + (y1 - y0) / 24
            cv2.line(img, (MG[0], int(ya)), (MG[0], int(yb)), (1.2, 1.2, 1.3), 3, cv2.LINE_AA)
    return img


def sc_outro(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.03 * t)
    nstar(img, W / 2, 900, 150 - 25 * t, tg, tg * 2.5, fl=1.0, bm=1.0)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(hook=sc_hook, spoon=sc_spoon, drop=sc_drop, spin=sc_spin, flat=sc_flat, magnet=sc_magnet, outro=sc_outro)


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

HL = {"TWELVE", "MILES", "HEAVIER", "SUN", "NEUTRON", "TEASPOON", "BILLIONS", "TONS", "EXTREME", "MARSHMALLOW", "ATOMIC", "BOMB",
      "SEVEN", "HUNDRED", "SECOND", "BEAMS", "LIGHTHOUSE", "MOUNTAINS?", "MILLIMETER", "MAGNETARS", "CREDIT", "CARD", "MOON", "FOLLOW"}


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
                colr = (255, 196, 40) if w_.strip("?!.,") in HL or w_.strip(".,") in HL else (255, 255, 255)
                dr.text((x, H * 0.7), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, size // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=8, x=W / 2, anchor="mm"):
        dr.text((x, y), s, font=font(sz), anchor=anchor, fill=col, stroke_width=sw, stroke_fill=(0, 0, 0))
    hk, sp, dp, sn, fl, mg, ou = (SC[n] for n in ("hook", "spoon", "drop", "spin", "flat", "magnet", "outro"))
    if tg < sp["start"]:
        big("WHAT IF YOU TOUCHED", 170, 70); big("A NEUTRON STAR?", 260, 96, (140, 200, 255))
        if tg > hk["cl"][0] + 0.6:
            big("12 MILES", 880 + 180 + 130, 60, (255, 255, 255), 7)
        if tg > hk["cl"][1]:
            big("MASS: 1.4× THE SUN", 400, 64, (255, 196, 40))
    elif tg < dp["start"]:
        if tg > sp["cl"][2] + 0.55:
            big("BILLIONS OF TONS", 180, 86, (255, 196, 40)); big("≈ 5,000 EMPIRE STATE BUILDINGS", 265, 44)
        elif tg > sp["cl"][1]:
            big("1 TEASPOON", 180, 86, (140, 200, 255))
    elif tg < sn["start"]:
        t0, t1 = dp["cl"][1] + 0.2, dp["cl"][3] + 0.05
        if t0 < tg < t1:
            k = (tg - t0) / (t1 - t0)
            big(f"SPEED: {190000 * k ** 1.2:,.0f} KM/S", 190, 66, (140, 200, 255))
        elif tg >= t1:
            big("≈ 2× HIROSHIMA", 200, 100, (255, 120, 60), 10)
    elif tg < fl["start"]:
        if tg > sn["cl"][0] + 0.4:
            big("716", 190, 150, (140, 200, 255), 12); big("SPINS PER SECOND", 300, 60)
    elif tg < mg["start"]:
        big("TALLEST MOUNTAIN", 200, 76, (255, 255, 255))
        if tg > fl["cl"][1]:
            big("< 1 MM", 310, 130, (255, 196, 40), 12)
            big("(EVEREST: 8,849,000 MM)", 420, 40, (200, 210, 230), 5)
        dr.line([(W / 2, 980), (W / 2, 1120)], fill=(255, 255, 255), width=6)
        dr.polygon([(W / 2 - 22, 1100), (W / 2 + 22, 1100), (W / 2, 1140)], fill=(255, 255, 255))
    elif tg < ou["start"]:
        big("MAGNETAR", 200 - 20, 90, (220, 130, 255), 10)
        if tg > mg["cl"][2]:
            big("120,000 MILES", (MG[1] + 120 + CARD[1] - 125) / 2, 52, (255, 255, 255), 7, x=MG[0] + 40, anchor="lm")
        if tg > mg["cl"][1] + 0.4:
            big("ERASED", CARD[1], 84, (255, 70, 70), 9)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("drop",):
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

