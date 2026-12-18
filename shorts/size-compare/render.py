"""'How small is Earth?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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
def make_jupiter(h=1024, w=2048):
    rng = np.random.default_rng(41)
    lat = (0.5 - (np.arange(h) + 0.5) / h) * 180
    belts = [(-62, 8, 0.45), (-47, 4, 0.55), (-36, 4, 0.7), (-15, 6.5, 1.0), (-4, 2, 0.35), (12, 5.5, 1.0),
             (24, 3, 0.75), (33, 3.5, 0.6), (44, 4, 0.55), (60, 8, 0.45)]
    prof = np.zeros(h, f32)
    for c, hw, k in belts:
        prof += k * sm((hw - np.abs(lat - c)) / 2.2)
    fine = cv2.resize(rng.random((1, 160)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    hue = cv2.resize(rng.random((1, 40)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    prof = np.clip(prof + (fine - 0.5) * 0.35, 0, 1)
    zone = np.array([0.84, 0.72, 0.54], f32); belt1 = np.array([0.50, 0.27, 0.14], f32); belt2 = np.array([0.74, 0.42, 0.21], f32)
    belt = belt1[None] * hue[:, None] + belt2[None] * (1 - hue[:, None])
    band = zone[None] * (1 - prof[:, None]) + belt * prof[:, None]
    pol = sm((np.abs(lat) - 50) / 20)[:, None]
    band = band * (1 - pol * 0.8) + np.array([0.55, 0.54, 0.56], f32) * pol * 0.8
    band = np.repeat(band[:, None, :], w, 1).astype(f32)
    # two-stage domain warp for turbulent band edges
    n1 = fbm(h, w, 24, 12, 5, 0.55, seed=42, wrap_x=True); n2 = fbm(h, w, 24, 12, 5, 0.55, seed=43, wrap_x=True)
    n3 = fbm(h, w, 64, 32, 4, 0.5, seed=44, wrap_x=True); n4 = fbm(h, w, 64, 32, 4, 0.5, seed=45, wrap_x=True)
    yy, xx = np.mgrid[0:h, 0:w].astype(f32)
    edge = np.abs(np.gradient(prof))[:, None] * 40 + 0.35
    mx = xx + (n1 - 0.5) * 140 + (n3 - 0.5) * 40
    my = yy + ((n2 - 0.5) * 26 + (n4 - 0.5) * 12) * edge
    # Great Red Spot swirl
    gx, gy, ga, gb = w * 0.30, h * (0.5 + 22 / 180), 70.0, 38.0
    dx, dy = (mx - gx) / ga, (my - gy) / gb
    rr = np.sqrt(dx * dx + dy * dy)
    ang = 3.5 * np.clip(1.5 - rr, 0, None) ** 2
    ca, sa = np.cos(ang), np.sin(ang)
    mx2 = gx + (dx * ca - dy * sa) * ga; my2 = gy + (dx * sa + dy * ca) * gb
    col = cv2.remap(band, mx2.astype(f32), my2.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    sw = cv2.remap(n3, (mx2 * 3 % w).astype(f32), (my2 * 3 % h).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    core = sm((1.0 - rr) / 0.35)[..., None] * (0.75 + 0.35 * sw[..., None])
    col = col * (1 - core) + np.array([0.80, 0.36, 0.20], f32) * core
    collar = np.exp(-((rr - 1.12) / 0.12) ** 2)[..., None]
    col = col * (1 - collar * 0.5) + zone * collar * 0.5
    # white ovals
    for i in range(14):
        ox, oy = rng.random() * w, h * (0.5 + rng.choice([-40, -31, 28, 38, -52]) / 180 + rng.normal() * 0.004)
        e = np.exp(-(((xx - ox) / (14 + 10 * rng.random())) ** 2 + ((yy - oy) / 7) ** 2))
        col = col * (1 - e[..., None] * 0.8) + np.array([0.97, 0.95, 0.9], f32) * e[..., None] * 0.8
    col *= (0.8 + 0.4 * n3)[..., None]
    return np.clip(col, 0, 1).astype(f32)


fbm = assets.fbm


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.4), int(H * 1.4), seed=23)}
    A["ecol"], A["ecloud"], A["elight"], A["eland"] = assets.make_earth(4096, 2048)
    A["moon"] = fbm(512, 1024, 8, 4, 7, 0.6, seed=64, wrap_x=True)
    A["jup"] = make_jupiter()
    A["gran1"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=61, wrap_x=True)
    A["gran2"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=62, wrap_x=True)
    A["spots"] = fbm(512, 1024, 6, 3, 5, 0.55, seed=63, wrap_x=True)
    A["cells1"] = fbm(512, 1024, 7, 4, 5, 0.55, seed=81, wrap_x=True)
    A["cells2"] = fbm(512, 1024, 7, 4, 5, 0.55, seed=82, wrap_x=True)
    np.savez(p, **A)
    return A



A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN_RIM = cv2.resize(np.random.default_rng(70).random((1, 90)).astype(f32), (720, 1), interpolation=cv2.INTER_CUBIC)[0]
SUNV = np.array([-0.55, 0.32, 0.77]); SUNV /= np.linalg.norm(SUNV)





def draw_jupiter(img, cx, cy, R, rot, sun=SUNV, flat=0.935, tilt=-8):
    x0, x1, y0, y1 = region(cx, cy, R, 1.08)
    if x1 <= x0 or y1 <= y0 or R < 1:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    tl = np.radians(tilt); xt = x * math.cos(tl) - y * math.sin(tl); yt = (x * math.sin(tl) + y * math.cos(tl)) / flat
    d2 = xt * xt + yt * yt; inside = d2 < 1; d = np.sqrt(d2)
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    lat = np.arcsin(np.clip(-yt, -1, 1)); lon = np.arctan2(xt, z)
    th, tw = A["jup"].shape[:2]
    mx = (((lon + rot) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(A["jup"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    n = np.stack([x, -y, z], -1)
    ndl = n @ sun
    lit = np.clip(ndl + 0.05, 0, 1) ** 0.75
    surf = col ** 1.25 * (lit * 0.95 * (0.5 + 0.5 * z ** 0.4) + 0.01)[..., None]
    rim = (1 - z) ** 3 * sm((ndl + 0.2) / 0.5)
    surf += rim[..., None] * np.array([0.5, 0.42, 0.32], f32) * 0.6
    out = img[y0:y1, x0:x1]
    out[:] = np.where(inside[..., None], surf, out)
    nl = np.stack([xt / np.maximum(d, 1e-3), -yt / np.maximum(d, 1e-3), np.zeros_like(x)], -1) @ sun
    halo = np.exp(-np.maximum(d - 1, 0) / 0.012) * sm((nl + 0.3) / 0.6) * (~inside)
    out += halo[..., None] * np.array([0.55, 0.45, 0.35], f32) * 0.5


def sky(tg, gain=1.0, drift=(6, -10), zoom=1.0):
    s = A["sky"]; sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * tg; oy = (sh - H) / 2 + drift[1] * tg
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def region(cx, cy, R, pad=1.15):
    m = int(R * pad) + 4
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    return x0, x1, y0, y1


def draw_sun(img, cx, cy, R, t, gain=1.0):
    if R < 1 or gain <= 0:
        return
    x0, x1, y0, y1 = region(cx, cy, R, 2.2)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d = np.sqrt(x * x + y * y); inside = d < 1
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    lat = np.arcsin(np.clip(-y, -1, 1)); lon = np.arctan2(x, np.maximum(z, 1e-3))
    th, tw = A["gran1"].shape
    mx = (((lon + t * 0.05) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    w = 0.5 + 0.5 * math.sin(t * 1.3)
    g = cv2.remap(A["gran1"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * w + \
        cv2.remap(A["gran2"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * (1 - w)
    sp = cv2.remap(A["spots"], (mx * 0.5).astype(f32), (my * 0.5).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    spot = np.clip((sp - 0.78) * 12, 0, 1)
    limb = 0.3 + 0.7 * z ** 0.55
    base = np.array([1.0, 0.42, 0.08], f32) * 1.35
    surf = base * (limb * (0.65 + 0.7 * g) * (1 - 0.85 * spot) * 1.05)[..., None]
    surf += np.array([1.0, 0.85, 0.5], f32) * (z ** 4 * 0.25)[..., None]
    ang = ((np.arctan2(y, x) / TAU) % 1 * 719).astype(int)
    streak = SUN_RIM[ang] * (0.7 + 0.3 * math.sin(t * 2))
    corona = np.exp(-np.maximum(d - 1, 0) / (0.07 + 0.12 * streak)) * (~inside) * (0.8 + 1.4 * streak)
    out = img[y0:y1, x0:x1]
    out += corona[..., None] * np.array([1.0, 0.5, 0.18], f32) * 0.55 * gain
    out[:] = np.where(inside[..., None], surf * gain + out * (1 - gain), out)


def draw_earth(img, cx, cy, R, rot, sun, day=1.0, ice=0.0, ambient=0.0, lights=1.0, tex=None, tilt=-20, clouds=1.0):
    x0, x1, y0, y1 = region(cx, cy, R)
    if x1 <= x0 or y1 <= y0 or R < 1:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d2 = x * x + y * y; d = np.sqrt(d2); inside = d2 < 1
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    tl = np.radians(tilt); xt = x * math.cos(tl) - y * math.sin(tl); yt = x * math.sin(tl) + y * math.cos(tl)
    lat = np.arcsin(np.clip(-yt, -1, 1)); lon = np.arctan2(xt, z)
    th, tw = A["ecol"].shape[:2]
    mx = (((lon + rot) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    if tex is None:
        col = cv2.remap(A["ecol"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    else:
        col = cv2.remap(tex, (mx * tex.shape[1] / tw).astype(f32), (my * tex.shape[0] / th).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mxc = (((lon + rot * 1.25 + 0.4) / TAU) % 1 * tw).astype(f32)
    cl = cv2.remap(A["ecloud"], mxc, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * (1 - 0.7 * ice) * clouds
    li = cv2.remap(A["elight"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    land = cv2.remap(A["eland"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if ice > 0:
        nz = cv2.remap(A["moon"], (mx / 4).astype(f32), (my / 4).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        lim = 90 * (1 - ice) - 18 * nz
        k = sm((np.abs(np.degrees(lat)) - lim) / 6)[..., None]
        col = col * (1 - k) + np.array([0.62, 0.72, 0.85], f32) * (0.7 + 0.5 * nz)[..., None] * k
    n = np.stack([x, -y, z], -1)
    ndl = n @ sun
    lit = np.clip(ndl, 0, 1) ** 0.8 * day
    term = sm((ndl + 0.08) / 0.3) * day
    amb = ambient * (0.4 + 0.6 * z)
    surf = col * (lit * 1.35 + amb)[..., None]
    surf = surf * (1 - cl[..., None]) + ((lit * 1.0 + amb * 1.2) * cl)[..., None] * np.array([0.95, 0.97, 1.0], f32)
    hv = sun + np.array([0, 0, 1.0]); hv /= np.linalg.norm(hv)
    surf += (np.clip(n @ hv, 0, 1) ** 400 * (1 - land) * (1 - cl) * 1.2 * day)[..., None] * np.array([1, 0.85, 0.6], f32)
    surf += (li ** 3 * (1 - term) * (1 - cl * 0.8) * 0.9 * lights)[..., None] * np.array([1.0, 0.7, 0.35], f32)
    rim = (1 - z) ** 2.2 * (sm((ndl + 0.25) / 0.5) * day + ambient * 0.6)
    surf += rim[..., None] * np.array([0.25, 0.55, 1.4], f32)
    out = img[y0:y1, x0:x1]
    out[:] = np.where(inside[..., None], surf, out)
    nl = np.stack([x / np.maximum(d, 1e-3), -y / np.maximum(d, 1e-3), np.zeros_like(x)], -1) @ sun
    halo = np.exp(-np.maximum(d - 1, 0) / 0.022) * (sm((nl + 0.35) / 0.7) * day + ambient * 0.5) * (~inside)
    out += halo[..., None] * np.array([0.3, 0.6, 1.5], f32)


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


# ------------------------------------------------------------------ the size ladder (radii in Earth radii)
RSUN = 109.0
BODIES = [  # name, radius, scene it appears in, renderer
    ("EARTH", 1.0, "hook", "earth"),
    ("JUPITER", 11.2, "jupiter", "jupiter"),
    ("THE SUN", RSUN, "sun", "sun"),
    ("SIRIUS", 1.71 * RSUN, "sirius", ((0.7, 0.85, 1.5), 1.0)),
    ("ARCTURUS", 25.4 * RSUN, "arcturus", ((1.0, 0.5, 0.15), 1.0)),
    ("BETELGEUSE", 764 * RSUN, "betel", ((1.0, 0.24, 0.06), 0.0)),
    ("STEPHENSON 2-18", 2150 * RSUN, "st", ((1.0, 0.13, 0.03), 0.0)),
]
FOCUS = {"hook": 1.0, "jupiter": 11.2, "sun": RSUN, "sirius": 1.71 * RSUN, "arcturus": 25.4 * RSUN, "betel": 764 * RSUN,
         "st": 2150 * RSUN, "end": 2150 * RSUN * 1.25, "outro": 2150 * RSUN * 2.6}
FPX = 360.0
BASE = (540, 1530)
ORDER = [s["name"] for s in SCENES]


def logscale(tg):
    i = max(k for k, s in enumerate(SCENES) if s["start"] <= tg or k == 0)
    s = SCENES[i]
    cur = math.log(FPX / FOCUS[s["name"]])
    if i == 0:
        return cur + 0.25 * (1 - ease(tg / 1.2))
    prev = math.log(FPX / FOCUS[SCENES[i - 1]["name"]])
    k = ease((tg - s["start"] - 0.15) / 1.3)
    return prev + (cur - prev) * k


def body_px(r, appear, tg):
    pop = ease((tg - appear) / 0.45)
    return r * math.exp(logscale(tg)) * pop


def draw_body(img, kind, cx, cy, R, tg):
    if R < 1.2:
        glow(img, cx, cy, 2.5, (1.0, 1.0, 1.0), 1.5)
        return
    if kind == "earth":
        draw_earth(img, cx, cy, R, 1.5 + 0.12 * tg, SUNV)
    elif kind == "jupiter":
        draw_jupiter(img, cx, cy, R, 0.6 + 0.05 * tg)
    elif kind == "sun":
        draw_sun(img, cx, cy, R, tg, 0.72)
    else:
        col, cell = kind
        draw_star(img, cx, cy, R, tg, 1.0, col, cell=cell, halo=1.0)


def ladder(tg):
    img = sky(tg, 0.75, zoom=1.0 + 0.004 * tg)
    vis = []
    for name, r, sc, kind in BODIES:
        st = SC[sc]["start"]
        if tg >= st:
            R = body_px(r, st + 0.05, tg)
            if R > 0:
                vis.append((name, R, kind))
    for name, R, kind in sorted(vis, key=lambda v: -v[1]):
        cx, cy = BASE[0], BASE[1] - R
        if cy + R < -50 or R > 60000:
            continue
        draw_body(img, kind, cx, cy, R, tg)
    return img, vis


def sc_any(t, d, c, tg):
    img, vis = ladder(tg)
    name = cur_scene(tg)
    if name == "st" and t > c[3] - 0.2:
        R = body_px(BODIES[-1][1], SC["st"]["start"] + 0.05, tg)
        cx, cy = BASE[0], BASE[1] - R
        a = ease((t - c[3] + 0.2) / 0.5)
        for au, colr in ((1.0, (0.4, 0.7, 1.6)), (1.52, (1.6, 0.6, 0.35)), (5.2, (1.6, 1.3, 0.8))):
            rr = R * au * 215 / 2150
            for k in range(48):
                a0 = k * 7.5
                cv2.ellipse(img, (int(cx), int(cy)), (int(rr), int(rr)), 0, a0, a0 + 4.5, tuple(v * a for v in colr), 3, cv2.LINE_AA)
    if name in ("end", "outro"):
        a = ease((t - 0.3) / 0.4) * (1 - ease((t - 2.4) / 0.5) if name == "outro" else 1)
        if name == "end" and a > 0:
            cv2.circle(img, BASE, int(26 + 8 * math.sin(t * 8)), (1.6 * a, 1.8 * a, 2.4 * a), 3, cv2.LINE_AA)
            glow(img, BASE[0], BASE[1], 4, (0.6, 0.8, 1.6), 2.0 * a)
    if name == "outro":
        img = img * (1 - ease((t - (d - 0.5)) / 0.5))
    return img


def cur_scene(tg):
    i = max(k for k, s in enumerate(SCENES) if s["start"] <= tg or k == 0)
    return SCENES[i]["name"]


RENDER = {s["name"]: sc_any for s in SCENES}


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

HL = {"EARTH", "EARTH?", "HUGE", "SMALL", "JUPITER", "THOUSAND", "SUN", "MILLION", "SIRIUS", "TWICE", "ARCTURUS?", "TWENTY-FIVE",
      "BETELGEUSE", "FIFTY", "STEPHENSON", "LARGEST", "TWO", "JUPITER'S", "ORBIT", "CAN'T", "SEE", "FOLLOW", "SMALL?", "EIGHTEEN"}
STAT = {"hook": ("HOW SMALL IS", "EARTH REALLY?", (90, 200, 255)), "jupiter": ("JUPITER", "1,300 EARTHS FIT INSIDE", (255, 200, 140)),
        "sun": ("THE SUN", "1,300,000 EARTHS", (255, 210, 80)), "sirius": ("SIRIUS", "1.7× WIDER THAN THE SUN", (170, 210, 255)),
        "arcturus": ("ARCTURUS", "25× WIDER THAN THE SUN", (255, 160, 80)), "betel": ("BETELGEUSE", "~750× WIDER THAN THE SUN", (255, 110, 70)),
        "st": ("STEPHENSON 2-18", "~2,150× WIDER THAN THE SUN", (255, 80, 60))}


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
    nm = cur_scene(tg)
    s = SC[nm]
    if nm in STAT:
        a, b, col = STAT[nm]
        if nm == "hook":
            big(a, 170, 76); big(b, 265, 100, col)
        else:
            if tg > s["start"] + 0.35:
                big(a, 180, 96 if len(a) < 12 else 80, col, 10); big(b, 280, 52, (255, 255, 255), 7)
            # label the previous body, now small, beside it
            j = [bb[2] for bb in BODIES].index(nm)
            pn, pr, psc, _ = BODIES[j - 1]
            R = body_px(pr, SC[psc]["start"] + 0.05, tg)
            if 3 < R < 600:
                big("↑ " + pn, BASE[1] + 52, 38, (220, 230, 255), 5, x=BASE[0] - 18, anchor="lm")
        if nm == "st" and tg > s["cl"][3]:
            big("JUPITER'S ORBIT", 380, 46, (255, 220, 150), 6)
    if nm == "end":
        e = math.exp(logscale(tg))
        if tg > s["start"] + 0.3:
            big("↑ EARTH IS HERE", BASE[1] + 70, 50, (170, 210, 255), 7)
            big(f"EARTH = {e:.4f} PIXELS", 200, 66, (255, 196, 40), 8)
    if nm == "outro" and tg > s["start"] + 0.9:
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
    if i > 0 and tg - s["start"] < 0.2 and False:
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

