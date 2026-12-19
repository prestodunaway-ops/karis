"""'Venus, the planet from hell' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from script import FLASH


# ------------------------------------------------------------------ assets
fbm = assets.fbm


def make_venus(h=1024, w=2048):
    """Venus cloud tops: pale yellow, faint banding and the sideways 'Y/V' streaks driven by super-rotation."""
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * np.pi
    n1 = fbm(h, w, 6, 12, 6, 0.6, seed=91, wrap_x=True); n2 = fbm(h, w, 16, 24, 5, 0.55, seed=92, wrap_x=True)
    yy, xx = np.mgrid[0:h, 0:w].astype(f32)
    mx = (xx + np.abs(np.sin(lat)) * w * 0.12 + (n1 - 0.5) * 220) % w
    my = yy + (n2 - 0.5) * 18
    band = fbm(h, w, 2, 40, 6, 0.6, seed=93, wrap_x=True)
    b = cv2.remap(band, mx.astype(f32), my.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    b = cv2.GaussianBlur(b, (0, 0), 3)
    b = (0.3 + 0.6 * sm((b - 0.25) / 0.55))[..., None]
    col = np.array([0.66, 0.42, 0.16], f32) * (1 - b) + np.array([0.98, 0.84, 0.52], f32) * b
    return col.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.4), int(H * 1.4), seed=29), "venus": make_venus()}
    A["ecol"], A["ecloud"], A["elight"], A["eland"] = assets.make_earth(4096, 2048)
    A["moon"] = fbm(512, 1024, 8, 4, 7, 0.6, seed=64, wrap_x=True)
    A["gran1"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=61, wrap_x=True)
    A["gran2"] = fbm(1024, 2048, 60, 30, 5, 0.6, seed=62, wrap_x=True)
    A["spots"] = fbm(512, 1024, 6, 3, 5, 0.55, seed=63, wrap_x=True)
    for i in range(3):
        n = fbm(1024, 1024, 5, 5, 7, 0.58, seed=100 + i, wrap_x=True)
        d = fbm(1024, 1024, 12, 12, 5, 0.5, seed=110 + i, wrap_x=True)
        A[f"cl{i}"] = np.stack([n * 0.7 + d * 0.3, sm((n - 0.42) / 0.22)], -1).astype(f32)
        w_ = (np.sin(np.pi * (np.arange(1024) + 0.5) / 1024) ** 2).astype(f32)[:, None, None]
        A[f"cl{i}"] = A[f"cl{i}"] * w_ + np.roll(A[f"cl{i}"], 512, 0) * (1 - w_)
    A["m1"] = fbm(512, 512, 6, 6, 6, 0.55, seed=120, wrap_x=True)
    A["m2"] = fbm(512, 512, 10, 10, 5, 0.55, seed=121, wrap_x=True)
    A["ridge"] = fbm(8, 1024, 8, 2, 6, 0.55, seed=122)[4]
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN_RIM = cv2.resize(np.random.default_rng(70).random((1, 90)).astype(f32), (720, 1), interpolation=cv2.INTER_CUBIC)[0]
SUNV = np.array([-0.55, 0.32, 0.77]); SUNV /= np.linalg.norm(SUNV)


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


def draw_planet(img, cx, cy, R, rot, sun=None, flat=1.0, tilt=0, tex="venus", haze=(0.9, 0.7, 0.35)):
    sun = SUNV if sun is None else sun
    x0, x1, y0, y1 = region(cx, cy, R, 1.08)
    if x1 <= x0 or y1 <= y0 or R < 1:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    tl = np.radians(tilt); xt = x * math.cos(tl) - y * math.sin(tl); yt = (x * math.sin(tl) + y * math.cos(tl)) / flat
    d2 = xt * xt + yt * yt; inside = d2 < 1; d = np.sqrt(d2)
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    lat = np.arcsin(np.clip(-yt, -1, 1)); lon = np.arctan2(xt, z)
    th, tw = A[tex].shape[:2]
    mx = (((lon + rot) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(A[tex], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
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
    out += halo[..., None] * np.array(haze, f32) * 0.8


def bolt(seed, x0, y0, x1, y1, depth=7, rough=0.22):
    """Jagged lightning path by iterative midpoint displacement (no closures)."""
    r = np.random.default_rng(seed)
    pts = [(x0, y0), (x1, y1)]
    for _ in range(depth):
        new = [pts[0]]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            L = math.hypot(bx - ax, by - ay)
            mx_, my_ = (ax + bx) / 2, (ay + by) / 2
            nx, ny = -(by - ay) / (L + 1e-6), (bx - ax) / (L + 1e-6)
            o = r.normal() * L * rough
            new += [(mx_ + nx * o, my_ + ny * o), (bx, by)]
        pts = new
    return np.array(pts, np.int32)


def flash_draw(img, tg, t0, seed, cx, cy, size=1.0, col=(0.75, 0.82, 1.0)):
    k = tg - t0
    if k < -0.01 or k > 0.45:
        return 0.0
    flick = 1.0 if k < 0.06 else (0.55 if 0.09 < k < 0.14 else 0.25) * math.exp(-(k - 0.06) / 0.12)
    r = np.random.default_rng(seed)
    g = np.exp(-(((XX - cx) / (230 * size)) ** 2 + ((YY - cy) / (200 * size)) ** 2))
    img += g[..., None] * np.array(col, f32) * 0.9 * flick * min(1.0, size)
    if k < 0.2:
        lay = np.zeros_like(img)
        ang = r.random() * TAU; L = (260 + 200 * r.random()) * size
        p = bolt(seed, int(cx - math.cos(ang) * L / 2), int(cy - math.sin(ang) * L / 2), int(cx + math.cos(ang) * L / 2), int(cy + math.sin(ang) * L / 2))
        cv2.polylines(lay, [p], False, (2.5, 2.7, 3.2), 3, cv2.LINE_AA)
        for b in range(3):
            j = int(r.integers(10, len(p) - 10)); e = p[j] + (r.normal(size=2) * 120 * size).astype(int)
            cv2.polylines(lay, [bolt(seed + b + 1, p[j][0], p[j][1], e[0], e[1], 5)], False, (1.2, 1.3, 1.6), 2, cv2.LINE_AA)
        img += lay * flick + cv2.GaussianBlur(lay, (0, 0), 6) * 1.5 * flick
    return flick


def fly(tg, t, pal, speed, light, wind, flashes, seed0, fsize=1.0):
    """Dive through stacked cloud sheets. pal(z) -> (rgb dark, rgb lit)."""
    bg_top, bg_bot = pal(1.2)
    g = (YY / H)[..., None]
    img = (bg_top[1] * (1 - g) + bg_bot[0] * g).astype(f32) * light
    NL = 7
    zs = sorted([(((j / NL - t * speed) % 1.0) * 1.1 + 0.07, j) for j in range(NL)], reverse=True)
    fl = 0.0
    for z, j in zs:
        s = 0.55 / z
        tile = A[f"cl{j % 3}"]
        ox = 512 + 300 * math.sin(j * 1.7) + wind * t * 140 / s * (0.5 + 0.1 * j)
        oy = 512 + 300 * math.cos(j * 2.3)
        M = np.array([[s, 0, W / 2 - s * ox], [0, s, H / 2 - s * oy]], f32)
        w2 = cv2.warpAffine(tile, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        n, a = w2[..., 0:1], w2[..., 1:2]
        vis = sm((1.18 - z) / 0.35) * sm((z - 0.08) / 0.12)
        dark, lit = pal(z)
        nn = sm((n - 0.3) / 0.5)
        col = (dark * (1 - nn) + lit * nn) * light * (0.45 + 0.8 * nn)
        aa = a * vis * 0.92
        img = img * (1 - aa) + col * aa
    for i, f in enumerate(flashes):
        r = np.random.default_rng(seed0 + i)
        fl = max(fl, flash_draw(img, tg, f, seed0 + i, 150 + 780 * r.random(), 350 + 900 * r.random(), (0.8 + 0.6 * r.random()) * fsize))
    return img


# ------------------------------------------------------------------ Venus surface (perspective ground plane, half resolution)
HW, HH = W // 2, H // 2
_hy, _hx = np.mgrid[0:HH, 0:HW].astype(f32)
RIDGE = A["ridge"]
_wy = (np.sin(np.pi * (np.arange(512) + 0.5) / 512) ** 2).astype(f32)[:, None]
GM1 = A["m1"] * _wy + np.roll(A["m1"], 256, 0) * (1 - _wy)
GM2 = A["m2"] * _wy + np.roll(A["m2"], 256, 0) * (1 - _wy)


def ground(t, heat=1.0, speed=30.0, hor=330, shimmer=1.0, sunx=None, suny=None):
    yy = np.maximum(_hy - hor, 1.0)
    Z = 220.0 / yy
    X = (_hx - HW / 2) * Z / 260.0
    u = X * 200 + 256; v = Z * 130 + t * speed * 2
    w1 = cv2.remap(GM1, (u % 512).astype(f32), (v % 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    h = cv2.remap(GM2, ((u * 2.1 + (w1 - 0.5) * 90) % 512).astype(f32), ((v * 2.1) % 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * 0.55 + w1 * 0.45
    gy, gx = np.gradient(h)
    k = 1.0 / np.maximum(Z, 0.3)
    shade = np.clip(0.55 - gy * 30 * k + gx * 8 * k, 0.1, 1.2)
    rock = np.array([0.09, 0.05, 0.035], f32) * (shade * (0.6 + 0.8 * h))[..., None]
    rock += np.array([0.5, 0.18, 0.04], f32) * (np.clip(-gy * 40 * k, 0, 1) * 0.35)[..., None]
    crack = (sm((0.3 - h) / 0.035) * sm((Z - 0.5) / 0.6))[..., None] * heat
    rock = rock * (1 - crack * 0.8) + crack * np.array([2.6, 0.75, 0.12], f32) * (0.85 + 0.15 * math.sin(t * 6))
    haze = np.array([0.62, 0.26, 0.07], f32)
    fog = np.clip(1 - Z / 9.0, 0, 1)[..., None] ** 2.2
    col = rock * fog + haze * (1 - fog)
    g = np.clip(_hy / hor, 0, 1)[..., None]
    skyc = np.array([0.12, 0.04, 0.015], f32) * (1 - g) + np.array([0.75, 0.33, 0.09], f32) * g ** 2
    col = np.where((_hy < hor)[..., None], skyc, col)
    # distant volcanoes along the horizon
    mh = (18 + 70 * RIDGE[(np.arange(HW) * 2) % 1024] ** 1.5)
    xs = np.arange(HW)
    vol = np.exp(-((xs - 150) / 60.0) ** 2) * 70 + np.exp(-((xs - 420) / 40.0) ** 2) * 40
    top = hor - (mh + vol)[None, :]
    mt = (_hy >= top) & (_hy < hor)
    col = np.where(mt[..., None], np.array([0.26, 0.10, 0.035], f32) * (0.8 + 0.2 * (_hy - top) / 60.0)[..., None], col)
    if sunx is not None:
        d = np.sqrt((_hx - sunx / 2) ** 2 + (_hy - suny / 2) ** 2)
        col += (np.exp(-d / 60.0) * 1.2 + np.exp(-d / 12.0) * 2.5)[..., None] * np.array([1.0, 0.75, 0.4], f32) * (_hy < hor)[..., None]
    if shimmer > 0:
        mx = (_hx + 1.6 * shimmer * np.sin(_hy * 0.09 + t * 9) * (_hy > hor - 90)).astype(f32)
        col = cv2.remap(col, mx, _hy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.resize(col, (W, H), interpolation=cv2.INTER_LINEAR)


def arrow_arc(img, cx, cy, rx, ry, a0, a1, col, th=8):
    cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)), 0, a0, a1, col, th, cv2.LINE_AA)
    a = math.radians(a1); px, py = cx + rx * math.cos(a), cy + ry * math.sin(a)
    tx, ty = -math.sin(a) * rx, math.cos(a) * ry; n = math.hypot(tx, ty); tx, ty = tx / n, ty / n
    s = 1 if a1 > a0 else -1
    tip = (px + tx * 34 * s, py + ty * 34 * s)
    nx, ny = -ty, tx
    pts = np.array([tip, (px + nx * 22, py + ny * 22), (px - nx * 22, py - ny * 22)], np.int32)
    cv2.fillPoly(img, [pts], col, cv2.LINE_AA)


# ------------------------------------------------------------------ scenes
def sc_hook(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.02 * t)
    R = 470 + 40 * ease(t / d)
    draw_planet(img, W / 2, 1000, R, 0.3 - 0.02 * t)
    return img


def sc_spin(t, d, c, tg):
    sw = ease((t - c[2] + 0.15) / 0.35)
    if sw >= 1:
        rise = ease((t - c[2]) / 1.4)
        img = ground(t, 0.5, 18, sunx=250, suny=660 - 90 * rise)
        return img
    img = sky(tg, 0.75)
    draw_planet(img, W / 2, 920, 430, 1.0 - 0.6 * t)
    a = ease((t - c[1] + 0.1) / 0.4)
    if a > 0:
        arrow_arc(img, W / 2, 920, 520, 150, 200, 340 - 140 * (1 - a), (2.0 * a, 0.9 * a, 0.3 * a))
    if sw > 0:
        img = img * (1 - sw) + ground(t, 0.5, 18, sunx=250, suny=660) * sw
    return img


def pal_venus(z):
    k = np.clip(z / 1.2, 0, 1)
    dark = np.array([0.16, 0.10, 0.02], f32) * (1 - k) + np.array([0.2, 0.12, 0.04], f32) * k
    lit = np.array([1.0, 0.82, 0.3], f32) * (1 - k) + np.array([0.55, 0.42, 0.14], f32) * k
    return dark, lit


def sc_clouds(t, d, c, tg):
    light = 0.9 - 0.4 * ease(t / d)
    img = fly(tg, t, pal_venus, 0.34, light, 1.2, [SC["clouds"]["start"] + f for f in FLASH["clouds"]], 300)
    return img + 2.0 * (1 - ease(t / 0.4))


def sc_heat(t, d, c, tg):
    heat = 0.5 + 0.7 * ease((t - c[1]) / 1.0)
    img = ground(t, heat, 26, shimmer=1.0 + ease((t - c[0]) / 2))
    return img + 4.0 * math.exp(-t / 0.15)


_br = np.random.default_rng(12)
BUB = _br.random((140, 3))


def sc_crush(t, d, c, tg):
    p = ease((t - c[1]) / 1.6)
    img = ground(t, 1.0, 14 - 10 * p, hor=330 + int(70 * p), shimmer=1.6)
    pulse = 1 + 0.015 * p * math.sin(t * 7)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, pulse)
    M[1, 1] *= 1 - 0.05 * p
    img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    rad = np.sqrt(((XX - W / 2) / (W / 2)) ** 2 + ((YY - H / 2) / (H / 2)) ** 2)
    img *= (1 - np.clip((rad - 0.55) / 0.6, 0, 1) ** 1.5 * (0.4 + 0.5 * p))[..., None]
    if p > 0:
        lay = np.zeros_like(img)
        for (u, v, s) in BUB:
            y = H - ((v + t * (0.12 + 0.2 * s)) % 1.0) * H
            x = u * W + 14 * math.sin(t * 3 + u * 30)
            cv2.circle(lay, (int(x), int(y)), int(3 + 8 * s), (0.5 * p, 0.6 * p, 0.7 * p), 2, cv2.LINE_AA)
        img += lay * 0.8
    return img


def lander(img, cx, cy, s, heat):
    met = np.array([0.10, 0.10, 0.105], f32)
    lay = np.zeros((H, W), np.uint8)
    cv2.ellipse(lay, (cx, int(cy + 40 * s)), (int(150 * s), int(38 * s)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    cv2.rectangle(lay, (int(cx - 70 * s), int(cy - 130 * s)), (int(cx + 70 * s), int(cy + 30 * s)), 1, -1)
    cv2.ellipse(lay, (cx, int(cy - 130 * s)), (int(70 * s), int(70 * s)), 0, 180, 360, 1, -1, cv2.LINE_AA)
    cv2.rectangle(lay, (int(cx - 4 * s), int(cy - 290 * s)), (int(cx + 4 * s), int(cy - 190 * s)), 1, -1)
    cv2.ellipse(lay, (int(cx + 60 * s), int(cy - 250 * s)), (int(45 * s), int(22 * s)), -25, 0, 360, 1, -1, cv2.LINE_AA)
    m = lay.astype(f32)[..., None]
    shade = np.clip(0.55 + (XX - cx) / (300 * s), 0.25, 1.3)[..., None]
    body = met * shade + np.array([0.9, 0.22, 0.03], f32) * heat ** 2 * (0.3 + 0.4 * shade)
    img[:] = img * (1 - m) + body * m
    glow(img, cx, cy, 220 * s, (1.0, 0.35, 0.08), 0.25 * heat)


def sc_probe(t, d, c, tg):
    img = ground(t, 1.0, 6, hor=360, shimmer=1.4)
    lost = t - (c[1] + 0.75)
    heat = ease(t / (c[1] + 0.7))
    lander(img, W // 2, 1180, 1.25, heat)
    if lost > 0:
        r = np.random.default_rng(int(tg * 60))
        nz = r.normal(0.35, 0.35, (H // 4, W // 4, 1)).astype(f32)
        nz = cv2.resize(np.repeat(nz, 3, -1), (W, H), interpolation=cv2.INTER_NEAREST)
        k = ease(lost / 0.15)
        img = img * (1 - 0.85 * k) + nz * k
        for _ in range(10):
            a = int(r.integers(0, H - 20)); img[a:a + int(r.integers(3, 20))] = np.roll(img[a:a + 20][: 1], int(r.integers(-80, 80)), 1)
    return img


def sc_twin(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.03 * t)
    z = ease(t / 0.8)
    draw_planet(img, 300, 930, 220 + 20 * z, 0.4 - 0.02 * t)
    sv = np.array([-0.6, 0.3, 0.74]); sv /= np.linalg.norm(sv)
    draw_earth(img, 780, 930, 232 + 21 * z, 1.4 + 0.05 * t, sv)
    return img + 4.0 * math.exp(-t / 0.12)


RENDER = dict(hook=sc_hook, spin=sc_spin, clouds=sc_clouds, heat=sc_heat, crush=sc_crush, probe=sc_probe, twin=sc_twin)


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

HL = {"DAY", "LONGER", "YEAR", "VENUS", "BACKWARDS", "WEST", "SULFURIC", "ACID", "SIXTY", "LEAD", "MERCURY", "THICK", "NINE",
      "HUNDRED", "UNDERWATER", "TWO", "HOURS", "TWIN", "EARTH'S", "SUN", "MELT", "HOTTER"}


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
    hk, sp, cl, ht, cr, pr, tw = (SC[n] for n in ("hook", "spin", "clouds", "heat", "crush", "probe", "twin"))
    if tg < sp["start"]:
        big("THE PLANET", 170, 86); big("FROM HELL", 270, 120, (255, 140, 50), 11)
        if tg > hk["cl"][1]:
            big("1 DAY = 243 EARTH DAYS", 400, 52, (255, 220, 150), 7)
        if tg > hk["cl"][2]:
            big("1 YEAR = 225 EARTH DAYS", 470, 52, (255, 255, 255), 7)
    elif tg < cl["start"]:
        if tg < sp["cl"][2] - 0.1:
            if tg > sp["cl"][1]:
                big("SPINS BACKWARDS", 200, 80, (255, 160, 70))
        else:
            big("SUN RISES IN THE WEST", 200, 66, (255, 210, 120))
    elif tg < ht["start"]:
        if tg > cl["cl"][1]:
            big("SULFURIC ACID", 190, 92, (230, 240, 90), 10); big("CLOUDS", 290, 70)
    elif tg < cr["start"]:
        temp = 460 * ease((tg - ht["cl"][0] - 0.8) / 2.2)
        big(f"{temp:,.0f}°C", 210, 140, (255, 120, 50), 12)
        if tg > ht["cl"][1]:
            big("MELTS LEAD", 340, 66, (255, 220, 150))
        if tg > ht["cl"][2]:
            big("HOTTER THAN MERCURY", 430, 56, (255, 255, 255))
    elif tg < pr["start"]:
        if tg > cr["cl"][1] - 0.2:
            p = 92 * ease((tg - cr["cl"][1] + 0.2) / 1.2)
            big(f"PRESSURE: {p:.0f}× EARTH", 200, 74, (255, 120, 80))
        if tg > cr["cl"][2]:
            big("= 900 M UNDERWATER", 300, 66, (120, 200, 255))
    elif tg < tw["start"]:
        lost = tg - (pr["cl"][1] + 0.75)
        if lost < 0:
            mins = 127 * ease((tg - pr["start"] - 0.3) / (pr["cl"][1] + 0.4 - pr["start"] - 0.3))
            big("VENERA 13", 170, 60, (255, 255, 255), 7)
            big(f"SURVIVED: {int(mins) // 60}H {int(mins) % 60:02d}M", 260, 80, (255, 196, 40))
        else:
            big("SIGNAL LOST", 230, 110, (255, 60, 60), 11)
    else:
        if tg > tw["start"] + 0.2:
            big("VENUS", 640, 58, (255, 200, 120), 7, x=300); big("EARTH", 640, 58, (140, 200, 255), 7, x=780)
        if tg > tw["cl"][1]:
            big("\"EARTH'S TWIN\"", 220, 100, (255, 196, 40), 10)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("heat", "twin"):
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

