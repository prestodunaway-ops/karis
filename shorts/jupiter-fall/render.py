"""'What if you fell into Jupiter?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.4), int(H * 1.4), seed=11), "jup": make_jupiter()}
    for i in range(3):
        n = assets.fbm(1024, 1024, 5, 5, 7, 0.58, seed=100 + i, wrap_x=True)
        d = assets.fbm(1024, 1024, 12, 12, 5, 0.5, seed=110 + i, wrap_x=True)
        A[f"cl{i}"] = np.stack([n * 0.7 + d * 0.3, sm((n - 0.42) / 0.22)], -1).astype(f32)
    for i in range(3):  # make tiles periodic in y as well (fbm only wraps in x)
        w_ = (np.sin(np.pi * (np.arange(1024) + 0.5) / 1024) ** 2).astype(f32)[:, None, None]
        A[f"cl{i}"] = A[f"cl{i}"] * w_ + np.roll(A[f"cl{i}"], 512, 0) * (1 - w_)
    A["m1"] = assets.fbm(512, 512, 6, 6, 6, 0.55, seed=120, wrap_x=True)
    A["m2"] = assets.fbm(512, 512, 10, 10, 5, 0.55, seed=121, wrap_x=True)
    np.savez(p, **A)
    return A


fbm = assets.fbm
A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
RAD = np.sqrt(((XX - W / 2) / (W / 2)) ** 2 + ((YY - H / 2) / (H / 2)) ** 2)
EDGE = np.clip((RAD - 0.55) / 0.6, 0, 1) ** 1.6


def sky(tg, gain=1.0, drift=(6, -10), zoom=1.0):
    s = A["sky"]; sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * tg; oy = (sh - H) / 2 + drift[1] * tg
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def region(cx, cy, R, pad=1.15):
    m = int(R * pad) + 4
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    return x0, x1, y0, y1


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


# ------------------------------------------------------------------ scenes (t local, d duration, c clause starts local)
def rot(tg):
    return 0.6 + 0.045 * tg


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.02 * t)
    R = 470 + 80 * ease(t / d)
    draw_jupiter(img, W / 2, 1010, R, rot(tg))
    if t > c[2]:
        a = ease((t - c[2]) / 0.3)
        cv2.circle(img, (300, 470), 7, (3 * a, 3 * a, 3.2 * a), -1, cv2.LINE_AA)
        cv2.circle(img, (300, 470), int(22 + 6 * math.sin(t * 8)), (1.0 * a, 0.3 * a, 0.2 * a), 3, cv2.LINE_AA)
    return img


_er = np.random.default_rng(7)
STREAK = _er.random((320, 3))


def sc_entry(t, d, c, tg):
    fire = ease((t - c[2] + 0.3) / 1.4)
    dx, dy = (np.random.default_rng(int(tg * 600)).normal(size=2) * 18 * fire) if fire > 0 else (0, 0)
    img = sky(tg, 0.85 * (1 - fire), zoom=1.02)
    k = ease(t / d) ** 1.6
    R = 550 * math.exp(4.2 * k)
    cy = 1010 + R * 0.55 * k + dy
    draw_jupiter(img, W / 2 + dx, cy, R, rot(tg) + 0.08 * k, flat=0.935 + 0.06 * k)
    sp = 0.3 + 2.5 * k
    if sp > 0.3:
        lay = np.zeros_like(img)
        for (a, ph, s) in STREAK:
            ang = a * TAU
            r = 60 * math.exp(((ph + t * sp * (0.6 + s)) % 1) * 3.2)
            L = r * (0.12 + 0.25 * k + 0.4 * fire)
            x0 = W / 2 + math.cos(ang) * r; y0 = H / 2 + math.sin(ang) * r
            x1 = W / 2 + math.cos(ang) * (r + L); y1 = H / 2 + math.sin(ang) * (r + L)
            b = (0.25 + 0.5 * s) * min(1, r / 300) * (0.4 + k)
            colr = (b * 1.5, b * 0.55, b * 0.12) if fire > 0.2 else (b * 0.8, b * 0.85, b)
            cv2.line(lay, (int(x0), int(y0)), (int(x1), int(y1)), colr, 2 + int(3 * fire), cv2.LINE_AA)
        img += lay
    if fire > 0:
        fl = 0.85 + 0.15 * math.sin(t * 40) * math.sin(t * 23)
        img = img * (1 - 0.55 * fire) + np.array([0.45, 0.10, 0.02], f32) * 0.55 * fire
        img += (EDGE[..., None] * np.array([1.9, 0.42, 0.06], f32)) * fire * fl
    tail = ease((t - (d - 0.25)) / 0.25)
    return img + 5.0 * tail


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


_wr = np.random.default_rng(13)
ICE = _wr.random((260, 3))


def ice_streaks(img, t, strength):
    lay = np.zeros_like(img)
    for (u, v, s) in ICE:
        x = ((u + t * (1.8 + 2.5 * s)) % 1.3 - 0.15) * W
        y = v * H + (x - W / 2) * 0.18
        L = 60 + 140 * s
        b = (0.35 + 0.6 * s) * strength
        cv2.line(lay, (int(x - L), int(y - L * 0.18)), (int(x), int(y)), (b, b, b * 1.05), 1 + int(2 * s), cv2.LINE_AA)
    img += lay


def pal_clouds(z):
    k = np.clip(z / 1.2, 0, 1)
    dark = np.array([0.20, 0.09, 0.04], f32) * (1 - k) + np.array([0.24, 0.13, 0.07], f32) * k
    lit = np.array([1.0, 0.74, 0.46], f32) * (1 - k) + np.array([0.46, 0.30, 0.18], f32) * k
    return dark, lit


def sc_clouds(t, d, c, tg):
    light = 0.85 - 0.3 * ease(t / d)
    img = fly(tg, t, pal_clouds, 0.32, light, 1.0 + 1.5 * ease((t - c[2]) / 0.6), [SC["clouds"]["start"] + f for f in FLASH["clouds"]], 300)
    ice_streaks(img, t, 0.25 + 0.9 * ease((t - c[2]) / 0.6))
    a = 1 - ease(t / 0.5)
    return img + 3.0 * a


def pal_dark(z):
    k = np.clip(z / 1.2, 0, 1)
    return np.array([0.03, 0.008, 0.004], f32), np.array([0.26, 0.07, 0.03], f32) * (1 - 0.6 * k)


def sc_dark(t, d, c, tg):
    light = 0.8 - 0.55 * ease(t / d)
    img = fly(tg, t, pal_dark, 0.22, light, 0.6, [SC["dark"]["start"] + f for f in FLASH["dark"]], 500, 0.45)
    p = ease((t - c[1]) / 1.5)
    pulse = 1 + 0.012 * p * math.sin(t * 9)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), 0.4 * p * math.sin(t * 3), pulse)
    img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    img *= (1 - EDGE[..., None] * (0.6 + 0.35 * p))
    img += EDGE[..., None] * np.array([0.5, 0.06, 0.02], f32) * p * (0.7 + 0.3 * math.sin(t * 6))
    return img


HW, HH = W // 2, H // 2
_hy, _hx = np.mgrid[0:HH, 0:HW].astype(f32)
HOR = 330


def metal_surface(t, heat):
    yy = np.maximum(_hy - HOR, 1.0)
    Z = 220.0 / yy
    X = (_hx - HW / 2) * Z / 260.0
    u = X * 90 + 256; v = Z * 60 + t * 130
    w1 = cv2.remap(A["m1"], (u % 512).astype(f32), (v % 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    u2 = u * 1.6 + (w1 - 0.5) * 140 + t * 25; v2 = v * 1.6 + (w1 - 0.5) * 140
    h = cv2.remap(A["m2"], (u2 % 512).astype(f32), (v2 % 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * 0.6 + w1 * 0.4
    gy, gx = np.gradient(h)
    k = 1.0 / np.maximum(Z, 0.3)
    nx, ny = -gx * 18 * k, -gy * 18 * k
    spec = np.clip(1 - (nx * 0.3 + ny + 0.55) ** 2 * 2.5, 0, 1) ** 6
    env = np.clip(0.5 + ny * 1.2, 0, 1)
    col = np.array([0.08, 0.09, 0.12], f32) + env[..., None] * np.array([0.35, 0.40, 0.55], f32) + spec[..., None] * np.array([1.4, 1.35, 1.3], f32)
    crack = sm((0.3 - h) / 0.05)[..., None] * heat
    col = col * (1 - crack * 0.7) + crack * np.array([2.6, 0.9, 0.2], f32)
    fog = np.clip(1 - Z / 9.0, 0, 1)[..., None]
    sk = np.array([0.22, 0.05, 0.02], f32) * (1 + 0.4 * heat)
    col = col * fog + sk * (1 - fog)
    col[: HOR + 1] = sk * (0.4 + 0.6 * (_hy[: HOR + 1] / HOR))[..., None]
    return cv2.resize(col, (W, H), interpolation=cv2.INTER_LINEAR)


ARC_T = np.arange(0.3, 6.0, 0.62)


def sc_metal(t, d, c, tg):
    heat = 0.4 + 0.8 * ease((t - c[2]) / 1.0)
    img = metal_surface(t, heat)
    lay = np.zeros_like(img)
    fl = 0.0
    for i, a0 in enumerate(ARC_T):
        k = t - a0
        if 0 <= k < 0.22:
            r = np.random.default_rng(800 + i)
            x0 = int(100 + 880 * r.random()); x1 = int(x0 + r.normal() * 260)
            f = 1.0 if k < 0.05 else 0.5 * math.exp(-(k - 0.05) / 0.06)
            cv2.polylines(lay, [bolt(800 + i, x0, 0, x1, int(HOR * 2 + 60 + 300 * r.random()), 7, 0.18)], False, (2.4 * f, 2.6 * f, 3.4 * f), 3, cv2.LINE_AA)
            fl = max(fl, f)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 9) * 2.0
    img *= 1 + 0.35 * fl
    return img * ease(t / 0.4) + (1 - ease(t / 0.4)) * 0.0


JC = (300, 960); JR = 520


def cutaway(img, t, marker):
    cx, cy = JC
    x0, x1, y0, y1 = region(cx, cy, JR, 1.0)
    x = (XX[y0:y1, x0:x1] - cx) / JR; y = (YY[y0:y1, x0:x1] - cy) / JR
    r = np.sqrt(x * x + y * y)
    m = (x > 0) & (r < 1)
    th = np.arctan2(y, x)
    shimmer = 0.85 + 0.15 * np.sin(r * 40 - t * 3 + th * 6)
    col = np.where((r > 0.965)[..., None], np.array([0.95, 0.72, 0.48], f32),
          np.where((r > 0.82)[..., None], (np.array([0.18, 0.28, 0.45], f32) * (1 - (1 - r)[..., None] * 3) + np.array([0.40, 0.42, 0.55], f32) * ((1 - r)[..., None] * 3)),
          np.where((r > 0.22)[..., None], np.array([0.55, 0.62, 0.80], f32) * (0.6 + 0.8 * (0.82 - r) / 0.6)[..., None] * shimmer[..., None],
                   np.array([2.2, 1.1, 0.35], f32) * (1.3 - r * 2)[..., None])))
    col = col * (0.75 + 0.25 * np.clip(-y + 0.5, 0, 1))[..., None]
    out = img[y0:y1, x0:x1]
    out[:] = np.where(m[..., None], col * 1.1, out)
    cv2.line(img, (cx, cy - JR), (cx, cy + JR), (0.06, 0.05, 0.05), 3, cv2.LINE_AA)
    for rr in (0.965, 0.82, 0.22):
        cv2.ellipse(img, (cx, cy), (int(JR * rr), int(JR * rr)), 0, -90, 90, (0.08, 0.06, 0.06), 2, cv2.LINE_AA)
    if marker > 0:
        a = math.radians(-38); rm = 1.0 - 0.42 * marker
        mx, my = int(cx + math.cos(a) * rm * JR), int(cy + math.sin(a) * rm * JR)
        cv2.circle(img, (mx, my), 9, (3.0, 0.4, 0.3), -1, cv2.LINE_AA)
        cv2.circle(img, (mx, my), int(20 + 8 * math.sin(t * 9)), (1.6, 0.2, 0.15), 3, cv2.LINE_AA)


LABELS = [("CLOUDS", (0.985, -62)), ("LIQUID HYDROGEN", (0.9, -22)), ("METALLIC HYDROGEN", (0.55, 12)), ("CORE", (0.1, 40))]


def sc_bottom(t, d, c, tg):
    img = sky(tg, 0.75)
    draw_jupiter(img, JC[0], JC[1], JR, rot(tg), flat=1.0, tilt=0)
    cutaway(img, t, ease(t / (d - 0.5)))
    return img * ease(t / 0.35) + 4.0 * (1 - ease(t / 0.35))


def sc_outro(t, d, c, tg):
    img = sky(tg, 1.0, zoom=1 + 0.04 * t)
    draw_jupiter(img, W / 2, 1000, 520 - 50 * t, rot(tg) + 0.03 * t)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(hook=sc_hook, entry=sc_entry, clouds=sc_clouds, dark=sc_dark, metal=sc_metal, bottom=sc_bottom, outro=sc_outro)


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

HL = {"JUPITER", "JUPITER'S", "NO", "GROUND", "JUMP", "HUNDRED", "THOUSAND", "FIREBALL", "SURVIVES", "AMMONIA", "ICE", "FOUR",
      "LIGHTNING", "LIGHT", "DISAPPEARS", "PRESSURE", "CRUSHES", "OCEAN", "METAL", "SUN", "NEVER", "ISN'T", "ONE", "FOLLOW", "DOWN"}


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
    hk, en, cl, dk, mt, bt, ou = (SC[n] for n in ("hook", "entry", "clouds", "dark", "metal", "bottom", "outro"))
    if tg < en["start"]:
        big("WHAT IF YOU FELL", 190, 78); big("INTO JUPITER?", 285, 96, (255, 170, 60))
        if tg > hk["cl"][2]:
            big("YOU", 470, 44, (255, 90, 70), 6, x=345, anchor="lm")
    elif tg < cl["start"]:
        if tg > en["cl"][1]:
            mph = 134000 * ease((tg - en["cl"][1]) / 1.6)
            big(f"{mph:,.0f} MPH", 220, 104, (255, 190, 60) if tg > en["cl"][2] else (90, 220, 255))
    elif tg < dk["start"]:
        dep = 250 * ease((tg - cl["start"]) / (cl["end"] - cl["start"]))
        big(f"DEPTH: {dep:,.0f} KM", 190, 60, (255, 255, 255), 7)
        if tg > cl["cl"][2]:
            big("WINDS: 400 MPH", 285, 78, (90, 220, 255))
        if tg > cl["cl"][3]:
            big("SUPERBOLTS", 375, 70, (255, 230, 90))
    elif tg < mt["start"]:
        dep = 250 + 3750 * ease((tg - dk["start"]) / (dk["end"] - dk["start"]))
        big(f"DEPTH: {dep:,.0f} KM", 190, 60, (255, 255, 255), 7)
        if tg > dk["cl"][1]:
            p = 1000 * ease((tg - dk["cl"][1]) / 1.4)
            big(f"PRESSURE: {p:,.0f}× EARTH", 290, 66, (255, 90, 70))
    elif tg < bt["start"]:
        dep = 4000 + 11000 * ease((tg - mt["start"]) / (mt["end"] - mt["start"]))
        big(f"DEPTH: {dep:,.0f} KM", 190, 60, (255, 255, 255), 7)
        if tg > mt["cl"][2]:
            big("UP TO 20,000°C", 290, 84, (255, 150, 60)); big("SUN'S SURFACE: 5,500°C", 370, 48, (255, 230, 150), 6)
    elif tg < ou["start"]:
        if tg > bt["cl"][1] - 0.1:
            big("NO SURFACE", 190, 110, (255, 80, 70), 10)
        a = ease((tg - bt["start"]) / 0.6)
        if a > 0:
            for name, (rr, ang) in LABELS:
                px, py = JC[0] + math.cos(math.radians(ang)) * rr * JR, JC[1] + math.sin(math.radians(ang)) * rr * JR
                ly = {"CLOUDS": 420, "LIQUID HYDROGEN": 620, "METALLIC HYDROGEN": 900, "CORE": 1100}[name]
                dr.line([(px, py), (835, ly)], fill=(255, 255, 255), width=3)
                parts = name.split(" ")
                for j, ptxt in enumerate(parts):
                    big(ptxt, ly + (j - (len(parts) - 1) / 2) * 44, 40, (255, 255, 255), 5, x=845, anchor="lm")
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("stop",):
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

