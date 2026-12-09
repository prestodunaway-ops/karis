"""'What if the Sun disappeared?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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


# ------------------------------------------------------------------ assets (2x texture resolution)
def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {}
    A["sky"] = assets.make_flatsky(int(W * 1.4), int(H * 1.4), seed=8)
    A["ecol"], A["ecloud"], A["elight"], A["eland"] = assets.make_earth(4096, 2048)
    A["gran1"] = assets.fbm(1024, 2048, 60, 30, 5, 0.6, seed=61, wrap_x=True)
    A["gran2"] = assets.fbm(1024, 2048, 60, 30, 5, 0.6, seed=62, wrap_x=True)
    A["spots"] = assets.fbm(512, 1024, 6, 3, 5, 0.55, seed=63, wrap_x=True)
    A["moon"] = assets.fbm(512, 1024, 8, 4, 7, 0.6, seed=64, wrap_x=True)
    A["rock"] = assets.fbm(64, 1080, 30, 1, 5, 0.6, seed=65)[0]
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]


def sky(tg, gain=1.0, drift=(6, -10), zoom=1.0):
    s = A["sky"]; sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * tg; oy = (sh - H) / 2 + drift[1] * tg
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def region(cx, cy, R, pad=1.15):
    m = int(R * pad) + 4
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    return x0, x1, y0, y1


# ------------------------------------------------------------------ sun
SUN_RIM = cv2.resize(np.random.default_rng(70).random((1, 90)).astype(f32), (720, 1), interpolation=cv2.INTER_CUBIC)[0]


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


# ------------------------------------------------------------------ earth & moon
def draw_earth(img, cx, cy, R, rot, sun, day=1.0, ice=0.0, ambient=0.0, lights=1.0):
    x0, x1, y0, y1 = region(cx, cy, R)
    if x1 <= x0 or y1 <= y0 or R < 1:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d2 = x * x + y * y; d = np.sqrt(d2); inside = d2 < 1
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    tl = np.radians(-20); xt = x * math.cos(tl) - y * math.sin(tl); yt = x * math.sin(tl) + y * math.cos(tl)
    lat = np.arcsin(np.clip(-yt, -1, 1)); lon = np.arctan2(xt, z)
    th, tw = A["ecol"].shape[:2]
    mx = (((lon + rot) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(A["ecol"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mxc = (((lon + rot * 1.25 + 0.4) / TAU) % 1 * tw).astype(f32)
    cl = cv2.remap(A["ecloud"], mxc, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * (1 - 0.7 * ice)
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


def draw_moon(img, cx, cy, R, sun, light):
    x0, x1, y0, y1 = region(cx, cy, R, 1.05)
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d2 = x * x + y * y; inside = d2 < 1; z = np.sqrt(np.clip(1 - d2, 0, 1))
    lat = np.arcsin(np.clip(-y, -1, 1)); lon = np.arctan2(x, z)
    th, tw = A["moon"].shape
    tex = cv2.remap(A["moon"], ((lon / TAU) % 1 * tw).astype(f32), ((0.5 - lat / np.pi) * th).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ndl = np.clip(np.stack([x, -y, z], -1) @ sun, 0, 1)
    c = (0.35 + 0.55 * tex) * ndl * 1.4 * light
    out = img[y0:y1, x0:x1]
    out[:] = np.where(inside[..., None], c[..., None] * np.array([0.95, 0.93, 0.9], f32), out)


# ------------------------------------------------------------------ scenes (t local, d duration, c clause starts local)
SUNV = np.array([-0.6, 0.35, 0.72]); SUNV /= np.linalg.norm(SUNV)


def sc_sun(t, d, c, tg):
    img = sky(tg, 0.6)
    tv = c[1] - 0.25  # vanish moment (end of first clause)
    if t < tv:
        R = 560 + 40 * t
        draw_sun(img, W / 2, 840, R, t)
    elif t < tv + 0.35:
        k = (t - tv) / 0.35
        draw_sun(img, W / 2, 840, 600 * (1 - k) ** 3, t, 1 + 2 * k)
        img += (3.5 * (1 - k)) * np.exp(-((XX - W / 2) ** 2 + (YY - 840) ** 2) / (2 * 300 ** 2))[..., None]
    if t >= c[1] - 0.05:
        a = sm((t - c[1] + 0.05) / 0.25)
        e = np.zeros_like(img) + sky(tg, 0.6)
        draw_earth(e, W / 2, 1000 + 60 * (t - c[1]), 470, 1.0 + t * 0.06, SUNV)
        img = img * (1 - a) + e * a
    return img


def sc_light(t, d, c, tg):
    img = sky(tg, 0.55)
    sy, ey = 330, 1460
    gone = 0.55 + 0.45 * math.sin(t * 6)
    cv2.circle(img, (W // 2, sy), 150, (0.5 * gone, 0.25 * gone, 0.08 * gone), 3, cv2.LINE_AA)
    p = ease(t / (d * 0.98))
    front = sy + 150 + (ey - 60 - sy - 150) * p
    r = np.sqrt((XX - W / 2) ** 2 + (YY - sy) ** 2)
    rf = front - sy
    band = (r < rf) * np.exp(-(rf - r) / 60) * 0.35 + np.exp(-((r - rf) / 6) ** 2) * 1.6
    img += band[..., None] * np.array([1.0, 0.72, 0.35], f32) * (YY > sy)[..., None]
    draw_earth(img, W / 2, ey, 70, 1.0 + tg * 0.06, np.array([0, 1.0, 0.25]) / math.hypot(1, 0.25))
    return img


def orbit_pos(tg):
    s = SC["orbit"]["start"]
    a = -math.pi / 2 + (tg - s) * 0.9
    return a


def sc_orbit(t, d, c, tg):
    img = sky(tg, 0.6)
    cx, cy, Ro = W / 2, 900, 380
    for k in range(64):
        if k % 2 == 0:
            a0, a1 = k * TAU / 64, (k + 1) * TAU / 64
            cv2.line(img, (int(cx + 150 * math.cos(a0)), int(cy + 150 * math.sin(a0))),
                     (int(cx + 150 * math.cos(a1)), int(cy + 150 * math.sin(a1))), (0.6, 0.3, 0.1), 2, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), Ro, (0.12, 0.2, 0.35), 2, cv2.LINE_AA)
    a = orbit_pos(tg)
    for k in range(40):
        aa = a - k * 0.03
        cv2.circle(img, (int(cx + Ro * math.cos(aa)), int(cy + Ro * math.sin(aa))), 3, (0.3 * (1 - k / 40), 0.6 * (1 - k / 40), 1.2 * (1 - k / 40)), -1, cv2.LINE_AA)
    ex, ey = cx + Ro * math.cos(a), cy + Ro * math.sin(a)
    sv = np.array([cx - ex, -(cy - ey), 25.0]); sv /= np.linalg.norm(sv)
    draw_earth(img, ex, ey, 46, tg * 0.4, sv)
    return img


def sc_flyoff(t, d, c, tg):
    s = SC["flyoff"]
    cx, cy, Ro = W / 2, 900, 380
    a = orbit_pos(s["start"])
    ex0, ey0 = cx + Ro * math.cos(a), cy + Ro * math.sin(a)
    tx, ty = -math.sin(a), math.cos(a)
    v = 130 * max(0, t - 0.4) ** 1.25
    ex, ey = ex0 + tx * v, ey0 + ty * v
    cam = ease((t - 1.0) / 2.5)
    ox, oy = (W / 2 - ex) * cam, (980 - ey) * cam
    img = sky(tg, 0.45)
    fade = 1 - ease(t / 0.8)
    cv2.circle(img, (int(cx + ox), int(cy + oy)), Ro, (0.12 * fade, 0.2 * fade, 0.35 * fade), 2, cv2.LINE_AA)
    L = np.linspace(0, 2200, 60)
    for k in range(0, 60, 2):
        p0 = (int(ex0 + tx * L[k] + ox), int(ey0 + ty * L[k] + oy)); p1 = (int(ex0 + tx * L[k + 1] + ox), int(ey0 + ty * L[k + 1] + oy))
        cv2.line(img, p0, p1, (0.35, 0.35, 0.5), 2, cv2.LINE_AA)
    sv = np.array([cx - ex0, -(cy - ey0), 25.0]); sv /= np.linalg.norm(sv)
    day = 1 - ease(t / 0.6)
    R = 46 + 160 * cam
    draw_earth(img, ex + ox, ey + oy, R, tg * 0.4, sv, day=day, ambient=0.05)
    return img


def sc_dark(t, d, c, tg):
    img = sky(tg, 0.5)
    draw_earth(img, W / 2 - 60, 1150, 420, 2.0 + tg * 0.05, SUNV, day=0.0, ambient=0.06)
    ml = 1 - ease((t - 0.6) / 1.4)
    draw_moon(img, 790, 520, 95, np.array([-0.7, 0.3, 0.65]), ml)
    if ml < 1:
        cv2.circle(img, (790, 520), 98, (0.08 * (1 - ml), 0.1 * (1 - ml), 0.14 * (1 - ml)), 2, cv2.LINE_AA)
    return img


def temperature(tg):
    s = SC["freeze"]; c = [x - s["start"] for x in s["cl"]]
    t = tg - s["start"]
    k1 = ease((t - c[0]) / (c[2] - c[0]))
    k2 = ease((t - c[2]) / (s["end"] - s["start"] - c[2] - 0.4))
    return 15 - 33 * k1 - 52 * k2


def sc_freeze(t, d, c, tg):
    img = sky(tg, 0.45)
    ice = ease(t / (d - 0.3)) ** 0.8
    draw_earth(img, W / 2, 1260, 760, 2.3 + tg * 0.03, SUNV, day=0.0, ice=ice, ambient=0.22, lights=1 - ice)
    rng = np.random.default_rng(int(tg * 60))
    n = 260
    xs = rng.random(n) * W; ys = rng.random(n) * H
    img[ys.astype(int), xs.astype(int)] += np.array([0.5, 0.7, 1.0], f32) * ice * 2
    return img


VENT = np.random.default_rng(81).random((420, 4))
WORMS = np.random.default_rng(82).random((26, 3))


def sc_vents(t, d, c, tg):
    img = np.zeros((H, W, 3), f32)
    depth = np.clip((YY - 380) / 1400, 0, 1)[..., None]
    img += (np.array([0.0, 0.035, 0.08], f32) * (1 - depth) + np.array([0.0, 0.008, 0.02], f32) * depth)
    ice = (YY < 380 + 25 * np.sin(XX / 70 + 1.3) + 12 * np.sin(XX / 23))
    img[ice] = np.array([0.35, 0.5, 0.65], f32) * 0.6
    for k in range(7):
        x0 = 80 + k * 150 + 30 * math.sin(k * 3)
        cv2.line(img, (int(x0), 0), (int(x0 + 40 * math.sin(k)), 330 + 20 * (k % 3)), (0.7, 0.85, 1.0), 2, cv2.LINE_AA)
    rock = A["rock"]
    floor = (1540 - (rock - 0.5) * 220 - 160 * np.exp(-((np.arange(W) - W / 2) / 120) ** 2)).astype(int)
    for x in range(W):
        img[floor[x]:, x] = np.array([0.02, 0.015, 0.02], f32)
    vx, vy = W / 2, int(floor[W // 2])
    pts = np.array([[vx - 70, H], [vx - 40, vy + 10], [vx - 25, vy - 120], [vx + 25, vy - 120], [vx + 45, vy + 10], [vx + 80, H]], np.int32)
    cv2.fillPoly(img, [pts], (0.06, 0.04, 0.035))
    cv2.polylines(img, [pts], False, (0.3, 0.12, 0.05), 2, cv2.LINE_AA)
    top = (vx, vy - 120)
    glow = np.exp(-((XX - top[0]) ** 2 + (YY - top[1]) ** 2) / (2 * 230 ** 2))
    img += glow[..., None] * np.array([1.0, 0.4, 0.1], f32) * (0.45 + 0.1 * math.sin(t * 7))
    plume = np.zeros_like(img)
    for k, (u, v, w_, q) in enumerate(VENT):
        life = ((t * (0.35 + 0.3 * w_) + u) % 1.0)
        py = top[1] - life * 1000
        px = top[0] + (v - 0.5) * 60 * (1 + life * 4) + 40 * math.sin(life * 6 + k)
        b = (1 - life) ** 1.5 * (0.6 + q)
        cv2.circle(plume, (int(px), int(py)), int(2 + 6 * life), (1.0 * b, 0.45 * b, 0.12 * b), -1, cv2.LINE_AA)
    img += plume * (YY > 420)[..., None]
    life_a = ease((t - c[3]) / 1.0)
    for k, (u, hgt, ph) in enumerate(WORMS):
        bx = vx + (u - 0.5) * 520
        if abs(bx - vx) < 60:
            continue
        by = int(floor[int(np.clip(bx, 0, W - 1))])
        L = (60 + 140 * hgt) * (0.3 + 0.7 * life_a)
        sway = 18 * math.sin(t * 1.6 + ph * 6)
        tip = (int(bx + sway), int(by - L))
        cv2.line(img, (int(bx), by), tip, (0.75, 0.7, 0.6), 4, cv2.LINE_AA)
        cv2.circle(img, tip, 9, (1.6 * (0.3 + 0.7 * life_a), 0.15, 0.2), -1, cv2.LINE_AA)
    for k in range(30):
        y = (H - ((t * 120 + k * 97) % 1500)); x = vx + 300 * math.sin(k * 7.1) + 10 * math.sin(t * 3 + k)
        cv2.circle(img, (int(x), int(y)), 3 + k % 4, (0.25, 0.4, 0.55), 1, cv2.LINE_AA)
    return img


def sc_outro(t, d, c, tg):
    img = sky(tg, 1.1, zoom=1 + 0.04 * t)
    draw_earth(img, W / 2 + 40 * t, 980, 60, tg * 0.3, SUNV, day=0.0, ice=1.0, ambient=0.35, lights=0)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(sun=sc_sun, light=sc_light, orbit=sc_orbit, flyoff=sc_flyoff, dark=sc_dark, freeze=sc_freeze, vents=sc_vents, outro=sc_outro)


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


HL = {"SUN", "VANISHED", "EIGHT", "MINUTES", "GONE", "GRAVITY", "NOTHING", "DARK", "MOON", "FREEZING", "SEVENTY",
      "ICE", "LIQUID", "LIFE", "FOLLOW", "DISAPPEAR", "LIGHT", "EARTH", "STRAIGHT", "WEEK", "YEAR"}
CHUNKS = []
for c in CL:
    words = c["text"].upper().replace(",", "").replace("...", " ").replace(".", " ").replace("'S", "’S").split()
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
T_START, T_END = SC["sun"]["cl"][2] - 0.1, SC["flyoff"]["start"] + 0.15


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
                colr = (255, 196, 40) if w_.strip("?!’S") in HL or w_.strip("?!") in HL else (255, 255, 255)
                dr.text((x, H * 0.66), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, size // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * 0.28
    if tg < SC["sun"]["cl"][1]:
        for j, ln in enumerate(["WHAT IF THE SUN", "DISAPPEARED?"]):
            dr.text((W / 2, 250 + j * 84), ln, font=font(70), anchor="mm", fill=(255, 255, 255), stroke_width=7, stroke_fill=(0, 0, 0))
    if T_START <= tg < T_END:
        rem = max(0.0, 500 * (1 - (tg - T_START) / (T_END - 0.15 - T_START)))
        s = f"{int(rem // 60)}:{int(rem % 60):02d}"
        pulse = int(255 * (0.75 + 0.25 * math.sin(tg * 12))) if rem < 60 else 255
        dr.text((W / 2, 250), s, font=font(150), anchor="mm", fill=(255, pulse, 60), stroke_width=9, stroke_fill=(0, 0, 0))
        dr.text((W / 2, 350), "SUNLIGHT STILL ARRIVING" if rem > 0 else "LIGHTS OUT", font=font(44), anchor="mm",
                fill=(255, 255, 255), stroke_width=5, stroke_fill=(0, 0, 0))
    fz = SC["freeze"]
    if fz["start"] + 0.2 <= tg < fz["end"]:
        temp = temperature(tg)
        dr.text((W / 2, 260), f"{temp:+.0f}°C", font=font(170), anchor="mm", fill=(140, 210, 255) if temp < 0 else (255, 220, 120),
                stroke_width=9, stroke_fill=(0, 0, 0))
        dr.text((W / 2, 370), "AVERAGE SURFACE TEMPERATURE", font=font(38), anchor="mm", fill=(255, 255, 255), stroke_width=5, stroke_fill=(0, 0, 0))
    ou = SC["outro"]
    if tg > ou["start"] + 1.0:
        dr.text((W / 2, 300), "COMMENT BELOW ↓", font=font(76), anchor="mm", fill=(255, 196, 40), stroke_width=8, stroke_fill=(0, 0, 0))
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("flyoff",):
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
