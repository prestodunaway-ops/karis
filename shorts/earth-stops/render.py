"""'What if Earth stopped spinning?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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
    el = assets.fbm(1024, 2048, 3, 2, 8, 0.55, seed=21, wrap_x=True)
    A["elev"] = el; A["sea0"] = np.array(np.quantile(el, 0.67))
    moist = assets.fbm(1024, 2048, 4, 2, 6, 0.6, seed=22, wrap_x=True)[..., None]
    hi = np.clip((el - 0.7) * 4, 0, 1)[..., None]
    lt = np.array([0.06, 0.12, 0.035], f32) * (1 - moist) + np.array([0.32, 0.24, 0.12], f32) * moist
    A["landt"] = (lt * (1 - hi) + np.array([0.24, 0.21, 0.18], f32) * hi).astype(f32)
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
SUNV = np.array([-0.62, 0.3, 0.72]); SUNV /= np.linalg.norm(SUNV)
ST = SC["stop"]["start"] + (SC["stop"]["cl"][0] - SC["stop"]["start"]) + 0.55  # the moment Earth stops
RL = SC["relax"]["start"]
_g = np.arange(0, DUR + 1, 1 / 600)
_rate = np.where(_g < ST, 1.0 + 0.6 * np.clip(_g / ST, 0, 1) ** 2, 0.0)
_rate = np.where(_g >= RL + 0.6, 0.22 * np.clip((_g - RL - 0.6) / 1.5, 0, 1), _rate)
ROT = np.concatenate([[0], np.cumsum(_rate[:-1]) / 600])


def rot(tg):
    return float(np.interp(tg, _g, ROT)) + 1.4


def shake(tg, amp=26, dur=1.4):
    k = tg - ST
    if k < 0 or k > dur:
        return 0.0, 0.0
    r = np.random.default_rng(int(tg * 600))
    a = amp * (1 - k / dur) ** 2
    return r.normal() * a, r.normal() * a


def speed_arcs(img, cx, cy, R, tg, strength):
    if strength <= 0:
        return
    for k in range(22):
        r_ = R * (1.06 + 0.012 * k)
        a0 = (tg * (220 + 9 * k) + k * 47) % 360
        L = 30 + 25 * (k % 4)
        c = (0.35 * strength, 0.75 * strength, 1.4 * strength)
        cv2.ellipse(img, (int(cx), int(cy)), (int(r_), int(r_ * 0.98)), 0, a0, a0 + L, c, 3, cv2.LINE_AA)


def sc_spin(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1 + 0.03 * t)
    R = 400 + 45 * ease(t / d)
    draw_earth(img, W / 2, 960, R, rot(tg), SUNV)
    speed_arcs(img, W / 2, 960, R, tg, 0.6 + 0.6 * ease(t / d))
    return img


_dr = np.random.default_rng(91)
DEB = _dr.random((1400, 5))


def sc_stop(t, d, c, tg):
    dx, dy = shake(tg)
    img = sky(tg, 0.7)
    R = 445
    cx, cy = W / 2 + dx, 960 + dy
    draw_earth(img, cx, cy, R, rot(tg), SUNV)
    k = tg - ST
    if k < 0:
        speed_arcs(img, cx, cy, R, tg, 1.2)
    else:
        img += (4.0 * math.exp(-k / 0.12))
        ring = 1 + 2.2 * k
        cv2.circle(img, (int(cx), int(cy)), int(R * ring), (0.6 * math.exp(-k), 0.8 * math.exp(-k), 1.2 * math.exp(-k)), 10, cv2.LINE_AA)
        lay = np.zeros_like(img)
        for (u, v, s, col_, sz) in DEB:
            lat = math.asin(2 * v - 1) * 0.9; lon = (u - 0.5) * math.pi * 0.95
            x0 = R * math.cos(lat) * math.sin(lon); y0 = -R * math.sin(lat)
            if math.cos(lat) * math.cos(lon) < 0.05:
                continue
            sp = (500 + 900 * s) * math.cos(lat)
            tt = max(0.0, k - 0.05 * s)
            if tt > 1.2:
                tt = (tt - 1.2 + s * 2.2) % 2.2  # keep streaming east
            x = cx + x0 + sp * tt; y = cy + y0 - 140 * tt * (0.3 + s) + 60 * tt * tt
            tl = min(sp * 0.06, 90)
            b = (0.6 + 0.8 * col_) * max(0, 1 - tt / 2.4) * (1 - ease((k - (d - (ST - SC['stop']['start']) - 0.5)) / 0.5))
            cc = (0.9 * b, 0.75 * b, 0.55 * b) if col_ < 0.6 else (1.2 * b, 1.2 * b, 1.3 * b)
            cv2.line(lay, (int(x - tl), int(y)), (int(x), int(y)), cc, 1 + int(sz * 3), cv2.LINE_AA)
        img += lay
    return img


_wr = np.random.default_rng(92)
WIND = _wr.random((1600, 3))


def sc_wind(t, d, c, tg):
    img = sky(tg, 0.6)
    R = 500
    cx, cy = W / 2, 960
    draw_earth(img, cx, cy, R, rot(tg), SUNV)
    haze = ease(t / 3)
    x0, x1, y0, y1 = region(cx, cy, R, 1.0)
    dd = ((XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2) < R * R
    img[y0:y1, x0:x1] = np.where(dd[..., None], img[y0:y1, x0:x1] * (1 - 0.45 * haze) + np.array([0.35, 0.27, 0.18], f32) * 0.45 * haze, img[y0:y1, x0:x1])
    lay = np.zeros_like(img)
    tl = np.radians(-20)
    for (u, v, s) in WIND:
        lat = math.asin(2 * v - 1)
        w_ = (1.4 + 1.6 * s) * math.cos(lat) + 0.2
        lon = (u * TAU + w_ * t) % TAU - math.pi
        pts = []
        for j in range(5):
            l2 = lon - j * 0.05 * w_
            z = math.cos(lat) * math.cos(l2)
            if z < 0:
                break
            x = math.cos(lat) * math.sin(l2); y = -math.sin(lat)
            xr = x * math.cos(tl) + y * math.sin(tl); yr = -x * math.sin(tl) + y * math.cos(tl)
            pts.append((cx + R * 1.01 * xr, cy + R * 1.01 * yr))
        if len(pts) > 1:
            b = 0.55 + 0.6 * s
            cv2.polylines(lay, [np.array(pts, np.int32)], False, (0.9 * b, 0.92 * b, 1.0 * b), 2, cv2.LINE_AA)
    img += lay * 0.9
    return img


ELEV, LANDT = A["elev"], A["landt"]
SEA0 = float(A["sea0"])
LATG = ((0.5 - (np.arange(ELEV.shape[0]) + 0.5) / ELEV.shape[0]) * np.pi)[:, None]
COS2 = (np.cos(LATG) ** 2).astype(f32)


def sc_ocean(t, d, c, tg):
    img = sky(tg, 0.6)
    surge = 0.11 * math.sin(math.pi * float(np.clip((t - c[0]) / (c[1] - c[0] + 0.4), 0, 1)))
    drain = ease((t - c[1]) / (d - c[1] - 0.6))
    thr = SEA0 + surge - drain * 0.2 * (COS2 - 0.42)
    depth = thr - ELEV
    land = depth < 0
    k = np.clip(depth / 0.12, 0, 1)[..., None]
    ocean = np.array([0.02, 0.09, 0.17], f32) * (1 - k) + np.array([0.004, 0.018, 0.06], f32) * k
    tex = np.where(land[..., None], LANDT, ocean).astype(f32)
    tilt = -20 + 35 * ease(t / d)
    draw_earth(img, W / 2, 960, 520, rot(tg) + 0.12 * t, SUNV, tex=tex, tilt=tilt, clouds=1 - ease((t - c[1]) / 2) * 0.85)
    return img


def sc_day(t, d, c, tg):
    img = sky(tg, 0.5)
    sv = np.array([-1.0, 0.12, 0.25]); sv /= np.linalg.norm(sv)
    draw_sun(img, -260, 620, 520, tg, 0.9)
    heat = ease((t - c[2]) / 1.2); cold = ease((t - c[3]) / 1.2)
    draw_earth(img, 640, 1080, 400, rot(tg), sv, ice=0.0, ambient=0.05 + 0.15 * cold)
    x0, x1, y0, y1 = region(640, 1080, 400, 1.0)
    xs = (XX[y0:y1, x0:x1] - 640) / 400; ys = (YY[y0:y1, x0:x1] - 1080) / 400
    inside = xs * xs + ys * ys < 1
    side = sm((-xs + 0.1) / 0.4)
    tint = np.array([1.0, 0.35, 0.05], f32) * (side * heat * 0.32)[..., None] + np.array([0.3, 0.55, 1.0], f32) * ((1 - side) * cold * 0.35)[..., None]
    img[y0:y1, x0:x1] += tint * inside[..., None]
    return img


def sc_relax(t, d, c, tg):
    img = sky(tg, 0.75)
    draw_earth(img, W / 2, 1000, 430, rot(tg), SUNV)
    speed_arcs(img, W / 2, 1000, 430, tg * 0.3, 0.35 * ease((t - 0.6) / 1.5))
    return img


def sc_outro(t, d, c, tg):
    img = sky(tg, 1.0, zoom=1 + 0.04 * t)
    draw_earth(img, W / 2, 1000, 300 - 40 * t, rot(tg), SUNV)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(spin=sc_spin, stop=sc_stop, wind=sc_wind, ocean=sc_ocean, day=sc_day, relax=sc_relax, outro=sc_outro)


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


HL = {"THOUSAND", "MILES", "STOPS?", "STOPS", "DON'T", "EAST", "SOUND", "ATMOSPHERE", "HURRICANE", "OCEANS", "POLES",
      "CONTINENT", "EQUATOR", "YEAR", "SCORCHING", "FROZEN", "NIGHT", "RELAX", "MILLISECONDS", "SURVIVE", "FOLLOW", "SUN", "EARTH"}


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
                colr = (255, 196, 40) if w_.strip("?!.") in HL or w_.strip("?!") in HL else (255, 255, 255)
                dr.text((x, H * 0.7), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, size // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=8):
        dr.text((W / 2, y), s, font=font(sz), anchor="mm", fill=col, stroke_width=sw, stroke_fill=(0, 0, 0))
    sp = SC["spin"]
    if tg < ST:
        big("WHAT IF EARTH", 190, 74); big("STOPPED SPINNING?", 275, 74)
        if tg > sp["cl"][1]:
            mph = 1037 * ease((tg - sp["cl"][1]) / 1.2)
            big(f"{mph:,.0f} MPH", 400, 96, (90, 220, 255))
    elif tg < SC["wind"]["start"]:
        big("EARTH: 0 MPH", 200, 70, (255, 90, 80))
        if tg > SC["stop"]["cl"][1]:
            big("YOU: 1,037 MPH", 300, 84, (255, 196, 40))
        if tg > SC["stop"]["cl"][4] + 0.3:
            big("FASTER THAN SOUND", 395, 56)
    oc = SC["ocean"]
    if oc["cl"][2] <= tg < oc["end"]:
        big("2 POLAR OCEANS", 200, 66, (90, 200, 255)); big("1 EQUATORIAL SUPERCONTINENT", 280, 50, (255, 210, 120))
    dy = SC["day"]
    if dy["cl"][1] <= tg < dy["end"]:
        big("1 DAY = 1 YEAR", 210, 100, (255, 196, 40))
    rl = SC["relax"]
    if rl["cl"][2] <= tg < rl["end"]:
        big("+0.002 SECONDS", 210, 90, (120, 255, 160)); big("PER CENTURY", 300, 56)
    ou = SC["outro"]
    if tg > ou["start"] + 1.0:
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

