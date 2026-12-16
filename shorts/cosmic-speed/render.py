"""'How fast are you moving?' Short: 1080x1920 at 60 fps, rendered in resumable segments.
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

def make_galaxy(S=1400, n=260000, seed=12):
    """Face-on barred spiral: stars along logarithmic arms, a warm bulge, dust lanes. Returns S x S x 3 float."""
    r_ = np.random.default_rng(seed)
    img = np.zeros((S, S, 3), f32); c = S / 2
    rr = r_.exponential(0.40, n * 2); rr = rr[(rr > 0.02) & (rr < 0.97)][:n]; n = len(rr)
    arm = r_.integers(0, 4, n); main = arm < 2
    pitch = math.radians(13)
    th = arm * (math.pi / 2) + np.log(rr / 0.08) / math.tan(pitch) + r_.normal(0, 0.22 + 0.25 * (~main), n)
    field = r_.random(n) < 0.35
    th = np.where(field, r_.random(n) * TAU, th)
    x = c + rr * np.cos(th) * c * 0.95; y = c + rr * np.sin(th) * c * 0.95
    b = r_.random(n) ** 3 * 1.6 + 0.15
    young = (~field) & (r_.random(n) < 0.5)
    col = np.where(young[:, None], [0.65, 0.78, 1.0], [1.0, 0.88, 0.72])
    xi, yi = x.astype(int).clip(0, S - 1), y.astype(int).clip(0, S - 1)
    np.add.at(img, (yi, xi), (col * b[:, None]).astype(f32))
    glow = cv2.GaussianBlur(img, (0, 0), 6) * 6 + cv2.GaussianBlur(img, (0, 0), 2) * 2
    yy, xx = np.mgrid[0:S, 0:S].astype(f32)
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / c
    ang = np.arctan2(yy - c, xx - c)
    bulge = np.exp(-(d / 0.11) ** 2) * 1.0 + np.exp(-(d / 0.3) ** 2) * 0.15
    bar = np.exp(-((((xx - c) * math.cos(0.5) + (yy - c) * math.sin(0.5)) / (c * 0.22)) ** 2 + (((-(xx - c) * math.sin(0.5) + (yy - c) * math.cos(0.5)) / (c * 0.06)) ** 2))) * 0.35
    out = img * 0.6 + glow + (bulge + bar)[..., None] * np.array([1.0, 0.82, 0.55], f32)
    # dust lanes: trailing just inside each main arm
    lane = np.zeros((S, S), f32)
    for k in range(2):
        ph = (ang - k * math.pi - np.log(np.maximum(d, 0.02) / 0.08) / math.tan(pitch) + 0.35) % TAU
        lane += np.exp(-(np.minimum(ph, TAU - ph) / 0.18) ** 2)
    dust = assets.fbm(S, S, 20, 20, 5, 0.6, seed=seed + 1)
    lane = lane * (dust > 0.45) * np.clip((d - 0.12) * 5, 0, 1) * np.clip((1 - d) * 3, 0, 1)
    out *= (1 - 0.65 * np.clip(lane, 0, 1))[..., None]
    out *= np.clip((1.0 - d) * 4, 0, 1)[..., None]
    out /= np.percentile(out, 99.7)
    lum = out.mean(-1, keepdims=True); out = np.clip(lum + (out - lum) * 1.9, 0, None)
    out += cv2.GaussianBlur(img, (0, 0), 14)[..., [0, 1, 2]] * np.array([0.0, 0.15, 0.55], f32) * 3 / np.percentile(img, 99.9)
    return (np.clip(out, 0, 3) * 0.9).astype(f32)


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
    A["gal"] = make_galaxy()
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



# ------------------------------------------------------------------ helpers
GAL = A["gal"]
GAL_S = cv2.resize(GAL, (360, 360), interpolation=cv2.INTER_AREA)


def paste_gal(img, cx, cy, size, rot, tilt=0.5, gain=1.0, tex=None, tint=(1, 1, 1)):
    """Additively draw the galaxy texture centred at (cx, cy), `size` px across, rotated, squashed by `tilt`."""
    tex = GAL if tex is None else tex
    S = tex.shape[0]
    half = size / 2 * 1.05
    x0, x1, y0, y1 = max(0, int(cx - half)), min(W, int(cx + half)), max(0, int(cy - half)), min(H, int(cy + half))
    if x1 <= x0 or y1 <= y0:
        return
    s = size / S
    c, si = math.cos(rot), math.sin(rot)
    Am = np.array([[s * c, -s * si], [s * si * tilt, s * c * tilt]])
    t = np.array([cx - x0, cy - y0]) - Am @ np.array([S / 2, S / 2])
    M = np.hstack([Am, t[:, None]]).astype(f32)
    out = cv2.warpAffine(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    img[y0:y1, x0:x1] += out * gain * np.array(tint, f32)


def gal_point(cx, cy, size, rot, tilt, r, ang):
    """Screen position of a point at radius r (0..1) and angle ang in the galaxy disk."""
    px, py = r * math.cos(ang) * size / 2 * 0.95, r * math.sin(ang) * size / 2 * 0.95
    c, si = math.cos(rot), math.sin(rot)
    return cx + c * px - si * py, cy + (si * px + c * py) * tilt


def speed_arcs(img, cx, cy, R, tg, strength):
    if strength <= 0:
        return
    for k in range(22):
        r_ = R * (1.06 + 0.012 * k)
        a0 = (tg * (220 + 9 * k) + k * 47) % 360
        L = 30 + 25 * (k % 4)
        cv2.ellipse(img, (int(cx), int(cy)), (int(r_), int(r_ * 0.98)), 0, a0, a0 + L, (0.35 * strength, 0.75 * strength, 1.4 * strength), 3, cv2.LINE_AA)


_wr = np.random.default_rng(5)
WARP = _wr.random((420, 3))


def warp_streaks(img, t, speed, strength, cx=W / 2, cy=H / 2, col=(0.7, 0.8, 1.0)):
    if strength <= 0:
        return
    lay = np.zeros_like(img)
    for (a, ph, s) in WARP:
        ang = a * TAU
        r = 30 * math.exp(((ph + t * speed * (0.6 + s)) % 1) * 3.8)
        L = r * (0.08 + 0.5 * strength)
        b = (0.3 + 0.7 * s) * min(1, r / 250) * strength
        cv2.line(lay, (int(cx + math.cos(ang) * r), int(cy + math.sin(ang) * r)), (int(cx + math.cos(ang) * (r + L)), int(cy + math.sin(ang) * (r + L))),
                 (col[0] * b, col[1] * b, col[2] * b), 2, cv2.LINE_AA)
    img += lay


def pin(img, x, y, t, a=1.0):
    if a <= 0:
        return
    cv2.circle(img, (int(x), int(y)), 9, (3.0 * a, 0.5 * a, 0.35 * a), -1, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(y)), int(20 + 8 * math.sin(t * 7)), (1.8 * a, 0.3 * a, 0.2 * a), 3, cv2.LINE_AA)


# ------------------------------------------------------------------ scenes
SUNV = np.array([-0.62, 0.3, 0.72]); SUNV /= np.linalg.norm(SUNV)
PIN = (395, 905)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1 + 0.02 * t)
    fast = ease((t - c[1]) / 1.5)
    warp_streaks(img, t, 0.6 + 1.2 * fast, 0.35 * fast, W / 2, 1000)
    draw_earth(img, W / 2, 1000, 380, 1.2 + 0.03 * t, SUNV)
    pin(img, PIN[0], PIN[1], t, ease((t - 0.4) / 0.3))
    return img


def sc_spin(t, d, c, tg):
    img = sky(tg, 0.7)
    R = 460
    draw_earth(img, W / 2, 960, R, 1.3 + 0.9 * t, SUNV)
    speed_arcs(img, W / 2, 960, R, tg, 0.9 + 0.4 * ease((t - c[1]) / 0.6))
    return img


SUNC = (540, 860); OA, OB = 430, 190


def sc_orbit(t, d, c, tg):
    img = sky(tg, 0.6, zoom=1 + 0.02 * t)
    cv2.ellipse(img, SUNC, (OA, OB), 0, 0, 360, (0.25, 0.3, 0.45), 2, cv2.LINE_AA)
    ang0 = 1.9 + 0.55 * t
    lay = np.zeros_like(img)
    for i in range(60):
        a1 = ang0 - i * 0.02; a2 = ang0 - (i + 1) * 0.02
        b = (1 - i / 60) ** 1.5 * 1.4
        cv2.line(lay, (int(SUNC[0] + OA * math.cos(a1)), int(SUNC[1] + OB * math.sin(a1))), (int(SUNC[0] + OA * math.cos(a2)), int(SUNC[1] + OB * math.sin(a2))), (0.35 * b, 0.65 * b, 1.4 * b), 6, cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), 3) + lay * 0.5
    ex, ey = SUNC[0] + OA * math.cos(ang0), SUNC[1] + OB * math.sin(ang0)
    front = math.sin(ang0) > 0
    sv = np.array([SUNC[0] - ex, -(SUNC[1] - ey), 60.0]); sv /= np.linalg.norm(sv)
    if not front:
        draw_earth(img, ex, ey, 38, 2.0 + t, sv, lights=0.3)
    draw_sun(img, SUNC[0], SUNC[1], 135, tg, 1.0)
    if front:
        draw_earth(img, ex, ey, 46, 2.0 + t, sv, lights=0.3)
    return img


GC = (540, 900); GSIZE = 1450; GTILT = 0.5
SUN_R, SUN_A = 0.55, 2.2


def sc_galaxy(t, d, c, tg):
    img = sky(tg, 0.45)
    z = 1 + 0.12 * ease(t / d)
    size = GSIZE * z
    rot = -0.35 - 0.05 * t
    paste_gal(img, GC[0], GC[1], size, rot, GTILT, 1.9)
    lay = np.zeros_like(img)
    for i in range(120):
        a = SUN_A - 0.18 * t - i * 0.025
        x1, y1 = gal_point(GC[0], GC[1], size, rot, GTILT, SUN_R, a)
        x2, y2 = gal_point(GC[0], GC[1], size, rot, GTILT, SUN_R, a - 0.025)
        b = (1 - i / 120) * 1.3
        cv2.line(lay, (int(x1), int(y1)), (int(x2), int(y2)), (1.3 * b, 1.0 * b, 0.4 * b), 3, cv2.LINE_AA)
    img += lay
    sx, sy = gal_point(GC[0], GC[1], size, rot, GTILT, SUN_R, SUN_A - 0.18 * t)
    pin(img, sx, sy, t)
    return img


_gr = np.random.default_rng(44)
FIELD = [(_gr.random() * 1.6 - 0.3, _gr.random() * 1.3 - 0.15, 60 + 170 * _gr.random() ** 2, _gr.random() * TAU, 0.25 + 0.75 * _gr.random(),
          tuple((np.array([1, 0.85, 0.7]) * (1 - k) + np.array([0.7, 0.8, 1.05]) * k) for k in [_gr.random()])) for _ in range(26)]


def sc_cosmic(t, d, c, tg):
    img = sky(tg, 0.35, drift=(-60, 80))
    for (u, v, sz, r0, tl, tint) in FIELD:
        par = sz / 230
        x = (u - 0.25 * t * par) % 1.6 - 0.3; y = (v + 0.35 * t * par) % 1.3 - 0.15
        paste_gal(img, x * W, y * H, sz, r0, tl, 1.5, GAL_S, tint)
    warp_streaks(img, t, 0.5, 0.3 + 0.3 * ease((t - c[2]) / 1), W * 0.8, H * 0.2, (0.9, 0.85, 1.0))
    mw = ease(t / 1.2)
    size = 520 - 160 * mw
    paste_gal(img, 540, 900, size, -0.4 - 0.1 * t, 0.55, 2.2)
    pin(img, *gal_point(540, 900, size, -0.4 - 0.1 * t, 0.55, SUN_R, SUN_A), t, 1 - ease((t - 1.5) / 0.6))
    return img


def sc_warp(t, d, c, tg):
    img = sky(tg, 0.4)
    k = ease(t / 1.2)
    warp_streaks(img, t, 1.4 + 1.6 * k, 0.6 + 0.8 * k, W / 2, 900)
    glow = np.exp(-((XX - W / 2) ** 2 + (YY - 900) ** 2) / (2 * 140 ** 2))
    img += glow[..., None] * np.array([0.5, 0.65, 1.3], f32) * (0.6 + 0.3 * math.sin(t * 5))
    return img + 4.0 * math.exp(-t / 0.12)


def sc_outro(t, d, c, tg):
    img = sky(tg, 0.6, zoom=1 + 0.03 * t)
    paste_gal(img, 540, 900, 1150 - 90 * t, -0.2 - 0.08 * t, 0.62, 1.9)
    return img * (1 - ease((t - (d - 0.5)) / 0.5))


RENDER = dict(hook=sc_hook, spin=sc_spin, orbit=sc_orbit, galaxy=sc_galaxy, cosmic=sc_cosmic, warp=sc_warp, outro=sc_outro)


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

HL = {"STILL", "MILLION", "SPINS", "THOUSAND", "SUN", "SIXTY-SEVEN", "MILKY", "WAY", "HALF", "LAP", "HUNDRED", "UNIVERSE",
      "HURTLING", "TEN", "MILES", "FOLLOW", "GOING?", "YEARS", "THIRTY", "ONE", "POINT", "THREE", "EARTH"}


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

    def mph(v, y=200, col=(90, 220, 255), label=None):
        big(f"{v:,.0f} MPH", y, 104, col, 10)
        if label:
            big(label, y + 90, 48, (255, 255, 255), 6)
    hk, sp, ob, gx, co, wp, ou = (SC[n] for n in ("hook", "spin", "orbit", "galaxy", "cosmic", "warp", "outro"))
    if tg < sp["start"]:
        big("HOW FAST ARE YOU", 170, 76); big("REALLY MOVING?", 260, 96, (255, 196, 40))
        if tg > 0.4:
            big("YOU", PIN[1], 44, (255, 90, 70), 6, x=PIN[0] + 36, anchor="lm")
        if tg > hk["cl"][1]:
            v = 1_300_000 * ease((tg - hk["cl"][1]) / 1.8) ** 2
            mph(v, 400, (255, 120, 80))
        else:
            mph(0, 400, (255, 255, 255))
    elif tg < ob["start"]:
        mph(1000 * ease((tg - sp["start"]) / 1.0), label="EARTH'S SPIN")
    elif tg < gx["start"]:
        mph(67000 * ease((tg - ob["start"]) / 1.2), label="ORBIT AROUND THE SUN")
    elif tg < co["start"]:
        mph(500000 * ease((tg - gx["start"]) / 1.4), label="ORBIT AROUND THE GALAXY")
        if tg > gx["cl"][3]:
            big("1 LAP = 230,000,000 YEARS", 420, 50, (255, 196, 40), 7)
    elif tg < wp["start"]:
        mph(1_300_000 * ease((tg - co["start"]) / 1.4), label="THROUGH THE UNIVERSE", col=(255, 120, 80))
    elif tg < ou["start"]:
        big("SINCE THIS VIDEO STARTED", 190, 54)
        big(f"{361 * tg:,.0f} MILES", 300, 116, (255, 196, 40), 11)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] not in ("warp",):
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

