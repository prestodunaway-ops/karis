"""'Neptune' Short: 1440x2560 at 60 fps, rendered in resumable segments.
Shares the ray-cast planet engine with the Saturn/Mars/Moon Shorts: Neptune with differential cloud rotation,
a Great Dark Spot and faint rings, diamond rain, retrograde Triton and a full 165-year orbit.
usage: python3 render.py BUILD [--stills t1,t2] [--workers N] [--one]"""
import sys, os, math, json, time, argparse, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "black-hole-fall"))
import assets  # procedural noise + starfield from the black-hole Short

W, H, FPS = 1440, 2560, 60
S = W / 1080  # layout is written in 1080-wide units and scaled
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


def lerp(a, b, k):
    return a + (b - a) * k


fbm = assets.fbm


# ------------------------------------------------------------------ textures
PC = 0.45


def make_neptune(h=2048, w=4096):
    """Deep azure bands, a Great Dark Spot with its white companion clouds, and bright cirrus streaks."""
    rng = np.random.default_rng(81)
    lat = (0.5 - (np.arange(h) + 0.5) / h)
    p1 = cv2.resize(rng.random((1, 50)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    p2 = cv2.resize(rng.random((1, 220)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    n1 = fbm(h, w, 12, 6, 6, 0.55, seed=82, wrap_x=True); n2 = fbm(h, w, 48, 24, 4, 0.5, seed=83, wrap_x=True)
    yy = np.clip(np.arange(h)[:, None] + (n1 - 0.5) * 30 + (n2 - 0.5) * 8, 0, h - 1).astype(f32)
    prof = np.repeat((p1 * 0.7 + p2 * 0.3)[:, None], w, 1).astype(f32)
    p = cv2.remap(prof, np.tile(np.arange(w, dtype=f32), (h, 1)), yy, cv2.INTER_LINEAR)
    deep = np.array([0.06, 0.16, 0.55], f32); mid = np.array([0.16, 0.36, 0.86], f32); pale = np.array([0.42, 0.62, 0.96], f32)
    col = deep * (1 - p[..., None]) + mid * p[..., None]
    col = col * (1 - sm((p - 0.7) / 0.25)[..., None] * 0.5) + pale * sm((p - 0.7) / 0.25)[..., None] * 0.5
    pol = sm((np.abs(lat) * 180 - 55) / 25)[:, None, None]
    col = col * (1 - pol * 0.4) + np.array([0.1, 0.22, 0.6], f32) * pol * 0.4
    # Great Dark Spot
    gx, gy = w * 0.35, h * (0.5 + 20 / 180)
    Y, X = np.mgrid[0:h, 0:w].astype(f32)
    dsp = ((X - gx) / 150) ** 2 + ((Y - gy) / 60) ** 2
    k = sm((1.2 - dsp - (n2 - 0.5) * 0.6) / 0.4)[..., None]
    col = col * (1 - k * 0.75) + np.array([0.02, 0.05, 0.22], f32) * k * 0.75
    comp = np.exp(-(((X - gx - 40) / 110) ** 2 + ((Y - gy + 70) / 14) ** 2))
    # white cirrus streaks
    streak = fbm(h, w, 6, 90, 5, 0.6, seed=84, wrap_x=True)
    cir = np.clip((streak - 0.71) * 6, 0, 1) ** 1.5 * (0.4 + 0.6 * sm((np.abs(lat)[:, None] * 180 - 10) / 15))
    cir = np.maximum(cir, comp * 0.9)
    col = col * (1 - cir[..., None] * 0.7) + np.array([0.92, 0.95, 1.0], f32) * cir[..., None] * 0.7
    return np.clip(col * (0.92 + 0.16 * n2[..., None]), 0, 1.2).astype(f32)


def make_triton(h=1024, w=2048):
    base = fbm(h, w, 8, 4, 7, 0.55, seed=85, wrap_x=True)
    cant = fbm(h, w, 40, 20, 4, 0.6, seed=86, wrap_x=True)
    lat = (90 - (np.arange(h) + 0.5) / h * 180)[:, None]
    cap = sm((-lat - 10 + (base - 0.5) * 40) / 8)[..., None]
    col = np.array([0.72, 0.62, 0.58], f32) * (0.75 + 0.35 * base[..., None]) * (0.85 + 0.25 * cant[..., None])
    col = col * (1 - cap) + np.array([0.95, 0.85, 0.8], f32) * cap
    return col.astype(f32)


def make_ring(n=8192):
    """Neptune's faint, narrow rings (stylised radii)."""
    r = np.linspace(1.20, 2.33, n)
    op = 0.02 * sm((r - 1.6) / 0.2) * sm((2.2 - r) / 0.2)
    for rr, w_, a in [(1.69, 0.01, 0.22), (2.12, 0.005, 0.15), (2.3, 0.006, 0.3)]:
        op = op + a * np.exp(-((r - rr) / w_) ** 2)
    c = np.tile(np.array([0.7, 0.66, 0.62]), (n, 1))
    return np.clip(op, 0, 0.9).astype(f32), c.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=91), "nep": make_neptune(), "triton": make_triton()}
    A["rop"], A["rcol"] = make_ring()
    A["flow"] = fbm(1024, 1024, 5, 5, 7, 0.58, seed=92, wrap_x=True)
    w_ = (np.sin(np.pi * (np.arange(1024) + 0.5) / 1024) ** 2).astype(f32)[:, None]
    A["flow"] = A["flow"] * w_ + np.roll(A["flow"], 512, 0) * (1 - w_)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.62, 0.36, 0.70]); SUN /= np.linalg.norm(SUN)
R0, R1 = 1.20, 2.33


def sky(tg, gain=1.0, drift=(6, -10), zoom=1.0):
    s = A["sky"]; sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * S * tg; oy = (sh - H) / 2 + drift[1] * S * tg
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def box(cx, cy, rx, ry):
    x0, x1 = max(0, int(cx - rx)), min(W, int(cx + rx) + 1); y0, y1 = max(0, int(cy - ry)), min(H, int(cy + ry) + 1)
    return x0, x1, y0, y1


def ring_lookup(r):
    idx = ((r - R0) / (R1 - R0) * (len(A["rop"]) - 1)).astype(f32)
    ok = (idx >= 0) & (idx <= len(A["rop"]) - 1)
    ii = np.clip(idx, 0, len(A["rop"]) - 1).astype(np.int32)
    return np.where(ok, A["rop"][ii], 0), A["rcol"][ii]


def axes(inc, roll):
    n = np.array([0.0, math.cos(inc), math.sin(inc)])
    cr, sr = math.cos(roll), math.sin(roll)
    n = np.array([n[0] * cr - n[1] * sr, n[0] * sr + n[1] * cr, n[2]])
    e1 = np.array([cr, sr, 0.0]); e1 -= n * (e1 @ n); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return n, e1, e2


def draw_saturn(img, cx, cy, R, inc, roll, rot, sun=SUN, ring=1.0, fade_r=0.0, planet_gain=1.0, tex="sat", halo_k=1.0, diff=0.0):
    """Ray-cast Saturn + rings into img (in place). inc: ring opening angle toward the viewer (rad)."""
    n, e1, e2 = axes(inc, roll)
    ext = R1 * R + 3
    x0, x1, y0, y1 = box(cx, cy, ext, ext)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    out = img[y0:y1, x0:x1]
    d2 = x * x + y * y; inside = d2 < 1; z = np.sqrt(np.clip(1 - d2, 0, 1))
    # ---- planet
    if inside.any():
        qn = x * n[0] + y * n[1] + z * n[2]
        q1 = x * e1[0] + y * e1[1] + z * e1[2]; q2 = x * e2[0] + y * e2[1] + z * e2[2]
        lat = np.arcsin(np.clip(qn, -1, 1)); lon = np.arctan2(q2, q1) + rot + diff * (1 - qn * qn)
        th, tw = A[tex].shape[:2]
        mx = ((lon / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
        col = cv2.remap(A[tex], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        colat = np.pi / 2 - lat
        if tex == "sat" and (colat < PC).any():
            pn = A["pole"].shape[0]
            pu = ((colat / PC * np.cos(lon) * 0.5 + 0.5) * pn).astype(f32); pv = ((colat / PC * np.sin(lon) * 0.5 + 0.5) * pn).astype(f32)
            pc = cv2.remap(A["pole"], pu, pv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            k = sm((PC * 0.92 - colat) / (PC * 0.25))[..., None]
            col = col * (1 - k) + pc * k
        ndl = x * sun[0] + y * sun[1] + z * sun[2]
        lit = np.clip(ndl, 0, 1) ** 0.65
        if ring > 0:  # ring shadow on the planet
            sn = sun @ n
            if abs(sn) > 1e-3:
                t = -qn / sn
                hx, hy, hz = x + t * sun[0], y + t * sun[1], z + t * sun[2]
                op, _ = ring_lookup(np.sqrt(hx * hx + hy * hy + hz * hz))
                if fade_r > 0:
                    op = op * sm((np.sqrt(hx * hx + hy * hy + hz * hz) - fade_r) / 0.08)
                lit = lit * (1 - np.where(t > 0, op * ring * 0.9, 0))
        # ring-shine on the night side
        amb = 0.035 * ring * (0.5 + 0.5 * np.clip(-qn * np.sign(sun @ n), 0, 1))
        limb = 0.55 + 0.45 * z ** 0.35
        surf = col ** 1.45 * (lit * 1.05 * limb + amb)[..., None] * planet_gain
        surf += ((1 - z) ** 3 * sm((ndl + 0.15) / 0.4))[..., None] * np.array([0.6, 0.5, 0.32], f32) * 0.5
        out[:] = np.where(inside[..., None], surf, out)
    d = np.sqrt(d2)
    nl = (x * sun[0] + y * sun[1]) / np.maximum(d, 1e-3)
    halo = np.exp(-np.maximum(d - 1, 0) / 0.01) * sm((nl + 0.3) / 0.6) * (~inside)
    out += halo[..., None] * np.array([0.8, 0.62, 0.38], f32) * 0.5 * halo_k
    if ring <= 0:
        return
    # ---- rings
    if abs(n[2]) > 0.004:
        zr = -(x * n[0] + y * n[1]) / n[2]
        r = np.sqrt(d2 + zr * zr)
        op, rc = ring_lookup(r)
        if fade_r > 0:
            op = op * sm((r - fade_r) / 0.08)
        vis = (~inside) | (zr > z)
        ps = x * sun[0] + y * sun[1] + zr * sun[2]
        dp = np.sqrt(np.maximum(r * r - ps * ps, 0))
        shadow = np.where(ps < 0, sm((dp - 0.985) / 0.03), 1.0)
        sn = abs(sun @ n)
        bright = (0.1 + 1.15 * sn ** 0.5) * (0.15 + 0.85 * shadow)
        a = (op * vis * ring * min(1.0, abs(n[2]) * 60 + 0.25))[..., None]
        out[:] = out * (1 - a) + rc * bright[..., None] * a
    if abs(n[2]) < 0.06:  # edge-on: the rings collapse to a hairline
        ns = np.array([n[0], n[1]]); ns /= np.linalg.norm(ns)
        dist = np.abs(x * ns[0] + y * ns[1]) * R
        along = np.abs(-x * ns[1] + y * ns[0])
        op, rc = ring_lookup(np.maximum(along, R0 + 0.35))
        op = np.where(along < R0 + 0.35, 0.95, op)
        e = 1 - abs(n[2]) / 0.06
        a = (np.exp(-(dist / (1.3 * S)) ** 2) * np.clip(op * 1.6, 0, 1) * e * ring * (along < R1))[..., None]
        out[:] = out * (1 - a) + rc * 2.2 * a
        out += (np.exp(-(dist / (7 * S)) ** 2) * np.clip(op, 0, 1) * e * ring * (along < R1) * 0.25)[..., None] * np.array([1.0, 0.85, 0.6], f32)


def draw_earth(img, cx, cy, R, rot, sun=SUN):
    x0, x1, y0, y1 = box(cx, cy, R * 1.1, R * 1.1)
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d2 = x * x + y * y; inside = d2 < 1; z = np.sqrt(np.clip(1 - d2, 0, 1))
    lat = np.arcsin(np.clip(-y, -1, 1)); lon = np.arctan2(x, z)
    th, tw = A["ecol"].shape[:2]
    mx = (((lon + rot) / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(A["ecol"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    cl = cv2.remap(A["ecloud"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ndl = x * sun[0] - y * sun[1] + z * sun[2]
    lit = np.clip(ndl, 0, 1) ** 0.8 + 0.05
    surf = col * 1.6 * lit[..., None]
    surf = surf * (1 - cl[..., None]) + (lit * cl)[..., None] * np.array([0.95, 0.97, 1.0], f32)
    surf += ((1 - z) ** 2.2 * sm((ndl + 0.25) / 0.5))[..., None] * np.array([0.25, 0.55, 1.4], f32)
    out = img[y0:y1, x0:x1]
    out[:] = np.where(inside[..., None], surf, out)
    d = np.sqrt(d2)
    out += (np.exp(-np.maximum(d - 1, 0) / 0.03) * (~inside) * 0.6)[..., None] * np.array([0.3, 0.6, 1.4], f32)


def glow(img, x, y, r, col, amp):
    x0, x1, y0, y1 = box(x, y, r * 4, r * 4)
    if x1 <= x0 or y1 <= y0 or amp <= 0:
        return
    d2 = ((XX[y0:y1, x0:x1] - x) ** 2 + (YY[y0:y1, x0:x1] - y) ** 2) / (r * r)
    img[y0:y1, x0:x1] += (np.exp(-d2) * amp)[..., None] * np.array(col, f32)


# ------------------------------------------------------------------ scenes
def neptune(img, cx, cy, R, rot, inc=math.radians(12), roll=math.radians(-8), sun=SUN, ring=0.0, diff=0.0, gain=1.0):
    draw_saturn(img, cx, cy, R, inc, roll, rot, sun=sun, tex="nep", ring=ring, planet_gain=gain, halo_k=0.0, diff=diff)
    # thin blue atmosphere glow
    x0, x1, y0, y1 = box(cx, cy, R * 1.12, R * 1.12)
    d = np.sqrt((XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2) / R
    nl = ((XX[y0:y1, x0:x1] - cx) * sun[0] - (YY[y0:y1, x0:x1] - cy) * sun[1]) / (R * np.maximum(d, 1e-3))
    img[y0:y1, x0:x1] += (np.exp(-np.abs(d - 1) / 0.018) * sm((nl + 0.3) / 0.6) * 0.6 * gain)[..., None] * np.array([0.25, 0.5, 1.2], f32)


EQS = ["a = GM / r^2", "dL/dt = 0", "T^2 ~ a^3", "x = 36.15 AU ?", "Delta(Uranus) = 2'", "F = G m1 m2 / r^2", "r(t) = a(1-e^2)/(1+e cos v)"]


_SCR = None


def scribbles(img, tg, amt):
    global _SCR
    if _SCR is None:
        lay = np.zeros((H, W, 3), np.uint8)
        r = np.random.default_rng(3)
        for i, e in enumerate(EQS):
            x = int(r.uniform(0.04, 0.5) * W); y = int((0.17 + i * 0.11) * H + r.uniform(-30, 30) * S)
            cv2.putText(lay, e, (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.5 * S, (90, 128, 205), max(1, int(2 * S)), cv2.LINE_AA)
        _SCR = lay.astype(f32) / 255
    img += _SCR * amt


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.02 * t)
    scribbles(img, tg, 0.8 * (1 - ease((t - c[1]) / 0.8)))
    cx, cy = W / 2, H * 0.45
    lay = np.zeros_like(img)
    cv2.ellipse(lay, (int(W * 0.1), int(H * 0.98)), (int(W * 1.1), int(H * 0.62)), -8, 180, 330, (0.3, 0.45, 0.7), max(1, int(2 * S)), cv2.LINE_AA)
    rr = int(lerp(260, 300, ease(t / d)) * S)
    cv2.circle(lay, (int(cx), int(cy)), rr, (0.4, 0.9, 1.0), max(2, int(3 * S)), cv2.LINE_AA)
    for a in range(4):
        u, v = math.cos(a * math.pi / 2), math.sin(a * math.pi / 2)
        cv2.line(lay, (int(cx + u * rr * 0.75), int(cy + v * rr * 0.75)), (int(cx + u * rr * 1.25), int(cy + v * rr * 1.25)), (0.4, 0.9, 1.0), max(2, int(3 * S)), cv2.LINE_AA)
    img += lay * (1 - 0.6 * ease((t - c[1]) / 0.6))
    k = ease((t - c[1] + 0.3) / 0.8)
    if k > 0:
        tmp = img.copy()
        neptune(tmp, cx, cy, 200 * S * (1 + 0.1 * ease(t / d)), 0.4 + 0.1 * t)
        img = img * (1 - k) + tmp * k
    return img


def sc_wind(t, d, c, tg):
    img = sky(tg, 0.8)
    neptune(img, W / 2, H * 0.46, 470 * S, 0.8 + 0.35 * t, diff=0.5 * t)
    lay = np.zeros_like(img)
    r = np.random.default_rng(11)
    for i in range(60):
        y = r.uniform(0.15, 0.85) * H; L = r.uniform(80, 300) * S
        x = ((r.random() * W * 2 + t * (1400 + 800 * r.random()) * S) % (W * 2)) - W * 0.5
        b = 0.25 + 0.35 * r.random()
        cv2.line(lay, (int(x), int(y)), (int(x - L), int(y)), (0.6 * b, 0.8 * b, 1.0 * b), max(1, int(2 * S)), cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), 1.2 * S) * ease((t - 0.3) / 0.6)
    return img + 2.5 * math.exp(-t / 0.12)


def sc_dark(t, d, c, tg):
    img = sky(tg, 0.9)
    sun = np.array([-0.72, 0.2, -0.66]); sun /= np.linalg.norm(sun)
    sx, sy = W * 0.2, H * 0.27
    glow(img, sx, sy, 10 * S, (1.0, 0.95, 0.85), 6.0)
    glow(img, sx, sy, 60 * S, (0.6, 0.7, 1.0), 0.35)
    lay = np.zeros_like(img)
    for a in (0, 90):
        r_ = math.radians(a); L = 120 * S
        cv2.line(lay, (int(sx - math.cos(r_) * L), int(sy - math.sin(r_) * L)), (int(sx + math.cos(r_) * L), int(sy + math.sin(r_) * L)), (1.0, 0.95, 0.9), max(1, int(2 * S)), cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), 1.5 * S)
    neptune(img, W * 0.66, H * 0.7 + 40 * S * (1 - ease(t / d)), 760 * S, 1.6 + 0.05 * t, sun=sun, gain=1.0)
    return img


DIA = np.random.default_rng(13).random((70, 5))


def diamond(img, x, y, s, spin, b):
    w = abs(math.cos(spin)) * 0.8 + 0.2
    top = (x, y - s); bot = (x, y + s * 1.25); l = (x - s * w, y - s * 0.25); r_ = (x + s * w, y - s * 0.25); m = (x + s * w * 0.3 * math.sin(spin), y - s * 0.25)
    face = [((top, l, m), 1.0), ((top, m, r_), 0.75), ((l, m, bot), 0.55), ((m, r_, bot), 0.35)]
    for pts, sh in face:
        cv2.fillPoly(img, [np.array(pts, np.int32)], (0.55 * sh * b, 0.85 * sh * b, 1.1 * sh * b), cv2.LINE_AA)
    cv2.polylines(img, [np.array([top, l, bot, r_], np.int32)], True, (0.9 * b, 1.0 * b, 1.2 * b), 1, cv2.LINE_AA)


def sc_diamond(t, d, c, tg):
    g = (YY / H)[..., None]
    flow = cv2.remap(A["flow"], (XX / (2.5 * S)).astype(f32), ((YY / (2.5 * S) + t * 120) % 1024).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    img = (np.array([0.01, 0.025, 0.09], f32) * (1 - g) + np.array([0.03, 0.14, 0.32], f32) * g ** 1.5) * (0.5 + 0.9 * flow[..., None])
    img += (sm((g[..., 0] - 0.8) / 0.2) * 0.25)[..., None] * np.array([0.2, 0.5, 0.9], f32)
    rain = ease((t - c[2] + 0.4) / 0.8)
    form = ease((t - c[1]) / 1.0)
    lay = np.zeros_like(img)
    for i, (u, v, w_, sp, ph) in enumerate(DIA):
        if i / len(DIA) > 0.25 + 0.75 * max(form, rain):
            continue
        s = (12 + 50 * w_ ** 2) * S
        y = ((v * 1.2 + t * (0.05 + 0.25 * rain) * (0.5 + w_)) % 1.2 - 0.1) * H
        x = u * W + 30 * S * math.sin(t * 0.8 + ph * 6)
        diamond(lay, x, y, s, t * (1 + 2 * sp) + ph * 6, 1.0 + 0.6 * w_)
        tw = max(0.0, math.sin(t * 4 + ph * 20)) ** 20
        if tw > 0.05:
            glow(lay, x, y - s * 0.3, s * 0.5, (0.8, 0.9, 1.0), 2.5 * tw)
            L = s * 3
            cv2.line(lay, (int(x - L), int(y - s * 0.3)), (int(x + L), int(y - s * 0.3)), (1.2 * tw, 1.3 * tw, 1.5 * tw), 1, cv2.LINE_AA)
            cv2.line(lay, (int(x), int(y - s * 0.3 - L)), (int(x), int(y - s * 0.3 + L)), (1.2 * tw, 1.3 * tw, 1.5 * tw), 1, cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 6 * S) * 0.5
    return img + 2.5 * math.exp(-t / 0.12)


INC, ROLL = math.radians(16), math.radians(-10)
NA, E1, E2 = axes(INC, ROLL)


def triton_state(tg):
    tt = tg - SC["triton"]["start"]
    return 2.75 - 0.35 * ease((tt - 2.4) / 2.0), 2.4 + tt * 0.55


def arc_arrow(img, cx, cy, R, r, a0, a1, col, th):
    pts = []
    for a in np.linspace(a0, a1, 50):
        p = r * (math.cos(a) * E1 + math.sin(a) * E2)
        pts.append((cx + p[0] * R, cy - p[1] * R))
    pts = np.array(pts, np.float32)
    cv2.polylines(img, [pts.astype(np.int32)], False, col, th, cv2.LINE_AA)
    dx, dy = pts[-1] - pts[-3]; n = math.hypot(dx, dy) + 1e-6; dx, dy = dx / n, dy / n
    s = 22 * S; tip = pts[-1] + np.array([dx, dy]) * s
    tri = np.array([tip, pts[-1] + np.array([-dy, dx]) * s * 0.6, pts[-1] - np.array([-dy, dx]) * s * 0.6], np.int32)
    cv2.fillPoly(img, [tri], col, cv2.LINE_AA)


def sc_triton(t, d, c, tg):
    img = sky(tg, 0.85)
    cx, cy, R = W / 2, H * 0.47, 230 * S
    r, phi = triton_state(tg)
    p = r * (math.cos(phi) * E1 + math.sin(phi) * E2)
    tr = 46 * S

    def tri():
        draw_saturn(img, cx + p[0] * R, cy - p[1] * R, tr * (1 + 0.12 * p[2] / r), math.radians(10), 0, 0.5 + t * 0.2, tex="triton", ring=0, halo_k=0.0)
    if p[2] < 0:
        tri()
    neptune(img, cx, cy, R, 0.6 + 0.25 * t, inc=INC, roll=ROLL, ring=1.0)
    if p[2] >= 0:
        tri()
    lay = np.zeros_like(img)
    k1 = ease((t - c[1] + 0.2) / 0.5)
    if k1 > 0:
        arc_arrow(lay, cx, cy, R, 1.25, -2.2, -0.9, (0.4, 0.8, 1.2), max(2, int(5 * S)))
        arc_arrow(lay, cx, cy, R, r + 0.25, phi - 0.1, phi + 0.9, (1.3, 0.5, 0.35), max(2, int(5 * S)))
    k2 = ease((t - c[2]) / 0.6)
    if k2 > 0:
        pts = [cx + (r - 0.04 * j) * (math.cos(phi + 0.15 * j) * E1 + math.sin(phi + 0.15 * j) * E2)[0] * R for j in range(30)]
        ys = [cy - (r - 0.04 * j) * (math.cos(phi + 0.15 * j) * E1 + math.sin(phi + 0.15 * j) * E2)[1] * R for j in range(30)]
        zs = [(math.cos(phi + 0.15 * j) * E1 + math.sin(phi + 0.15 * j) * E2)[2] for j in range(30)]
        for j in range(29):
            if zs[j] < 0 and (pts[j] - cx) ** 2 + (ys[j] - cy) ** 2 < R * R:
                continue
            if j % 2 == 0:
                cv2.line(lay, (int(pts[j]), int(ys[j])), (int(pts[j + 1]), int(ys[j + 1])), (1.2, 0.6, 0.4), max(2, int(3 * S)), cv2.LINE_AA)
    img += lay * max(k1, 0.0)
    if k2 > 0 and k1 <= 0:
        img += lay
    return img + 2.5 * math.exp(-t / 0.12)


ORB = [(80, 0.5), (150, 0.4), (250, 0.35), (370, 0.3), (470, 1.0)]


def end_angle(tg):
    s = SC["end"]
    return ease((tg - s["start"] - 0.3) / (s["cl"][2] + 0.8 - s["start"] - 0.3))


def sc_end(t, d, c, tg):
    img = sky(tg, 0.7)
    cx, cy = W / 2, H * 0.44
    glow(img, cx, cy, 18 * S, (1.0, 0.85, 0.6), 5.0); glow(img, cx, cy, 70 * S, (1.0, 0.7, 0.4), 0.5)
    lay = np.zeros_like(img)
    for rr, b in ORB:
        cv2.ellipse(lay, (int(cx), int(cy)), (int(rr * S), int(rr * S * 0.5)), 0, 0, 360, (0.25 * b, 0.35 * b, 0.55 * b), max(1, int(2 * S)), cv2.LINE_AA)
    k = end_angle(tg)
    a0 = 200
    if k > 0:
        cv2.ellipse(lay, (int(cx), int(cy)), (int(470 * S), int(235 * S)), 0, a0, a0 + 360 * k, (0.4, 0.85, 1.3), max(3, int(6 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 6 * S) * 0.6
    a = math.radians(a0 + 360 * k)
    nx, ny = cx + math.cos(a) * 470 * S, cy + math.sin(a) * 235 * S
    nep_dir = np.array([cx - nx, -(cy - ny), 300 * S]); nep_dir /= np.linalg.norm(nep_dir)
    neptune(img, nx, ny, 30 * S, 0.5 + t, sun=nep_dir, gain=1.3)
    if k >= 1:
        glow(img, nx, ny, 80 * S, (0.4, 0.8, 1.3), 0.6 * math.exp(-(tg - (SC["end"]["cl"][2] + 0.8)) / 0.6))
    return img


RENDER = dict(hook=sc_hook, wind=sc_wind, dark=sc_dark, diamond=sc_diamond, triton=sc_triton, end=sc_end)


def scene_img(i, tg):
    s = SCENES[i]
    return RENDER[s["name"]](tg - s["start"], s["end"] - s["start"], [x - s["start"] for x in s["cl"]], tg)


# ------------------------------------------------------------------ text overlay
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
_f = {}


def font(sz):
    sz = int(sz * S)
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

HL = {"NEPTUNE", "MATH", "SAW", "WINDS", "TWO", "THOUSAND", "FASTEST", "NINE", "HUNDRED", "DIMMER", "DIAMONDS", "CARBON", "PRESSURE",
      "TRITON", "BACKWARDS", "FALLING", "ONE", "TRIP", "SUN"}


def overlay(fr, tg):
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    for t0, t1, words in CHUNKS:
        if t0 <= tg < t1:
            k = min(1, (tg - t0) / 0.08)
            size = 112 * (1.2 - 0.2 * k)
            tot = sum(dr.textlength(w_, font=font(size)) for w_ in words) + size * S * 0.28 * (len(words) - 1)
            if tot > W * 0.88:
                size = size * W * 0.88 / tot; tot = W * 0.88
            x = W / 2 - tot / 2
            for w_ in words:
                colr = (255, 196, 40) if w_.strip("?!.,") in HL or w_ in HL else (255, 255, 255)
                dr.text((x, H * 0.7), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, int(size * S) // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * S * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=8, x=W / 2, anchor="mm"):
        dr.text((x, y * S), s, font=font(sz), anchor=anchor, fill=col, stroke_width=int(sw * S), stroke_fill=(0, 0, 0))
    hk, wd, dk, dm, tr, en = (SC[n] for n in ("hook", "wind", "dark", "diamond", "triton", "end"))
    BLUE, GOLD, RED, ICE = (120, 190, 255), (255, 205, 120), (255, 120, 90), (200, 235, 255)
    if tg < wd["start"]:
        big("NEPTUNE", 190, 130, BLUE, 12)
        if tg > hk["cl"][0] + 0.6:
            big("FOUND WITH MATH", 300, 70, GOLD)
        if tg > hk["cl"][1] + 0.3:
            big("· 1846 ·", 380, 52, (255, 255, 255), 6)
    elif tg < dk["start"]:
        v = 2100 * ease((tg - wd["cl"][0] - 0.3) / 1.8)
        big(f"{v:,.0f} KM/H", 200, 130, ICE, 12)
        if tg > wd["cl"][1]:
            big("FASTEST IN THE SOLAR SYSTEM", 320, 52, GOLD, 7)
    elif tg < dm["start"]:
        if tg > dk["cl"][0] + 0.8:
            big("900× DIMMER", 200, 120, GOLD, 11)
        if tg > dk["cl"][1]:
            big("30× FARTHER FROM THE SUN", 310, 54, (255, 255, 255), 7)
    elif tg < tr["start"]:
        if tg > dm["cl"][1] and tg < dm["cl"][2]:
            big("CARBON → DIAMOND", 200, 90, ICE, 10)
        elif tg >= dm["cl"][2]:
            big("DIAMOND RAIN", 200, 120, ICE, 11)
        else:
            big("INSIDE NEPTUNE", 200, 90, BLUE, 10)
    elif tg < en["start"]:
        big("TRITON", 190, 120, (240, 205, 195), 11)
        if tr["cl"][1] <= tg < tr["cl"][2]:
            big("ORBITS BACKWARDS", 300, 70, RED)
        elif tg >= tr["cl"][2]:
            big("SLOWLY FALLING IN", 300, 70, RED)
    else:
        k = end_angle(tg)
        big(f"{1846 + 165 * k:.0f}", 200, 150, ICE, 12)
        if k >= 1:
            big("1 ORBIT = 165 YEARS", 320, 70, GOLD)
    return np.asarray(im)


# ------------------------------------------------------------------ post + render loop
GRAIN = np.random.default_rng(9).normal(0, 1, (6, H // 2, W // 2)).astype(f32)


def post(img, fi):
    img = np.maximum(img, 0)
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(small - 0.7, 0)
    img = img + cv2.resize(cv2.GaussianBlur(br, (0, 0), 3) * 0.5 + cv2.GaussianBlur(br, (0, 0), 14) * 0.7, (W, H))
    x = img * VIG * 1.05
    x = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1) ** (1 / 2.2) + cv2.resize(GRAIN[fi % 6], (W, H), interpolation=cv2.INTER_NEAREST)[..., None] * 0.008
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def frame(fi):
    tg = fi / FPS
    i = max(k for k, s in enumerate(SCENES) if s["start"] <= tg or k == 0)
    img = scene_img(i, tg)
    s = SCENES[i]
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("dark", "end"):
        a = (tg - s["start"]) / 0.2
        img = img * a + scene_img(i - 1, tg) * (1 - a)
    return overlay(post(img, fi), tg)


if __name__ == "__main__":
    if args.stills:
        os.makedirs(f"{B}/stills", exist_ok=True)
        for st in args.stills.split(","):
            t0 = time.time(); tg = float(st)
            cv2.imwrite(f"{B}/stills/{tg:06.2f}.jpg", cv2.cvtColor(frame(int(tg * FPS)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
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
                                   "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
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
