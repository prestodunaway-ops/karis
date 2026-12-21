"""'Mars' Short: 1440x2560 at 60 fps, rendered in resumable segments.
Mars is ray-cast per pixel (shared engine with the Saturn Short): albedo map with Tharsis, Olympus Mons and
Valles Marineris, a spreading global dust storm, Phobos spiralling in, breaking up and becoming a ring. usage: python3 render.py BUILD [--stills t1,t2] [--workers N] [--one]"""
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


def lonx(lon_e, w):
    return (lon_e + 180) / 360 * w


def laty(lat, h):
    return (90 - lat) / 180 * h


def make_mars(h=2048, w=4096):
    """Mars albedo map: ochre plains, dark Syrtis-like regions, craters, Tharsis volcanoes, Olympus Mons, Valles Marineris, polar caps.
    Returns (colour, canyon highlight mask)."""
    rng = np.random.default_rng(51)
    big = fbm(h, w, 3, 2, 8, 0.55, seed=52, wrap_x=True)
    mid = fbm(h, w, 10, 5, 6, 0.55, seed=53, wrap_x=True)
    fine = fbm(h, w, 60, 30, 4, 0.55, seed=54, wrap_x=True)
    lat = (90 - (np.arange(h) + 0.5) / h * 180)[:, None]
    dark = sm((big * 0.75 + mid * 0.25 - 0.47) / 0.1) * (0.55 + 0.45 * np.exp(-((lat + 15) / 30) ** 2))
    bright = np.array([0.82, 0.43, 0.2], f32); darkc = np.array([0.26, 0.14, 0.09], f32)
    col = bright * (1 - dark[..., None]) + darkc * dark[..., None]
    col *= (0.82 + 0.3 * fine[..., None] + 0.12 * (mid[..., None] - 0.5))
    # craters (mostly the southern highlands)
    lay = np.zeros((h, w), f32)
    for _ in range(900):
        la = rng.uniform(-75, 40) if rng.random() < 0.8 else rng.uniform(-60, 60)
        lo = rng.uniform(-180, 180); r = min(rng.pareto(2.2) * 4 + 3, 22)
        cx, cy = int(lonx(lo, w)), int(laty(la, h))
        rx = int(r / max(math.cos(math.radians(la)), 0.25)); ry = int(r)
        cv2.ellipse(lay, (cx, cy), (rx, ry), 0, 0, 360, -0.5, -1, cv2.LINE_AA)
        cv2.ellipse(lay, (cx, cy), (rx, ry), 0, 200, 340, 0.6, max(1, int(r * 0.25)), cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 1.2)
    col *= (1 + 0.25 * lay[..., None])
    # Tharsis volcanoes and Olympus Mons
    hl = np.zeros((h, w), f32)
    for lo, la, r, k in [(-134, 18.6, 52, 1.0), (-112.5, -9, 24, 0.7), (-104.4, 1.6, 22, 0.7), (-101, 12, 24, 0.7), (-121, 40, 30, 0.5)]:
        cx, cy = lonx(lo, w), laty(la, h)
        yy, xx = np.mgrid[int(cy - r * 2):int(cy + r * 2), int(cx - r * 2.4):int(cx + r * 2.4)]
        d = np.sqrt(((xx - cx) * math.cos(math.radians(la))) ** 2 + (yy - cy) ** 2) / r
        sh = np.clip(1 - d, 0, 1)
        g = (0.18 * sh - 0.35 * np.exp(-(d / 0.12) ** 2) - 0.3 * np.exp(-((d - 1.0) / 0.06) ** 2) * (k > 0.9)) * k
        col[yy, xx] *= (1 + g)[..., None]
        col[yy, xx] = col[yy, xx] * (1 - 0.35 * sh[..., None]) + np.array([0.72, 0.48, 0.32], f32) * 0.35 * sh[..., None]
    # Valles Marineris
    pts = []
    for lo in np.linspace(-110, -42, 120):
        la = -8 - 3 * math.sin((lo + 110) / 68 * math.pi) + 0.35 * math.sin(lo * 0.3)
        pts.append((lonx(lo, w), laty(la, h)))
    pts = np.array(pts, np.int32)
    can = np.zeros((h, w), f32)
    cv2.polylines(can, [pts], False, 1.0, 9, cv2.LINE_AA)
    cv2.polylines(can, [pts + np.array([0, 16])], False, 0.6, 5, cv2.LINE_AA)
    for j in range(0, 110, 18):
        a, b_ = pts[j], pts[j] + np.array([30, -14 + (j % 3) * 10])
        cv2.line(can, tuple(int(v) for v in a), tuple(int(v) for v in b_), 0.5, 3, cv2.LINE_AA)
    can = cv2.GaussianBlur(can, (0, 0), 1.5)
    edge = cv2.GaussianBlur(can, (0, 0), 5) - can
    col = col * (1 - 0.6 * can[..., None]) + np.clip(edge, 0, 1)[..., None] * np.array([0.9, 0.55, 0.3], f32) * 0.8
    hl = cv2.GaussianBlur(can, (0, 0), 4) * 1.5
    # polar caps
    capn = sm((lat - 79 + (mid - 0.5) * 10) / 2.5)[..., None]
    caps = sm((-lat - 82 + (mid - 0.5) * 8) / 2.5)[..., None]
    ice = np.array([0.95, 0.93, 0.9], f32) * (0.85 + 0.15 * fine[..., None])
    col = col * (1 - capn) + ice * capn
    col = col * (1 - caps) + ice * caps
    return np.clip(col, 0, 1.2).astype(f32), hl.astype(f32)


def make_ring(n=8192):
    """Future Martian ring from the shattered Phobos: dusty, grey-brown, patchy."""
    rng = np.random.default_rng(57)
    r = np.linspace(1.20, 2.33, n)
    f1 = cv2.resize(rng.random((1, 200)).astype(f32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]
    f2 = cv2.resize(rng.random((1, 1200)).astype(f32), (n, 1), interpolation=cv2.INTER_LINEAR)[0]
    prof = sm((r - 1.35) / 0.15) * sm((2.3 - r) / 0.2)
    op = np.clip(prof * (0.25 + 0.55 * f1 + 0.2 * f2) * 0.85, 0, 0.9)
    op[(r > 1.9) & (r < 1.93)] *= 0.1
    c = np.array([0.62, 0.52, 0.45])[None] * (0.8 + 0.35 * f1[:, None])
    return op.astype(f32), c.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=47)}
    A["mars"], A["mhl"] = make_mars()
    A["rop"], A["rcol"] = make_ring()
    A["bump"] = fbm(512, 512, 6, 6, 6, 0.55, seed=64, wrap_x=True)
    w_ = (np.sin(np.pi * (np.arange(512) + 0.5) / 512) ** 2).astype(f32)[:, None]
    A["bump"] = A["bump"] * w_ + np.roll(A["bump"], 256, 0) * (1 - w_)
    for k, sd, b_ in (("m1", 120, 6), ("m2", 121, 10)):
        m = fbm(512, 512, b_, b_, 6, 0.55, seed=sd, wrap_x=True)
        A[k] = m * w_ + np.roll(m, 256, 0) * (1 - w_)
    A["ridge"] = fbm(8, 1024, 8, 2, 6, 0.55, seed=122)[4]
    A["dust"] = fbm(1024, 2048, 8, 4, 6, 0.6, seed=58, wrap_x=True)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.62, 0.36, 0.70]); SUN /= np.linalg.norm(SUN)
R0, R1 = 1.20, 2.33
STORM0 = (math.radians(-30), math.radians(-40 + 180))  # storm origin (lat, texture lon)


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


def draw_saturn(img, cx, cy, R, inc, roll, rot, sun=SUN, ring=1.0, fade_r=0.0, planet_gain=1.0, tex="sat", cover=0.0, hl=0.0):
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
        lat = np.arcsin(np.clip(qn, -1, 1)); lon = np.arctan2(q2, q1) + rot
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
        if hl > 0:
            col = col + cv2.remap(A["mhl"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None] * hl * np.array([1.0, 0.55, 0.15], f32)
        if cover > 0:
            cd = np.sin(lat) * math.sin(STORM0[0]) + np.cos(lat) * math.cos(STORM0[0]) * np.cos(lon - STORM0[1])
            dd = np.arccos(np.clip(cd, -1, 1))
            dn = cv2.remap(A["dust"], (mx / 2).astype(f32), (my / 2).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            k = (sm((cover - dd + (dn - 0.5) * 0.6) / 0.3) * (0.75 + 0.25 * dn))[..., None]
            col = col * (1 - k * 0.9) + np.array([0.86, 0.6, 0.38], f32) * (0.8 + 0.4 * dn[..., None]) * k * 0.9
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
    out += halo[..., None] * np.array([0.8, 0.62, 0.38], f32) * 0.5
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


# ------------------------------------------------------------------ rocks (Phobos and its fragments)
_rng = np.random.default_rng(5)
NP = 700
PHARM = _rng.normal(0, 1, (NP, 6))
FRAG = _rng.random((80, 4))


def chunk(img, sx, sy, rad, seed, spin, sun, gain=1.0, col=(0.62, 0.68, 0.78), shine=1.5, lumpy=1.0):
    x0, x1, y0, y1 = box(sx, sy, rad * 1.5, rad * 1.5)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - sx) / rad; y = (YY[y0:y1, x0:x1] - sy) / rad
    th = np.arctan2(y, x) + spin
    h = PHARM[seed % NP] * lumpy
    re = 1 + 0.16 * h[0] * np.cos(2 * th + h[1]) + 0.1 * h[2] * np.cos(3 * th + h[3]) + 0.05 * h[4] * np.cos(5 * th + h[5])
    d = np.sqrt(x * x + y * y) / np.maximum(re, 0.4)
    if not (d < 1).any():
        return
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    bm = cv2.remap(A["bump"], ((x * 0.4 + 0.5 + seed * 0.13) * 512).astype(f32), ((y * 0.4 + 0.5 + seed * 0.07) * 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gy_, gx_ = np.gradient(bm)
    nx, ny, nz = x / np.maximum(re, 0.4) + gx_ * 60, -y / np.maximum(re, 0.4) - gy_ * 60, z + 0.05
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    ndl = (nx * sun[0] + ny * sun[1] + nz * sun[2]) / nn
    lit = np.clip(ndl, 0, 1)
    spec = np.clip((ny * sun[1] * 0.5 + nz * (sun[2] + 1) * 0.5) / nn, 0, 1) ** 40
    base = np.array(col, f32) * (0.55 + 0.8 * bm[..., None])
    surf = base * (lit ** 1.3 * 1.25 + 0.02)[..., None] + spec[..., None] * shine
    a = (sm((1 - d) * rad / 1.2) * gain)[..., None]
    out = img[y0:y1, x0:x1]
    out[:] = out * (1 - a) + surf * a


# ------------------------------------------------------------------ Mars ground at dusk (half resolution)
HW, HH = W // 2, H // 2
_hy, _hx = np.mgrid[0:HH, 0:HW].astype(f32)
RIDGE = A["ridge"]
SKYH = cv2.resize(A["sky"], (HW, HH))


def dusk(t, sunx, suny, hor, speed=0.25):
    yy = np.maximum(_hy - hor, 1.0)
    Z = 220.0 * S / yy
    X = (_hx - HW / 2) * Z / (260.0 * S)
    u = X * 200 + 256; v = Z * 130 + t * speed * 60
    w1 = cv2.remap(A["m1"], u.astype(f32), v.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    h = cv2.remap(A["m2"], (u * 2.1 + (w1 - 0.5) * 90).astype(f32), (v * 2.1).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) * 0.55 + w1 * 0.45
    gy, gx = np.gradient(h)
    k = 1.0 / np.maximum(Z, 0.3)
    shade = np.clip(0.5 + gy * 26 * k - gx * 6 * k, 0.05, 1.3)
    rock = np.array([0.10, 0.045, 0.025], f32) * (shade * (0.5 + 0.9 * h))[..., None]
    rim = np.clip(gy * 50 * k, 0, 1) * np.exp(-np.abs(_hx - sunx / 2) / (260 * S))
    rock += rim[..., None] * np.array([0.3, 0.4, 0.6], f32) * 0.35
    stones = sm((h - 0.72) / 0.03) * sm((Z - 0.4) / 0.5)
    rock = rock * (1 - stones[..., None] * 0.6)
    haze = np.array([0.15, 0.10, 0.09], f32)
    fog = np.clip(1 - Z / 14.0, 0, 1)[..., None] ** 2.0
    col = rock * fog + haze * (1 - fog)
    g = np.clip(_hy / hor, 0, 1)[..., None]
    skyc = np.array([0.01, 0.012, 0.025], f32) * (1 - g) + np.array([0.22, 0.13, 0.10], f32) * g ** 2.6
    skyc += SKYH * (1 - g) ** 2 * 0.35
    d = np.sqrt((_hx - sunx / 2) ** 2 + ((_hy - suny / 2) * 1.15) ** 2)
    blue = np.exp(-d / (150 * S)) * 0.9 + np.exp(-d / (45 * S)) * 1.2
    skyc += blue[..., None] * np.array([0.25, 0.48, 0.95], f32)
    skyc += (np.exp(-(d / (6.5 * S)) ** 4) * 6)[..., None] * np.array([0.85, 0.92, 1.0], f32)
    col = np.where((_hy < hor)[..., None], skyc, col)
    xs = np.arange(HW)
    mh = (10 + 46 * RIDGE[(xs * 2) % 1024] ** 1.6) * S
    top = hor - mh[None, :]
    mt = (_hy >= top) & (_hy < hor)
    hill = np.array([0.08, 0.05, 0.045], f32) + blue[..., None] * np.array([0.05, 0.08, 0.14], f32)
    col = np.where(mt[..., None], hill, col)
    return cv2.resize(col, (W, H), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ scenes
MROT = lambda lon_e: math.radians(lon_e + 180) + math.pi / 2  # rot that puts lon_e at the disc centre


def sc_hook(t, d, c, tg):
    sx, sy = W * 0.5, lerp(H * 0.36, H * 0.39, ease(t / d))
    return dusk(t, sx, sy, HH * 0.43)


KM = 34 * S


def olympus_y(xs, grow):
    x0, hw = W * 0.68, W * 0.72
    u = np.abs(xs - x0) / hw
    hgt = 21.9 * KM * np.clip(1 - u ** 1.5, 0, 1) ** 1.25 * sm((1.0 - u) / 0.06)
    hgt = cv2.GaussianBlur(hgt.astype(f32)[None], (0, 0), 6 * S)[0]
    return H * 0.66 - hgt * grow


def sc_volcano(t, d, c, tg):
    g = (YY / H)[..., None]
    img = (np.array([0.16, 0.08, 0.05], f32) * (1 - g) + np.array([0.78, 0.5, 0.32], f32) * g ** 1.6) * 0.9
    img += sky(tg, 0.25) * (1 - g) ** 3
    grow = ease((t - 0.1) / 1.6)
    xs = np.arange(W, dtype=f32)
    top = olympus_y(xs, grow)
    m = YY >= top[None, :]
    slope = cv2.GaussianBlur(np.gradient(top).astype(f32)[None], (0, 0), 40 * S)[0][None, :]
    tex = cv2.remap(A["m2"], (XX / (3 * S)).astype(f32), (YY / (3 * S)).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    shade = np.clip(0.8 + slope * 0.6, 0.3, 1.5) * (0.65 + 0.7 * tex)
    depth = np.clip((YY - top[None, :]) / (900 * S), 0, 1)
    mount = np.array([0.66, 0.33, 0.16], f32) * (shade * (1 - 0.45 * depth))[..., None]
    img = np.where(m[..., None], mount, img)
    gnd = YY >= H * 0.66
    img = np.where(gnd[..., None], np.array([0.30, 0.13, 0.06], f32) * (0.7 + 0.5 * tex[..., None]) * (1 - 0.4 * ((YY - H * 0.66) / (H * 0.34)))[..., None], img)
    e = ease((t - c[1] + 0.1) / 0.5)
    if e > 0:
        ex, eh, ew = W * 0.18, 8.85 * KM * e, 150 * S
        r = np.random.default_rng(7)
        xs_ = np.linspace(ex - ew, ex + ew, 25)
        ys_ = H * 0.66 - eh * (1 - np.abs(xs_ - ex) / ew) ** 1.1 * (1 + r.normal(0, 0.06, 25))
        ys_[0] = ys_[-1] = H * 0.66
        poly = np.stack([xs_, ys_], 1).astype(np.int32)
        lay = np.zeros((H, W), np.uint8); cv2.fillPoly(lay, [poly], 1, cv2.LINE_AA)
        mk = lay.astype(bool)
        snow = mk & (YY < H * 0.66 - eh * 0.55)
        rockc = np.array([0.24, 0.23, 0.24], f32) * np.clip(0.7 + (ex - XX) / (300 * S), 0.4, 1.4)[..., None]
        img = np.where(mk[..., None], rockc, img)
        img = np.where(snow[..., None], np.array([0.92, 0.94, 1.0], f32) * np.clip(0.8 + (ex - XX) / (400 * S), 0.5, 1.2)[..., None], img)
    return img + 2.5 * math.exp(-t / 0.12)


def sc_canyon(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.02 * t)
    R = lerp(470, 560, ease(t / d)) * S
    hl = ease((t - c[1]) / 0.6) * (0.7 + 0.3 * math.sin(t * 5))
    draw_saturn(img, W / 2, H * 0.45, R, math.radians(10), 0, MROT(-78) + 0.03 * t, tex="mars", ring=0, hl=hl)
    return img


def sc_storm(t, d, c, tg):
    img = sky(tg, 0.85)
    cov = lerp(0.0, 3.4, ease((t - 0.2) / (c[1] + 0.4)))
    draw_saturn(img, W / 2, H * 0.45, 470 * S, math.radians(26), 0, MROT(-40) + 0.04 * t, tex="mars", ring=0, cover=cov)
    return img


def orbit_pos(r, phi, n, e1, e2):
    return r * (math.cos(phi) * e1 + math.sin(phi) * e2)


def draw_phobos(img, cx, cy, R, p, rad, gain=1.0, seed=11, spin=0.0):
    sx, sy = cx + p[0] * R, cy - p[1] * R
    chunk(img, sx, sy, rad * (1 + 0.15 * p[2]), seed, spin, SUN, gain, col=(0.40, 0.34, 0.30), shine=0.1, lumpy=1.6)


def orbit_trail(img, cx, cy, R, r, phi, n, e1, e2, amt):
    lay = np.zeros_like(img)
    pts = []
    for a in np.linspace(phi - TAU * 0.95, phi, 160):
        p = orbit_pos(r + 0.06 * (phi - a), a, n, e1, e2)
        if p[2] < 0 and p[0] ** 2 + p[1] ** 2 < 1:
            if len(pts) > 1:
                cv2.polylines(lay, [np.array(pts, np.int32)], False, (0.5, 0.6, 0.8), max(1, int(2 * S)), cv2.LINE_AA)
            pts = []
            continue
        pts.append((cx + p[0] * R, cy - p[1] * R))
    if len(pts) > 1:
        cv2.polylines(lay, [np.array(pts, np.int32)], False, (0.5, 0.6, 0.8), max(1, int(2 * S)), cv2.LINE_AA)
    img += lay * amt * 0.6


INC, ROLL = math.radians(14), math.radians(-12)
NA, E1, E2 = axes(INC, ROLL)


def phobos_state(tg):
    s0 = SC["phobos"]["start"]
    tt = tg - s0
    r = 2.05 - 0.3 * ease(tt / (SC["rings"]["cl"][1] - s0))
    phi = -0.7 - tt * 0.27
    return r, phi


def sc_phobos(t, d, c, tg):
    img = sky(tg, 0.85)
    R, cx, cy = 255 * S, W / 2, H * 0.47
    r, phi = phobos_state(tg)
    p = orbit_pos(r, phi, NA, E1, E2)
    rad = 30 * S
    if p[2] < 0:
        draw_phobos(img, cx, cy, R, p, rad, spin=t * 0.3)
    draw_saturn(img, cx, cy, R, INC, ROLL, MROT(-100) + 0.05 * t, tex="mars", ring=0)
    orbit_trail(img, cx, cy, R, r, phi, NA, E1, E2, ease((t - c[1]) / 0.6))
    if p[2] >= 0:
        draw_phobos(img, cx, cy, R, p, rad, spin=t * 0.3)
    return img


def sc_rings(t, d, c, tg):
    img = sky(tg, 0.85)
    R, cx, cy = 255 * S, W / 2, H * 0.47
    r, phi = phobos_state(tg)
    brk = ease((t - c[1] + 0.15) / 1.0)
    ring = ease((t - c[1] - 0.2) / 1.6)
    p = orbit_pos(r, phi, NA, E1, E2)
    back, front = [], []
    if brk < 1:
        (back if p[2] < 0 else front).append((p, 30 * S * (1 - brk) ** 0.7, 11, 1 - brk))
    for i, (u, v, w_, q) in enumerate(FRAG):
        if brk <= 0:
            break
        a = phi + (u - 0.5) * brk * TAU * 1.05 + 0.02 * i * brk
        pf = orbit_pos(r + (v - 0.5) * 0.25 * brk, a, NA, E1, E2)
        size = (4 + 14 * w_) * S * (0.4 + 0.6 * brk) * (1 - ring * 0.8)
        g = brk * (1 - ring)
        (back if pf[2] < 0 else front).append((pf, size, 100 + i, g))
    for pf, size, sd, g in back:
        if size > 1:
            draw_phobos(img, cx, cy, R, pf, size, g, sd, t)
    draw_saturn(img, cx, cy, R, INC, ROLL, MROT(-100) + 0.05 * (t + d), tex="mars", ring=ring)
    for pf, size, sd, g in front:
        if size > 1:
            draw_phobos(img, cx, cy, R, pf, size, g, sd, t)
    if 0 < brk < 1:
        sx, sy = cx + p[0] * R, cy - p[1] * R
        glow(img, sx, sy, 60 * S, (1.0, 0.7, 0.45), 1.2 * math.sin(brk * math.pi))
    return img


RENDER = dict(hook=sc_hook, volcano=sc_volcano, canyon=sc_canyon, storm=sc_storm, phobos=sc_phobos, rings=sc_rings)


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

HL = {"MARS", "BLUE", "TALLEST", "VOLCANO", "TWO", "HALF", "EVEREST", "CANYON", "UNITED", "STATES", "DUST", "ENTIRE", "PLANET",
      "MONTHS", "PHOBOS", "INWARD", "TORN", "RINGS", "MILLIONS", "SUNSETS"}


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
                colr = (255, 196, 40) if w_.strip("?!.,'") in HL or w_ in HL else (255, 255, 255)
                dr.text((x, H * 0.7), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(6, int(size * S) // 10), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * S * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=8, x=W / 2, anchor="mm", py=False):
        dr.text((x, y if py else y * S), s, font=font(sz), anchor=anchor, fill=col, stroke_width=int(sw * S), stroke_fill=(0, 0, 0))
    hk, vo, cn, st, ph, rg = (SC[n] for n in ("hook", "volcano", "canyon", "storm", "phobos", "rings"))
    RED, BLUE, GOLD = (255, 140, 90), (150, 200, 255), (255, 205, 120)
    if tg < vo["start"]:
        big("MARS", 200, 140, RED, 12)
        if tg > hk["cl"][1]:
            big("SUNSETS ARE BLUE", 320, 74, BLUE)
    elif tg < cn["start"]:
        big("OLYMPUS MONS", 190, 96, RED, 10)
        tv = tg - vo["start"]
        grow = ease((tv - 0.1) / 1.6)
        if grow > 0.3:
            ytop = float(olympus_y(np.arange(W, dtype=f32), grow)[int(W * 0.68)])
            big(f"{21.9 * grow:.1f} KM", ytop - 50 * S, 64, GOLD, 7, x=W * 0.68, py=True)
        if tg > vo["cl"][1]:
            e = ease((tg - vo["cl"][1] + 0.1) / 0.5)
            big(f"EVEREST {8.8 * e:.1f} KM", H * 0.66 - 8.85 * KM * e - 46 * S, 44, (255, 255, 255), 6, x=W * 0.2, py=True)
    elif tg < st["start"]:
        big("VALLES MARINERIS", 190, 88, RED, 10)
        if tg > cn["cl"][1]:
            big("4,000 KM LONG", 300, 72, GOLD)
            big("≈ THE WIDTH OF THE USA", 380, 48, (255, 255, 255), 6)
    elif tg < ph["start"]:
        if tg > st["cl"][0] + 0.8:
            big("PLANET-WIDE", 200, 110, GOLD, 11)
        if tg > st["cl"][1]:
            big("FOR MONTHS", 320, 72)
    elif tg < rg["start"]:
        big("PHOBOS", 190, 110, (210, 200, 190), 11)
        if tg > ph["cl"][1]:
            big("~2 M CLOSER EVERY CENTURY", 300, 52, GOLD, 7)
    else:
        if rg["cl"][1] <= tg < rg["cl"][2]:
            big("TORN APART", 220, 110, RED, 11)
        elif tg >= rg["cl"][2]:
            big("MARS GETS RINGS", 220, 96, GOLD, 10)
        else:
            big("~30–50 MILLION YEARS", 220, 70, (255, 255, 255))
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("canyon", "storm", "phobos"):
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
