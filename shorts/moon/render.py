"""'The Moon is leaving' Short: 1440x2560 at 60 fps, rendered in resumable segments.
Shares the ray-cast planet engine with the Saturn/Mars Shorts: Earth and a procedural Moon, tidal bulges,
a day clock, a giant early Moon over the ocean and a procedural solar corona for the eclipses.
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


def make_moon(h=1024, w=2048):
    """Lunar albedo: grey highlands, dark maria, crater rims and a few bright ray craters."""
    rng = np.random.default_rng(71)
    base = fbm(h, w, 8, 4, 7, 0.55, seed=72, wrap_x=True)
    big = fbm(h, w, 3, 2, 6, 0.55, seed=73, wrap_x=True)
    lat = (90 - (np.arange(h) + 0.5) / h * 180)[:, None]
    mare = sm((big - 0.56 + 0.1 * np.exp(-(lat / 40) ** 2)) / 0.06)
    g = (0.62 + 0.3 * (base - 0.5)) * (1 - 0.5 * mare)
    lay = np.zeros((h, w), f32)
    for _ in range(1400):
        la = rng.uniform(-75, 75); lo = rng.uniform(0, w); r = min(rng.pareto(2.0) * 2.5 + 2, 30)
        cy = int((90 - la) / 180 * h); rx = int(r / max(math.cos(math.radians(la)), 0.3)); ry = int(r)
        cv2.ellipse(lay, (int(lo), cy), (rx, ry), 0, 0, 360, -0.35, -1, cv2.LINE_AA)
        cv2.ellipse(lay, (int(lo), cy), (rx, ry), 0, 0, 360, 0.5, max(1, int(r * 0.2)), cv2.LINE_AA)
    rays = np.zeros((h, w), f32)
    for cx, cy in [(int(w * 0.48), int(h * 0.74)), (int(w * 0.35), int(h * 0.44)), (int(w * 0.6), int(h * 0.35))]:
        for a in rng.uniform(0, TAU, 40):
            L = rng.uniform(60, 260)
            cv2.line(rays, (cx, cy), (int(cx + math.cos(a) * L * 1.6), int(cy + math.sin(a) * L)), 0.35, 2, cv2.LINE_AA)
        cv2.circle(rays, (cx, cy), 10, 0.9, -1, cv2.LINE_AA)
    g = g * (1 + 0.3 * cv2.GaussianBlur(lay, (0, 0), 1.0)) + cv2.GaussianBlur(rays, (0, 0), 2.5) * 0.4
    col = np.clip(g, 0, 1.2)[..., None] * np.array([1.0, 0.98, 0.95], f32)
    return col.astype(f32)


def make_ring(n=8192):  # unused (no rings here) but draw_saturn expects the arrays
    return np.zeros(n, f32), np.zeros((n, 3), f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=61), "moon": make_moon()}
    A["rop"], A["rcol"] = make_ring()
    A["ecol"], A["ecloud"], A["elight"], A["eland"] = assets.make_earth(2048, 1024)
    A["cor"] = fbm(256, 2048, 40, 2, 5, 0.6, seed=74, wrap_x=True)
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


def draw_saturn(img, cx, cy, R, inc, roll, rot, sun=SUN, ring=1.0, fade_r=0.0, planet_gain=1.0, tex="sat", halo_k=1.0):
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


# ------------------------------------------------------------------ water (hook)
def water(img, yw, t, amt):
    """Ocean from the waterline down: rippled reflection over a tinted, refracted view of what's under it."""
    if amt <= 0:
        return img
    yw = int(yw)
    rows = np.arange(yw, H)
    depth = (rows - yw).astype(f32)
    pers = 1.0 / (1.0 + depth / (60 * S))
    xs = np.arange(W, dtype=f32)
    ripple = (np.sin(depth[:, None] * 0.05 / (pers[:, None] + 0.05) - t * 3 + xs[None] * 0.004) * 6 * S
              + np.sin(depth[:, None] * 0.11 / (pers[:, None] + 0.1) + t * 2.2 - xs[None] * 0.009) * 3 * S) * (1 - pers[:, None] * 0.7)
    ry = np.clip(2 * yw - rows[:, None] + ripple * 0.6, 0, yw - 1).astype(f32)
    rx = np.clip(xs[None] + ripple, 0, W - 1).astype(f32)
    refl = cv2.remap(img, np.broadcast_to(rx, (len(rows), W)).copy(), np.broadcast_to(ry, (len(rows), W)).copy(), cv2.INTER_LINEAR)
    under = cv2.remap(img, np.broadcast_to(rx, (len(rows), W)).copy(), np.broadcast_to(rows[:, None].astype(f32) + ripple * 0.3, (len(rows), W)).copy(), cv2.INTER_LINEAR)
    fres = (0.25 + 0.55 * pers)[:, None, None]
    deep = np.array([0.01, 0.05, 0.1], f32)
    absorb = np.exp(-depth / (900 * S))[:, None, None]
    sub = under * np.array([0.35, 0.65, 0.85], f32) * 0.55 * absorb + deep
    wcol = sub * (1 - fres) + refl * fres * np.array([0.8, 0.9, 1.0], f32)
    spec = np.clip(np.sin(xs[None] * 0.05 + ripple * 0.5 + t * 4) * np.sin(depth[:, None] * 0.13 + t * 2), 0, 1) ** 12
    wcol += spec[..., None] * pers[:, None, None] * np.array([1.0, 0.85, 0.6], f32) * 0.35
    out = img.copy()
    out[yw:] = img[yw:] * (1 - amt) + wcol * amt
    line = np.exp(-((np.arange(H) - yw) / (2.0 * S)) ** 2)[:, None, None] * amt
    out += line * np.array([0.7, 0.8, 0.9], f32) * 0.4
    return out


# ------------------------------------------------------------------ scenes
def moon(img, cx, cy, R, rot, sun=SUN, gain=1.0):
    draw_saturn(img, cx, cy, R, math.radians(6), 0, rot, sun=sun, tex="moon", ring=0, planet_gain=gain, halo_k=0.0)


def dashed(img, p0, p1, col, th, dash=18, gap=14):
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
    s = 0.0
    while s < L:
        e = min(L, s + dash * S)
        cv2.line(img, (int(p0[0] + ux * s), int(p0[1] + uy * s)), (int(p0[0] + ux * e), int(p0[1] + uy * e)), col, th, cv2.LINE_AA)
        s = e + gap * S


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.015 * t)
    ex, ey, er = W * 0.34, H * 0.66, 330 * S
    draw_earth(img, ex, ey, er, 1.2 + 0.06 * t)
    k = ease((t - c[1]) / 2.5)
    mx, my = W * 0.74 + 40 * S * k, H * 0.27 - 30 * S * k
    moon(img, mx, my, 86 * S * (1 - 0.06 * k), 1.0)
    a = ease((t - c[1] + 0.2) / 0.5)
    if a > 0:
        lay = np.zeros_like(img)
        ux, uy = mx - ex, my - ey; L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
        dashed(lay, (ex + ux * er * 1.08, ey + uy * er * 1.08), (mx - ux * 100 * S, my - uy * 100 * S), (0.6, 0.75, 1.0), max(2, int(3 * S)))
        img += lay * a
    return img


def spin_arrow(img, cx, cy, rx, ry, a0, a1, col, th):
    cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(ry)), 0, a0, a1, col, th, cv2.LINE_AA)
    a = math.radians(a1); px, py = cx + rx * math.cos(a), cy + ry * math.sin(a)
    tx, ty = -math.sin(a) * rx, math.cos(a) * ry; n = math.hypot(tx, ty); tx, ty = tx / n, ty / n
    nx, ny = -ty, tx; s = 30 * S
    pts = np.array([(px + tx * s, py + ty * s), (px + nx * s * 0.6, py + ny * s * 0.6), (px - nx * s * 0.6, py - ny * s * 0.6)], np.int32)
    cv2.fillPoly(img, [pts], col, cv2.LINE_AA)


def sc_tides(t, d, c, tg):
    img = sky(tg, 0.8)
    cx, cy, R = W * 0.44, H * 0.47, 360 * S
    slow = ease((t - c[1]) / 2.5)
    rot = 0.9 + t * 0.55 - 0.25 * slow * t
    draw_earth(img, cx, cy, R, rot)
    moon(img, W * 1.02, cy - 60 * S, 70 * S, 1.0)
    amp = 0.22 * ease((t - 0.3) / 1.4)
    if amp > 0:
        x0, x1, y0, y1 = box(cx, cy, R * 1.3, R * 1.3)
        x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
        dd = np.sqrt(x * x + y * y); th = np.arctan2(y, x)
        lag = 0.3 * ease((t - c[1]) / 0.8)
        rb = 1 + amp * np.cos(th + lag) ** 2
        shell = (sm((rb - dd) / 0.015) * sm((dd - 0.995) / 0.01))[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - shell * 0.55) + shell * 0.55 * np.array([0.15, 0.45, 1.0], f32)
        img[y0:y1, x0:x1] += (np.exp(-((dd - rb) / 0.01) ** 2) * 0.6)[..., None] * np.array([0.4, 0.7, 1.2], f32)
    b = ease((t - c[1]) / 0.5)
    if b > 0:
        lay = np.zeros_like(img)
        spin_arrow(lay, cx, cy, R * 1.32, R * 0.35, 200, 340, (1.4, 0.5, 0.25), max(3, int(6 * S)))
        img += lay * b
    return img


def sc_dino(t, d, c, tg):
    img = sky(tg, 0.6)
    draw_earth(img, W * 0.5, H * 1.45, 1500 * S, 2.2 + 0.02 * t)
    cx, cy, R = W / 2, H * 0.43, 330 * S
    lay = np.zeros_like(img)
    cv2.circle(lay, (int(cx), int(cy)), int(R), (0.04, 0.05, 0.08), -1, cv2.LINE_AA)
    img = img * (1 - (cv2.GaussianBlur(lay, (0, 0), 2) > 0.01) * 0.7)
    face = np.zeros_like(img)
    cv2.circle(face, (int(cx), int(cy)), int(R), (0.8, 0.85, 1.0), max(3, int(5 * S)), cv2.LINE_AA)
    for h in range(24):
        a = math.radians(h * 15 - 90); L = 0.86 if h % 6 else 0.78
        cv2.line(face, (int(cx + math.cos(a) * R * L), int(cy + math.sin(a) * R * L)), (int(cx + math.cos(a) * R * 0.95), int(cy + math.sin(a) * R * 0.95)),
                 (0.8, 0.85, 1.0), max(2, int((5 if h % 6 == 0 else 3) * S)), cv2.LINE_AA)
    w = ease((t - c[1] + 0.2) / 0.6)
    if w > 0:
        cv2.ellipse(face, (int(cx), int(cy)), (int(R * 0.9), int(R * 0.9)), 0, -90 - 7.5, -90, (2.0 * w, 0.3 * w, 0.2 * w), max(6, int(26 * S)), cv2.LINE_AA)
    sweep = ease(t / (c[1] + 1.8)) * (360 - 7.5 * w)
    a = math.radians(sweep - 90)
    cv2.line(face, (int(cx), int(cy)), (int(cx + math.cos(a) * R * 0.8), int(cy + math.sin(a) * R * 0.8)), (1.6, 1.1, 0.4), max(4, int(8 * S)), cv2.LINE_AA)
    cv2.circle(face, (int(cx), int(cy)), int(14 * S), (1.6, 1.1, 0.4), -1, cv2.LINE_AA)
    img += face + cv2.GaussianBlur(face, (0, 0), 8 * S) * 0.6
    return img


def sc_past(t, d, c, tg):
    img = sky(tg, 0.9) * 0.9
    hor = H * 0.56
    g = ease((t - c[1] + 0.3) / 2.4)
    R = lerp(150, 560, g) * S
    cy = hor - R * 0.55 + 30 * S * (1 - ease(t / d))
    msun = np.array([0.1, 0.15, 0.98]); msun /= np.linalg.norm(msun)
    glow(img, W / 2, cy, R * 1.25, (0.5, 0.55, 0.7), 0.25)
    moon(img, W / 2, cy, R, 1.3, sun=msun, gain=1.15)
    img[int(hor):] = 0
    return water(img, hor, t, 1.0)


def corona(img, cx, cy, Rs, Rm, total_k, rot=0.0):
    d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2) / Rs
    ang = np.arctan2(YY - cy, XX - cx) + rot
    st = cv2.remap(A["cor"], ((ang / TAU) % 1 * 2048).astype(f32), np.clip(d * 30, 0, 255).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    eq = 0.6 + 0.4 * np.abs(np.cos(ang - 0.3)) ** 2
    cor = (np.exp(-(d - 1) / (0.45 * eq)) * (0.25 + 1.2 * st ** 2) * 0.9 + np.exp(-(d - 1) / 0.05) * 1.4) * (d > 1)
    disc = (d < 1) * (0.55 + 0.45 * np.sqrt(np.clip(1 - d * d, 0, 1)))
    dm = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2) / Rm
    covered = sm((1 - dm) * Rm / 1.5)
    vis = disc * (1 - covered)
    frac = max(0.0, 1 - (Rm / Rs) ** 2)
    cork = total_k * max(0.0, 1 - frac * 9)
    img += (cor * cork * (1 - covered))[..., None] * np.array([0.85, 0.92, 1.1], f32)
    img += vis[..., None] * np.array([3.2, 2.7, 2.0], f32)
    img[:] = img * (1 - covered[..., None]) + covered[..., None] * np.array([0.006, 0.007, 0.01], f32)
    if frac > 0:
        img += (np.exp(-np.maximum(d - 1, 0) / 0.25) * frac * 2.0 * (1 - covered))[..., None] * np.array([1.0, 0.8, 0.5], f32)


def sc_eclipse(t, d, c, tg):
    img = sky(tg, 0.35)
    Rs = 240 * S
    k = ease((t - c[0] - 0.2) / (c[2] + 0.6 - c[0]))
    Rm = Rs * lerp(1.035, 0.86, k)
    corona(img, W / 2, H * 0.44, Rs, Rm, 1.0, 0.05 * t)
    return img + 2.5 * math.exp(-t / 0.12)


def sc_end(t, d, c, tg):
    img = sky(tg, 0.35)
    Rs = 240 * S
    corona(img, W / 2, H * 0.44, Rs, Rs * 1.012, 1.0, 0.05 * tg)
    dk = math.exp(-t / 0.45)
    if dk > 0.02:
        a = math.radians(-40)
        px, py = W / 2 + math.cos(a) * Rs, H * 0.44 + math.sin(a) * Rs
        glow(img, px, py, 40 * S, (1.0, 0.95, 0.85), 3.0 * dk)
        lay = np.zeros_like(img)
        for ang in (0, 90, 45, 135):
            r_ = math.radians(ang); L = 260 * S
            cv2.line(lay, (int(px - math.cos(r_) * L), int(py - math.sin(r_) * L)), (int(px + math.cos(r_) * L), int(py + math.sin(r_) * L)), (1.5, 1.4, 1.2), max(2, int(3 * S)), cv2.LINE_AA)
        img += cv2.GaussianBlur(lay, (0, 0), 2 * S) * dk
    return img


RENDER = dict(hook=sc_hook, tides=sc_tides, dino=sc_dino, past=sc_past, eclipse=sc_eclipse, end=sc_end)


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

HL = {"MOON", "FOUR", "CENTIMETERS", "FARTHER", "TIDES", "BRAKES", "SPIN", "EARTH'S", "DINOSAURS", "TWENTY-THREE", "HALF", "HOURS",
      "BILLIONS", "BIGGER", "SLIPPING", "SIX", "HUNDRED", "MILLION", "SUN", "LAST", "TOTAL", "ECLIPSE"}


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
    hk, td, dn, ps, ec, en = (SC[n] for n in ("hook", "tides", "dino", "past", "eclipse", "end"))
    GOLD, BLUE, RED = (255, 205, 120), (150, 200, 255), (255, 110, 90)
    if tg < td["start"]:
        big("THE MOON", 190, 120, (235, 235, 245), 11)
        if tg > hk["cl"][1] + 0.3:
            big("+3.8 CM EVERY YEAR", 300, 70, GOLD)
    elif tg < dn["start"]:
        if tg > td["cl"][0] + 0.5:
            big("TIDES", 190, 120, BLUE, 11)
        if tg > td["cl"][1]:
            big("= BRAKES ON EARTH", 300, 66, RED)
    elif tg < ps["start"]:
        big("70 MILLION YEARS AGO", 190, 68, GOLD)
        if tg > dn["cl"][1] + 0.4:
            big("1 DAY = 23.5 HOURS", 280, 80, (255, 255, 255))
    elif tg < ec["start"]:
        big("4+ BILLION YEARS AGO", 190, 68, GOLD)
        if tg > ps["cl"][1] + 0.5:
            big("MUCH CLOSER", 280, 90, (235, 235, 245))
    elif tg < en["start"]:
        if tg < ec["cl"][1]:
            big("SLIPPING AWAY", 190, 100, (235, 235, 245), 10)
        elif tg < ec["cl"][2]:
            big("IN ~600 MILLION YEARS", 190, 74, GOLD)
        else:
            big("TOO SMALL", 190, 120, RED, 11); big("RING OF FIRE ONLY", 300, 62, GOLD)
    else:
        if tg > en["cl"][1]:
            big("THE LAST", 170, 90, (255, 255, 255), 10); big("TOTAL ECLIPSE", 280, 110, GOLD, 11)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("tides", "dino", "past", "end"):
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
