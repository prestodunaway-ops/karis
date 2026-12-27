"""'Apophis' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
A tumbling bilobed asteroid with an Eiffel Tower size comparison, its 2029 flyby inside the satellite ring,
the naked-eye streak over a night horizon, the "no impact" all-clear, and the god of chaos.
usage: python3 render.py BUILD [--stills t1,t2] [--workers N] [--one]"""
import sys, os, math, json, time, argparse, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "black-hole-fall"))
import assets  # procedural noise + starfield from the black-hole Short

W, H, FPS = 2160, 3840, 60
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
HW, HH = W // 2, H // 2


def craters(h, w, n, seed, rmin, rmax, wrap=True):
    """Height-ish crater field (float, ~0..1) built from bowls with raised rims."""
    rng = np.random.default_rng(seed)
    hm = np.zeros((h, w), f32)
    for _ in range(n):
        r = rmin * (rmax / rmin) ** (rng.random() ** 2.5)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        x0, x1 = int(cx - r * 1.6), int(cx + r * 1.6) + 1; y0, y1 = max(0, int(cy - r * 1.6)), min(h, int(cy + r * 1.6) + 1)
        if y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
        prof = np.where(d < 1, -0.6 * (1 - d * d), 0) + 0.35 * np.exp(-((d - 1) / 0.18) ** 2)
        cols = np.arange(x0, x1) % w if wrap else np.clip(np.arange(x0, x1), 0, w - 1)
        hm[y0:y1][:, cols] += prof * (0.4 + 0.6 * min(1.0, r / (rmax * 0.3)))
    return hm


def _unused_mercury(h=2048, w=4096):
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=601, wrap_x=True); n2 = fbm(h, w, 60, 30, 5, 0.6, seed=602, wrap_x=True)
    hm = craters(h, w, 900, 603, 6, 140) + craters(h, w, 2500, 604, 2, 12)
    gy = cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3); gx = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3)
    shade = np.clip(1.0 - 0.9 * (gx * 0.6 + gy * 0.4), 0.4, 1.6)
    base = 0.5 * (0.8 + 0.35 * n1) * (0.92 + 0.16 * n2)
    col = np.stack([base, base * 0.96, base * 0.92], -1) * shade[..., None]
    return col.astype(f32)


def make_ast(h=1024, w=2048):
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=801, wrap_x=True); n2 = fbm(h, w, 60, 30, 5, 0.6, seed=802, wrap_x=True)
    hm = craters(h, w, 500, 803, 4, 70) + craters(h, w, 1800, 804, 1.5, 7) + (n1 - 0.5) * 1.2
    gy = cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3); gx = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3)
    shade = np.clip(1.0 - 0.8 * (gx * 0.6 + gy * 0.4), 0.35, 1.6)
    base = 0.42 * (0.75 + 0.45 * n1) * (0.85 + 0.3 * n2)
    return (np.stack([base * 1.02, base * 0.95, base * 0.86], -1) * shade[..., None]).astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=191), "ast": make_ast()}
    A["ecol"], A["ecloud"], _, _ = assets.make_earth(2048, 1024)
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    rng = np.random.default_rng(821)
    A["hill"] = np.cumsum(rng.normal(0, 1, 4096)).astype(f32)
    A["win"] = rng.random((160, 3)).astype(f32)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.7, 0.35, 0.62]); SUN /= np.linalg.norm(SUN)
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
_hy, _hx = np.mgrid[0:HH, 0:HW].astype(f32)


def body(img, cx, cy, R, tex, rot, inc=0.2, roll=0.0, sun=SUN, gain=1.0, rim=None):
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * 1.12 + 4, R * 1.12 + 4)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    out = img[y0:y1, x0:x1]
    d2 = x * x + y * y; d = np.sqrt(d2); z = np.sqrt(np.clip(1 - d2, 0, 1))
    a = np.clip((1 - d) * R + 0.5, 0, 1)
    if not (a > 0).any():
        return
    ndl = x * sun[0] + y * sun[1] + z * sun[2]
    qn = x * n[0] + y * n[1] + z * n[2]
    q1 = x * e1[0] + y * e1[1] + z * e1[2]; q2 = x * e2[0] + y * e2[1] + z * e2[2]
    lat = np.arcsin(np.clip(qn, -1, 1)); lon = np.arctan2(q2, q1) + rot
    th, tw = A[tex].shape[:2]
    mx = ((lon / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(A[tex], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    lit = np.clip(ndl, 0, 1) ** 0.8
    surf = col * (lit * 1.25 + 0.006)[..., None] * gain
    if rim is not None:
        surf += ((1 - z) ** 3 * np.clip(x * rim[0] + y * rim[1], 0, 1))[..., None] * np.array(rim[2], f32)
    out[:] = out * (1 - a[..., None]) + surf * a[..., None]


def asteroid(img, cx, cy, R, t, sun=SUN, spin=0.35, rim=None, gain=0.62):
    """Bilobed, tumbling Apophis-like rock made of two overlapping cratered lobes."""
    ph = t * spin * TAU * 0.25 + 0.6
    ux, uy, uz = math.cos(ph), math.sin(ph) * 0.35, math.sin(ph)
    lobes = [(0.4, 1.0, 0.3), (-0.45, 0.82, 2.1)]
    order = sorted(lobes, key=lambda L: L[0] * uz)
    for off, rr, rp in order:
        body(img, cx + off * R * ux, cy - off * R * uy, R * rr, "ast", rp + t * spin, inc=0.3, roll=ph * 0.3, sun=sun, rim=rim, gain=gain)


def eiffel(img, bx, by, Ht, k):
    """Gold outline of the Eiffel Tower, base at (bx, by), height Ht px."""
    lay = np.zeros_like(img)
    P = lambda x, y: (int(bx + x * Ht), int(by - y * Ht))
    L = [(-0.2, 0), (-0.13, 0.12), (-0.075, 0.28), (-0.035, 0.6), (-0.012, 0.88), (0, 1.0)]
    R_ = [(-x, y) for x, y in L]
    pts = np.array([P(*q) for q in L] + [P(*q) for q in R_[::-1]], np.int32)
    cv2.polylines(lay, [pts], False, (1.0, 0.75, 0.3), max(3, int(5 * S)), cv2.LINE_AA)
    for yy, w_ in ((0.12, 0.13), (0.28, 0.075), (0.6, 0.035)):
        cv2.line(lay, P(-w_, yy), P(w_, yy), (1.0, 0.75, 0.3), max(3, int(5 * S)), cv2.LINE_AA)
    cv2.ellipse(lay, P(0, 0.02), (int(0.11 * Ht), int(0.09 * Ht)), 0, 180, 360, (1.0, 0.75, 0.3), max(3, int(5 * S)), cv2.LINE_AA)
    img += (lay + cv2.GaussianBlur(lay, (0, 0), 6 * S) * 0.8) * k


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1 + 0.015 * t)
    draw_earth(img, W * 0.85, H * 0.86, 520 * S, 1.0 + 0.02 * t)
    R = 190 * S
    cx = W * 0.42 if t > c[1] else W * 0.5
    cx = lerp(W * 0.5, W * 0.38, ease((t - c[1]) / 0.6))
    asteroid(img, cx, H * 0.42, R, t)
    k = ease((t - c[1] - 0.8) / 0.6)
    if k > 0:
        eiffel(img, W * 0.76, H * 0.42 + R * 1.25, R * 2.75, k)
    return img


def sc_close(t, d, c, tg):
    img = sky(tg, 0.6)
    cx, cy, er = W / 2, 880 * S, 72 * S
    lay = np.zeros_like(img)
    rg = er * 6.6
    for a in range(0, 360, 5):
        cv2.ellipse(lay, (int(cx), int(cy)), (int(rg), int(rg)), 0, a, a + 2.5, (0.35, 0.6, 0.9), max(2, int(3 * S)), cv2.LINE_AA)
    img += lay
    for k in range(10):
        a = TAU * k / 10 + t * 0.15
        glow(img, cx + math.cos(a) * rg, cy + math.sin(a) * rg, 7 * S, (0.6, 0.9, 1.0), 1.5)
    draw_earth(img, cx, cy, er, 1.0 + 0.3 * t)
    p0 = np.array([-0.3 * W, cy - 1.15 * rg]); p1 = np.array([1.3 * W, cy + 0.55 * rg])
    dvec = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-dvec[1], dvec[0]])
    dist0 = (np.array([cx, cy]) - p0) @ nrm
    pts = []
    for s_ in np.linspace(0, 1, 80):
        q = p0 + (p1 - p0) * s_
        dc = np.linalg.norm(q - [cx, cy])
        q = q + nrm * np.sign(dist0) * 40 * S * math.exp(-(dc / (rg * 0.8)) ** 2)
        pts.append(q)
    pts = np.array(pts)
    k = ease(t / d) * 0.5 + 0.5 * t / d
    n_ = max(2, int(len(pts) * k))
    lay2 = np.zeros_like(img)
    cv2.polylines(lay2, [pts[:n_].astype(np.int32)], False, (1.0, 0.55, 0.25), max(3, int(5 * S)), cv2.LINE_AA)
    img += lay2 + cv2.GaussianBlur(lay2, (0, 0), 6 * S)
    hx, hy = pts[n_ - 1]
    glow(img, hx, hy, 16 * S, (1.0, 0.7, 0.4), 3.0)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_see(t, d, c, tg):
    img = sky(tg, 1.1)
    img *= np.array([0.8, 0.85, 1.0], f32)
    k = t / d
    sx, sy = lerp(W * 0.15, W * 0.82, k), lerp(H * 0.22, H * 0.4, k)
    lay = np.zeros_like(img)
    tx, ty = lerp(W * 0.15, W * 0.82, max(0, k - 0.18)), lerp(H * 0.22, H * 0.4, max(0, k - 0.18))
    cv2.line(lay, (int(tx), int(ty)), (int(sx), int(sy)), (0.5, 0.6, 0.8), max(2, int(3 * S)), cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), 3 * S) * 0.8
    glow(img, sx, sy, 10 * S, (1.0, 0.95, 0.85), 4.0); glow(img, sx, sy, 40 * S, (0.7, 0.8, 1.0), 0.4)
    hl = cv2.GaussianBlur(np.interp(np.arange(W), np.linspace(0, W, 4096), A["hill"]).astype(f32)[None, :], (0, 0), 50)[0]
    hl = (hl - hl.min()) / (hl.max() - hl.min() + 1e-6)
    top = H * 0.78 - hl * 220 * S
    m = (YY > top[None, :]).astype(f32)[..., None]
    img = img * (1 - m) + np.array([0.004, 0.005, 0.01], f32) * m
    for a_, b_, c_ in A["win"].tolist():
        x = a_ * W; y = top[int(x) % W] + (0.02 + 0.2 * b_) * (H - top[int(x) % W])
        glow(img, x, y, (2 + 3 * c_) * S, (1.0, 0.7, 0.35), 1.2 * (0.5 + 0.5 * c_))
    return img + 1.5 * math.exp(-t / 0.12)


def check(img, cx, cy, s, k):
    lay = np.zeros_like(img)
    p = [(-0.5, 0.0), (-0.15, 0.4), (0.6, -0.45)]
    seg1 = min(1, k * 2); seg2 = max(0, min(1, k * 2 - 1))
    a = (int(cx + p[0][0] * s), int(cy + p[0][1] * s))
    b = (int(cx + lerp(p[0][0], p[1][0], seg1) * s), int(cy + lerp(p[0][1], p[1][1], seg1) * s))
    cv2.line(lay, a, b, (0.3, 1.3, 0.5), max(6, int(22 * S)), cv2.LINE_AA)
    if seg2 > 0:
        c_ = (int(cx + p[1][0] * s), int(cy + p[1][1] * s))
        d_ = (int(cx + lerp(p[1][0], p[2][0], seg2) * s), int(cy + lerp(p[1][1], p[2][1], seg2) * s))
        cv2.line(lay, c_, d_, (0.3, 1.3, 0.5), max(6, int(22 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 12 * S)


def sc_safe(t, d, c, tg):
    img = sky(tg, 0.7)
    draw_earth(img, W * 0.3, H * 0.8, 700 * S, 1.4 + 0.02 * t)
    k = ease(t / d)
    asteroid(img, lerp(W * 0.55, W * 0.82, k), lerp(H * 0.42, H * 0.18, k), lerp(110, 30, k) * S, t)
    kk = ease((t - c[1] + 0.2) / 0.7)
    if kk > 0:
        check(img, W * 0.5, H * 0.43, 260 * S, kk)
    return img + 1.5 * math.exp(-t / 0.12)


def sc_end(t, d, c, tg):
    img = sky(tg, 0.55) * np.array([1.0, 0.75, 0.7], f32)
    sun = np.array([0.75, 0.2, -0.3]); sun /= np.linalg.norm(sun)
    R = lerp(300, 340, ease(t / d)) * S
    asteroid(img, W * 0.5, H * 0.43, R, t * 0.8, sun=sun, rim=(0.9, 0.2, (1.4, 0.25, 0.1)), gain=0.45)
    glow(img, W * 0.5, H * 0.43, 700 * S, (0.6, 0.08, 0.04), 0.25)
    return img + 1.5 * math.exp(-t / 0.12)


RENDER = dict(hook=sc_hook, close=sc_close, see=sc_see, safe=sc_safe, end=sc_end)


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

HL = {"APRIL", "THIRTEENTH", "2029", "ASTEROID", "EIFFEL", "TOWER", "EARTH", "CLOSER", "SATELLITES", "THIRTY-TWO", "THOUSAND",
      "TWO", "BILLION", "PEOPLE", "SEE", "TELESCOPE", "RULED", "OUT", "IMPACT", "HUNDRED", "YEARS", "APOPHIS", "GOD", "CHAOS"}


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
    hk, cl, se, sa, en = (SC[n] for n in ("hook", "close", "see", "safe", "end"))
    GOLD, BLUE, GREEN, RED, WHITE = (255, 205, 110), (150, 205, 255), (120, 255, 150), (255, 80, 60), (255, 255, 255)
    if tg < cl["start"]:
        big("APRIL 13, 2029", 180, 104, GOLD, 10)
        if tg > hk["cl"][1] + 0.8:
            big("340 M WIDE", 290, 76, WHITE)
            big("EIFFEL TOWER · 330 M", 1080, 40, GOLD, 5, x=W * 0.72)
    elif tg < se["start"]:
        big("CLOSER THAN OUR SATELLITES", 170, 66, BLUE, 8)
        if tg > cl["cl"][1]:
            v = 32000 * ease((tg - cl["cl"][1]) / 1.4)
            big(f"{v:,.0f} KM", 280, 100, GOLD, 10)
        big("SATELLITE RING", 470, 40, BLUE, 5)
    elif tg < sa["start"]:
        big("2 BILLION PEOPLE", 180, 104, GOLD, 10)
        if tg > se["cl"][1]:
            big("NAKED-EYE VISIBLE", 290, 72, WHITE)
    elif tg < en["start"]:
        big("NO IMPACT", 180, 120, GREEN, 11)
        if tg > sa["cl"][1]:
            big("FOR 100+ YEARS", 290, 80, WHITE)
    else:
        if tg > en["cl"][0] + 0.9:
            big("APOPHIS", 190, 150, RED, 13)
        if tg > en["cl"][1]:
            big("GOD OF CHAOS", 310, 80, (255, 170, 140))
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("end",):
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
    n = int(DUR * FPS); SEG = 240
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
