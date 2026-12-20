"""'Saturn's rings are temporary' Short: 1440x2560 at 60 fps, rendered in resumable segments.
Saturn is ray-cast per pixel: ring plane intersection, ring shadow on the planet, planet shadow on the rings,
a polar hexagon texture and ice-chunk particles. usage: python3 render.py BUILD [--stills t1,t2] [--workers N] [--one]"""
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
def make_saturn(h=2048, w=4096):
    """Butterscotch belts and cream zones with turbulent, sheared band edges."""
    rng = np.random.default_rng(31)
    lat = (0.5 - (np.arange(h) + 0.5) / h)
    p1 = cv2.resize(rng.random((1, 70)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    p2 = cv2.resize(rng.random((1, 260)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    p3 = cv2.resize(rng.random((1, 900)).astype(f32), (h, 1), interpolation=cv2.INTER_LINEAR)[0]
    prof = np.clip(p1 * 0.6 + p2 * 0.3 + p3 * 0.1, 0, 1)
    n1 = fbm(h, w, 16, 8, 6, 0.55, seed=33, wrap_x=True); n2 = fbm(h, w, 48, 24, 4, 0.5, seed=34, wrap_x=True)
    yy = np.arange(h)[:, None] + (n1 - 0.5) * 18 + (n2 - 0.5) * 6
    yy = np.clip(yy, 0, h - 1).astype(f32)
    p = cv2.remap(np.repeat(prof[:, None], w, 1).astype(f32), np.tile(np.arange(w, dtype=f32), (h, 1)), yy, cv2.INTER_LINEAR)
    cream = np.array([0.93, 0.84, 0.64], f32); butter = np.array([0.80, 0.60, 0.33], f32); brown = np.array([0.55, 0.38, 0.22], f32)
    col = cream * (1 - p[..., None]) + butter * p[..., None]
    col = col * (1 - sm((p - 0.75) / 0.2)[..., None] * 0.6) + brown * sm((p - 0.75) / 0.2)[..., None] * 0.6
    eq = np.exp(-(lat / 0.06) ** 2)[:, None, None]
    col = col * (1 - eq * 0.4) + np.array([0.97, 0.9, 0.72], f32) * eq * 0.4
    pol = sm((np.abs(lat) * 180 - 55) / 20)[:, None, None]
    col = col * (1 - pol * 0.55) + np.array([0.52, 0.56, 0.58], f32) * pol * 0.55
    return (col * (0.94 + 0.12 * n2[..., None])).astype(f32)


PC = 0.45  # pole texture covers colatitude 0..PC radians


def make_pole(n=2048):
    """Azimuthal map of the north pole: the hexagonal jet stream with a central vortex."""
    v, u = (np.mgrid[0:n, 0:n].astype(f32) + 0.5) / n * 2 - 1
    rho = np.sqrt(u * u + v * v); th = np.arctan2(v, u)
    hexd = np.max(np.stack([u * math.cos(a) + v * math.sin(a) for a in np.radians(np.arange(6) * 60 + 30)]), 0)
    r0 = 0.47
    f = hexd * (1 - sm((rho - 0.62) / 0.3)) + rho * sm((rho - 0.62) / 0.3)
    sw = th + 7.0 * np.exp(-rho / 0.07) + 1.2 * np.exp(-rho / 0.25)
    streak = fbm(1024, 2048, 6, 70, 5, 0.55, seed=81, wrap_x=True)
    blob = fbm(1024, 1024, 10, 10, 6, 0.55, seed=82)
    sx = ((sw / TAU) % 1 * 2048).astype(f32); sy = np.clip(f * 900, 0, 1023).astype(f32)
    st = cv2.remap(streak, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    bx = ((rho * np.cos(sw) * 0.5 + 0.5) * 1023).astype(f32); by = ((rho * np.sin(sw) * 0.5 + 0.5) * 1023).astype(f32)
    bl = cv2.remap(blob, bx, by, cv2.INTER_LINEAR)
    outside = np.array([0.86, 0.66, 0.38], f32) * (0.7 + 0.5 * st[..., None])
    band = np.sin(f * 90 + st * 3) * 0.5 + 0.5
    outside = outside * (0.7 + 0.3 * band[..., None])
    inside = np.array([0.22, 0.36, 0.46], f32) * (0.6 + 0.8 * bl[..., None]) * (0.8 + 0.4 * st[..., None])
    k = sm((r0 - f) / 0.02)[..., None]
    col = outside * (1 - k) + inside * k
    jet = np.exp(-((f - r0) / 0.012) ** 2)[..., None]
    col = col * (1 - jet * 0.55) + np.array([0.98, 0.92, 0.78], f32) * jet * 0.45 * (0.7 + 0.6 * st[..., None])
    jet2 = np.exp(-((f - r0 - 0.03) / 0.008) ** 2)[..., None]
    col = col * (1 - jet2 * 0.5)
    eye = sm((0.05 - rho) / 0.04)[..., None]
    col = col * (1 - eye * 0.6) + np.array([0.12, 0.16, 0.2], f32) * eye * 0.6
    spiral = (np.sin(sw * 3 + rho * 40) * 0.5 + 0.5) * np.exp(-rho / 0.12)
    col *= (1 - 0.25 * spiral)[..., None]
    return col.astype(f32)


def make_ring(n=8192):
    """Radial ring profile from 1.20 to 2.33 Saturn radii: C ring, B ring, Cassini Division, A ring, Encke Gap, F ring."""
    rng = np.random.default_rng(37)
    r = np.linspace(1.20, 2.33, n)
    f1 = cv2.resize(rng.random((1, 300)).astype(f32), (n, 1), interpolation=cv2.INTER_CUBIC)[0]
    f2 = cv2.resize(rng.random((1, 1500)).astype(f32), (n, 1), interpolation=cv2.INTER_LINEAR)[0]
    f3 = rng.random(n).astype(f32)
    fine = np.clip(f1 * 0.5 + f2 * 0.35 + f3 * 0.15, 0, 1)
    op = np.select([r < 1.24, r < 1.525, r < 1.95, r < 2.025, r < 2.27, r < 2.32], [0.0, 0.18, 0.92, 0.06, 0.62, 0.0], 0.0)
    op = op * (0.45 + 0.65 * fine)
    op += np.select([(r > 1.525) & (r < 1.95)], [sm((r - 1.53) / 0.12) * 0.1], 0)
    op[(r > 2.21) & (r < 2.218)] = 0.01
    op += np.exp(-((r - 2.326) / 0.002) ** 2) * 0.5
    op = np.clip(op, 0, 0.97)
    c = np.where((r < 1.525)[:, None], [0.5, 0.45, 0.4], np.where((r < 1.95)[:, None], [0.95, 0.85, 0.68], [0.8, 0.74, 0.64]))
    c = c * (0.85 + 0.3 * f1[:, None])
    return op.astype(f32), c.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=41), "sat": make_saturn(), "pole": make_pole()}
    A["rop"], A["rcol"] = make_ring()
    A["ecol"], A["ecloud"], A["elight"], A["eland"] = assets.make_earth(2048, 1024)
    A["bump"] = fbm(512, 512, 6, 6, 6, 0.55, seed=64, wrap_x=True)
    w_ = (np.sin(np.pi * (np.arange(512) + 0.5) / 512) ** 2).astype(f32)[:, None]
    A["bump"] = A["bump"] * w_ + np.roll(A["bump"], 256, 0) * (1 - w_)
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


def draw_saturn(img, cx, cy, R, inc, roll, rot, sun=SUN, ring=1.0, fade_r=0.0, planet_gain=1.0):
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
        th, tw = A["sat"].shape[:2]
        mx = ((lon / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
        col = cv2.remap(A["sat"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        colat = np.pi / 2 - lat
        if (colat < PC).any():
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


# ------------------------------------------------------------------ ice chunks
_rng = np.random.default_rng(5)
NP = 700
PX = _rng.uniform(-26, 26, NP); PY = _rng.normal(0, 1.6, NP); PZ = _rng.uniform(0, 60, NP)
PSIZE = np.where(_rng.random(NP) < 0.9, _rng.uniform(0.01, 0.06, NP), _rng.uniform(0.15, 0.6, NP))
PHARM = _rng.normal(0, 1, (NP, 6))


def chunk(img, sx, sy, rad, seed, spin, sun, gain=1.0):
    x0, x1, y0, y1 = box(sx, sy, rad * 1.45, rad * 1.45)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - sx) / rad; y = (YY[y0:y1, x0:x1] - sy) / rad
    th = np.arctan2(y, x) + spin
    h = PHARM[seed % NP]
    re = 1 + 0.16 * h[0] * np.cos(2 * th + h[1]) + 0.1 * h[2] * np.cos(3 * th + h[3]) + 0.05 * h[4] * np.cos(5 * th + h[5])
    d = np.sqrt(x * x + y * y) / np.maximum(re, 0.4)
    inside = d < 1
    if not inside.any():
        return
    z = np.sqrt(np.clip(1 - d * d, 0, 1))
    bm = cv2.remap(A["bump"], ((x * 0.4 + 0.5 + seed * 0.13) * 512).astype(f32), ((y * 0.4 + 0.5 + seed * 0.07) * 512).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gy_, gx_ = np.gradient(bm)
    nx, ny, nz = x / np.maximum(re, 0.4) + gx_ * 60, -y / np.maximum(re, 0.4) - gy_ * 60, z + 0.05
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    ndl = (nx * sun[0] + ny * sun[1] + nz * sun[2]) / nn
    lit = np.clip(ndl, 0, 1)
    spec = np.clip((nx * 0.0 + ny * sun[1] * 0.5 + nz * (sun[2] + 1) * 0.5) / nn, 0, 1) ** 40
    base = np.array([0.62, 0.68, 0.78], f32) * (0.55 + 0.8 * bm[..., None])
    surf = base * (lit ** 1.3 * 1.25 + 0.02)[..., None] + spec[..., None] * 1.5 + ((1 - z) ** 2 * lit)[..., None] * np.array([0.3, 0.5, 0.8], f32)
    a = (sm((1 - d) * rad / 1.2) * gain)[..., None]
    out = img[y0:y1, x0:x1]
    out[:] = out * (1 - a) + surf * a


# ------------------------------------------------------------------ scenes
def sc_hook(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.02 * t)
    bob = math.sin(t * 1.6) * 10 * S
    k = ease((t - 0.25) / 1.1)
    R = 300 * S
    cy = lerp(H * 0.42, H * 0.5, k) + bob * k
    draw_saturn(img, W / 2, cy, R, math.radians(20), math.radians(-14), 0.6 + 0.04 * t)
    return water(img, H * 0.5 + 0.12 * R, t, k)


def sc_rings(t, d, c, tg):
    img = sky(tg, 0.85)
    k = ease((t - c[1] + 0.6) / 2.2)
    inc = math.radians(lerp(22, 0.0, k))
    zoom = ease((t - c[2] + 0.1) / 1.2)
    R = 300 * S * (1 + 2.6 * zoom)
    cx = W / 2 + zoom * 1.6 * 300 * S * 1.95
    draw_saturn(img, cx, H * 0.46, R, inc, math.radians(-8 * (1 - k)), 0.62 + 0.04 * t)
    return img + 3.0 * math.exp(-t / 0.12)


def sc_ice(t, d, c, tg):
    img = sky(tg, 0.6)
    draw_saturn(img, W * 0.5, H * 0.26 - 40 * S * t / d, 760 * S, math.radians(4), math.radians(-6), 0.7 + 0.02 * t, planet_gain=0.75)
    img *= 0.7
    f = 900 * S; camz = t * 2.6
    dens = 0.35 + 0.65 * ease((t - c[1] + 0.2) / 0.6)
    lay = np.zeros_like(img)
    order = np.argsort(-((PZ - camz) % 60))
    for i in order:
        zz = (PZ[i] - camz) % 60 + 0.4
        sx, sy = W / 2 + f * PX[i] / zz, H * 0.56 + f * PY[i] / zz
        rad = f * PSIZE[i] / zz
        if not (-rad * 2 < sx < W + rad * 2 and -rad * 2 < sy < H + rad * 2):
            continue
        fog = math.exp(-zz / 30)
        if rad < 2.5 * S:
            if (i % 3) / 3 < dens:
                b = (0.4 + 0.6 * ((i * 7919) % 13) / 13) * fog * dens * (1 + 0.6 * math.sin(tg * 9 + i))
                cv2.circle(lay, (int(sx), int(sy)), max(1, int(rad)), (0.9 * b, 0.95 * b, 1.0 * b), -1, cv2.LINE_AA)
        else:
            chunk(img, sx, sy, rad, i, t * 0.3 + i, SUN, fog ** 0.5)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 3 * S) * 1.5
    # the house-sized one drifts past the camera
    kk = (t - c[2] + 0.3) / 2.2
    if 0 < kk < 1.2:
        chunk(img, lerp(W * 1.25, W * 0.35, kk), H * 0.5 + 120 * S * kk, 420 * S * (0.7 + 0.5 * kk), 4242, 0.6 + kk * 0.5, SUN)
    return img + 3.0 * math.exp(-t / 0.12)


def sc_hex(t, d, c, tg):
    img = sky(tg, 0.7)
    inc = math.radians(76 + 3 * ease(t / d))
    R = (1300 + 280 * ease(t / d)) * S
    n, _, _ = axes(inc, 0)
    cy = H * 0.42 + n[1] * R
    draw_saturn(img, W / 2, cy, R, inc, 0, 0.9 + 0.12 * t, planet_gain=0.85)
    k = ease((t - c[1] + 0.1) / 0.4)
    if k > 0:
        er = 0.1094 * R * k
        px, py = W / 2, H * 0.42
        draw_earth(img, px - er, py, er, 1.0 + 0.2 * t)
        draw_earth(img, px + er, py, er, 2.6 + 0.2 * t)
    return img + 3.0 * math.exp(-t / 0.12)


def fieldpts(L, phi, lam, n, e1, e2):
    r = L * np.cos(lam) ** 2
    ca, sa = math.cos(phi), math.sin(phi)
    rad = e1 * ca + e2 * sa
    return (r * np.cos(lam))[:, None] * rad[None] + (r * np.sin(lam))[:, None] * n[None]


def sc_rain(t, d, c, tg):
    img = sky(tg, 0.85)
    R = 330 * S; cx, cy = W / 2, H * 0.45
    inc, roll = math.radians(16), math.radians(-10)
    draw_saturn(img, cx, cy, R, inc, roll, 0.7 + 0.04 * t, ring=1 - 0.15 * ease(t / d))
    n, e1, e2 = axes(inc, roll)
    lay = np.zeros_like(img)
    dens = 0.4 + 0.6 * ease(t / 2)
    rng = np.random.default_rng(3)
    for j in range(170):
        phi = rng.random() * TAU; L = 1.24 + rng.random() * 0.3; hemi = 1 if j % 2 else -1
        lamend = math.acos(math.sqrt(1 / L))
        if rng.random() > dens:
            continue
        for m in range(3):
            ph = (t * 0.35 + rng.random() + m / 3) % 1
            lam = np.linspace(max(0, ph - 0.3), ph, 12) * lamend * hemi
            p = fieldpts(L, phi, lam, n, e1, e2)
            sx = cx + p[:, 0] * R; sy = cy - p[:, 1] * R
            dd = p[:, 0] ** 2 + p[:, 1] ** 2
            vis = (dd > 1) | (p[:, 2] > 0)
            if not vis.all():
                continue
            b = 0.42 * (1 - ph * 0.3)
            cv2.polylines(lay, [np.stack([sx, sy], 1).astype(np.int32)], False, (0.3 * b, 0.45 * b, 0.8 * b), 1, cv2.LINE_AA)
            cv2.circle(lay, (int(sx[-1]), int(sy[-1])), max(1, int(2 * S)), (0.9 * b, 1.1 * b, 1.6 * b), -1, cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 5 * S) * 1.8
    return img


def sc_gone(t, d, c, tg):
    img = sky(tg, 0.85)
    fr = lerp(1.2, 2.4, ease((t - 0.3) / (c[1] + 0.6)))
    draw_saturn(img, W / 2, H * 0.45, 330 * S, math.radians(16), math.radians(-10), 0.72 + 0.04 * t, fade_r=fr)
    return img


def sc_now(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.01 * t)
    k = ease(t / 0.5)
    R = (330 - 30 * ease(t / d)) * S
    draw_saturn(img, W / 2, H * 0.44, R, math.radians(lerp(16, 20, ease(t / d))), math.radians(lerp(-10, -14, ease(t / d))), 0.75 + 0.04 * t, ring=k)
    return img + 2.5 * math.exp(-t / 0.15)


RENDER = dict(hook=sc_hook, rings=sc_rings, ice=sc_ice, hex=sc_hex, rain=sc_rain, gone=sc_gone, now=sc_now)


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

HL = {"SATURN", "FLOAT", "BATHTUB", "RINGS", "THOUSAND", "TEN", "METERS", "THICK", "ICE", "SAND", "HOUSES", "SIX-SIDED", "STORM",
      "TWO", "EARTHS", "FALLING", "RAINING", "GONE", "HUNDRED", "MILLION", "MOMENT", "HERE"}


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

    def big(s, y, sz, col=(255, 255, 255), sw=8, x=W / 2, anchor="mm"):
        dr.text((x, y * S), s, font=font(sz), anchor=anchor, fill=col, stroke_width=int(sw * S), stroke_fill=(0, 0, 0))
    hk, rg, ic, hx, rn, gn, nw = (SC[n] for n in ("hook", "rings", "ice", "hex", "rain", "gone", "now"))
    if tg < rg["start"]:
        big("SATURN", 200, 130, (255, 205, 120), 11)
        if tg > hk["cl"][0] + 0.9:
            big("WOULD FLOAT", 320, 80)
            big("DENSITY 0.69 g/cm³  <  WATER 1.00", 405, 40, (170, 220, 255), 6)
    elif tg < ic["start"]:
        if tg > rg["cl"][0] + 0.5 and tg < rg["cl"][2] - 0.2:
            w = 280000 * ease((tg - rg["cl"][0] - 0.5) / 1.6)
            big(f"{w:,.0f} KM WIDE", 220, 96, (255, 205, 120), 10)
        if tg > rg["cl"][2]:
            big("~10 M", 200, 160, (255, 205, 120), 13); big("THICK", 330, 80)
    elif tg < hx["start"]:
        if tg > ic["cl"][1] and tg < ic["cl"][2]:
            big("SAND-SIZED", 220, 96, (200, 230, 255), 10)
        elif tg >= ic["cl"][2]:
            big("HOUSE-SIZED", 220, 96, (200, 230, 255), 10)
        else:
            big("PURE ICE", 220, 96, (200, 230, 255), 10)
    elif tg < rn["start"]:
        big("HEXAGON STORM", 200, 90, (255, 205, 120), 10)
        if tg > hx["cl"][1]:
            big("2 EARTHS WIDE", 300, 66, (150, 210, 255))
    elif tg < gn["start"]:
        if tg > rn["cl"][0] + 0.3:
            big("RING RAIN", 220, 110, (150, 210, 255), 11)
    elif tg < nw["start"]:
        if tg < gn["cl"][1]:
            big("100–300", 200, 130, (255, 205, 120), 11); big("MILLION YEARS", 310, 70)
        else:
            big("GONE.", 240, 150, (255, 255, 255), 12)
    else:
        if tg > nw["cl"][1]:
            big("LUCKY TIMING", 220, 100, (255, 205, 120), 10)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("gone",):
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
