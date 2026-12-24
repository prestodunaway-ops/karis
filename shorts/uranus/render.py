"""'Uranus' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments.
Shares the ray-cast planet engine with the Saturn/Mars/Moon/Neptune Shorts: sideways Uranus with its narrow rings,
42-year seasons, a frost overlay, hydrogen-sulfide clouds, the giant impact and the sideways roll around the Sun.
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


def make_uranus(h=2048, w=4096):
    """Pale cyan, almost featureless: faint bands, a brighter polar hood and a few bright cloud specks."""
    rng = np.random.default_rng(101)
    lat = (0.5 - (np.arange(h) + 0.5) / h)
    p = cv2.resize(rng.random((1, 40)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    n1 = fbm(h, w, 10, 5, 6, 0.55, seed=102, wrap_x=True); n2 = fbm(h, w, 60, 30, 4, 0.5, seed=103, wrap_x=True)
    band = (p[:, None] - 0.5) * 0.07 + (n1 - 0.5) * 0.04
    col = np.array([0.60, 0.86, 0.90], f32) * (1 + band[..., None])
    hood = sm((-lat[:, None] * 180 - 45 + (n1 - 0.5) * 12) / 18)[..., None]
    col = col * (1 - hood * 0.5) + np.array([0.82, 0.95, 0.97], f32) * hood * 0.5
    spk = np.clip((n2 - 0.8) * 8, 0, 1) * sm((np.abs(lat[:, None]) * 180 - 15) / 10) * 0.6
    col = col * (1 - spk[..., None]) + np.array([0.95, 1.0, 1.0], f32) * spk[..., None]
    return col.astype(f32)


def make_rock(h=1024, w=2048):
    base = fbm(h, w, 8, 4, 7, 0.55, seed=104, wrap_x=True); fine = fbm(h, w, 40, 20, 4, 0.6, seed=105, wrap_x=True)
    return (np.array([0.5, 0.4, 0.33], f32) * (0.6 + 0.6 * base[..., None]) * (0.85 + 0.3 * fine[..., None])).astype(f32)


def make_ring(n=8192):
    """Uranus's narrow, dark rings (6, 5, 4, alpha, beta, eta, gamma, delta, epsilon), stylised radii."""
    r = np.linspace(1.20, 2.33, n)
    op = np.zeros(n)
    for rr, w_, a in [(1.60, 0.004, 0.35), (1.62, 0.004, 0.35), (1.65, 0.004, 0.4), (1.73, 0.005, 0.45), (1.78, 0.005, 0.45),
                      (1.84, 0.004, 0.3), (1.87, 0.004, 0.45), (1.9, 0.005, 0.5), (2.0, 0.014, 0.75)]:
        op += a * np.exp(-((r - rr) / w_) ** 2)
    c = np.tile(np.array([0.5, 0.52, 0.56]), (n, 1))
    return np.clip(op * 0.6, 0, 0.9).astype(f32), c.astype(f32)


def make_frost(h, w):
    n = fbm(h, w, 12, 20, 6, 0.6, seed=106)
    lay = np.zeros((h, w), f32)
    rng = np.random.default_rng(107)
    for _ in range(900):
        x, y = rng.uniform(0, w), rng.uniform(0, h); a = rng.uniform(0, TAU); L = rng.uniform(10, 60)
        for k in range(3):
            aa = a + k * math.pi / 3
            cv2.line(lay, (int(x - math.cos(aa) * L), int(y - math.sin(aa) * L)), (int(x + math.cos(aa) * L), int(y + math.sin(aa) * L)), 0.5, 1, cv2.LINE_AA)
    return np.clip(n * 0.7 + cv2.GaussianBlur(lay, (0, 0), 0.8), 0, 1.5).astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=97), "ura": make_uranus(), "rock": make_rock()}
    A["rop"], A["rcol"] = make_ring()
    A["frost"] = make_frost(H // 2, W // 2)
    A["flow"] = fbm(1024, 1024, 5, 5, 7, 0.58, seed=108, wrap_x=True)
    A["flow2"] = fbm(1024, 1024, 9, 9, 6, 0.55, seed=109, wrap_x=True)
    w_ = (np.sin(np.pi * (np.arange(1024) + 0.5) / 1024) ** 2).astype(f32)[:, None]
    for k in ("flow", "flow2"):
        A[k] = A[k] * w_ + np.roll(A[k], 512, 0) * (1 - w_)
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
TILT = math.radians(98)


def uranus(img, cx, cy, R, rot, inc=math.radians(14), roll=TILT, sun=SUN, ring=1.0, gain=1.0):
    draw_saturn(img, cx, cy, R, inc, roll, rot, sun=sun, tex="ura", ring=ring, planet_gain=gain, halo_k=0.0)
    x0, x1, y0, y1 = box(cx, cy, R * 1.12, R * 1.12)
    d = np.sqrt((XX[y0:y1, x0:x1] - cx) ** 2 + (YY[y0:y1, x0:x1] - cy) ** 2) / R
    nl = ((XX[y0:y1, x0:x1] - cx) * sun[0] - (YY[y0:y1, x0:x1] - cy) * sun[1]) / (R * np.maximum(d, 1e-3))
    img[y0:y1, x0:x1] += (np.exp(-np.abs(d - 1) / 0.02) * sm((nl + 0.3) / 0.6) * 0.5 * gain)[..., None] * np.array([0.35, 0.8, 0.95], f32)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.02 * t)
    k = (t - c[1] + 0.3) / 0.9
    tip = ease(k) + 0.06 * math.sin(min(max(k - 1, 0), 1) * math.pi) * (k > 1)
    uranus(img, W / 2, H * 0.45, 300 * S, 0.5 + 0.6 * t, roll=TILT * tip)
    return img


def sc_season(t, d, c, tg):
    img = sky(tg, 0.75)
    n, e1, e2 = axes(math.radians(8), TILT)
    k = ease((t - c[1] + 0.3) / 1.0)
    sun = n * math.cos(k * math.pi) + np.array([0, 0, 1.0]) * math.sin(k * math.pi) * 0.35
    sun = sun / np.linalg.norm(sun)
    sx = lerp(-W * 0.05, W * 1.05, k)
    glow(img, sx, H * 0.45, 140 * S, (1.0, 0.85, 0.6), 1.2); glow(img, sx, H * 0.45, 40 * S, (1.0, 0.95, 0.85), 3.0)
    uranus(img, W / 2, H * 0.45, 330 * S, 0.6 + 0.6 * t, inc=math.radians(8), sun=sun)
    return img


def sc_cold(t, d, c, tg):
    img = sky(tg, 0.7)
    uranus(img, W / 2, H * 0.47, 520 * S, 1.0 + 0.4 * t, gain=0.95)
    fr = ease((t - 0.3) / (c[1] + 1.5))
    edge = np.minimum(np.minimum(_hx, HW - _hx) / HW, np.minimum(_hy, HH - _hy) / HH * 0.56)
    fz = A["frost"] * sm((0.04 + 0.07 * fr - edge + (A["frost"] - 0.5) * 0.08) / 0.06)
    fz = cv2.resize(fz, (W, H))
    img = img * (1 - fz[..., None] * 0.6) + fz[..., None] * np.array([0.7, 0.88, 1.05], f32) * 0.6
    img *= np.array([0.92, 0.98, 1.06], f32)
    return img + 2.5 * math.exp(-t / 0.12)


HW, HH = W // 2, H // 2
_hy, _hx = np.mgrid[0:HH, 0:HW].astype(f32)


def sc_smell(t, d, c, tg):
    img = np.zeros((HH, HW, 3), f32)
    g = (_hy / HH)[..., None]
    img += np.array([0.08, 0.2, 0.26], f32) * (1 - g) + np.array([0.25, 0.5, 0.56], f32) * g
    for L in range(4):
        sc = (1.4 + L * 0.7) / S
        f1 = cv2.remap(A["flow"], (_hx * sc + t * (30 + 25 * L)).astype(f32), (_hy * sc + L * 200).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        a = sm((f1 - 0.45) / 0.2)[..., None] * (0.35 + 0.1 * L)
        img = img * (1 - a) + np.array([0.5, 0.78, 0.82], f32) * (0.55 + 0.12 * L) * a
    yel = ease((t - c[0] - 0.4) / 1.2)
    f2 = cv2.remap(A["flow2"], (_hx * 1.2 / S - t * 40).astype(f32), (_hy * 1.2 / S + t * 10).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    wisp = (sm((f2 - 0.55) / 0.15) * yel)[..., None]
    img = img * (1 - wisp * 0.65) + np.array([0.75, 0.75, 0.12], f32) * wisp * 0.65
    img = cv2.resize(img, (W, H))
    s2 = ease((t - c[1] + 0.2) / 0.5)
    if s2 > 0:
        lay = np.zeros_like(img)
        for j in range(7):
            x0 = W * (0.15 + 0.12 * j); pts = []
            for yy in np.linspace(H * 0.62, H * 0.3, 30):
                pts.append((x0 + 26 * S * math.sin(yy / (40 * S) - t * 6 + j), yy - ((t * 120 * S + j * 50 * S) % (60 * S))))
            cv2.polylines(lay, [np.array(pts, np.int32)], False, (0.35 * s2, 1.1 * s2, 0.08 * s2), max(3, int(6 * S)), cv2.LINE_AA)
        img += lay * 0.9
    return img + 2.5 * math.exp(-t / 0.12)


def sc_crash(t, d, c, tg):
    img = sky(tg, 0.85)
    cx, cy, R = W * 0.56, H * 0.5, 280 * S
    hit = c[1] + 0.15
    k = (t - hit)
    tip = ease((t - hit) / (c[2] + 0.6 - hit))
    uranus(img, cx, cy + 20 * S * math.exp(-max(k, 0) / 0.4) * (k > 0), R, 0.5 + 0.5 * t, roll=TILT * tip)
    if k < 0:
        a = ease(t / hit)
        ix, iy = lerp(W * 0.02, cx - R * 0.85, a ** 1.6), lerp(H * 0.2, cy - R * 0.68, a ** 1.6)
        draw_saturn(img, ix, iy, 120 * S, math.radians(20), 0.4, 0.3 + t, tex="rock", ring=0, halo_k=0.0)
        glow(img, ix + 60 * S, iy + 50 * S, 120 * S, (1.0, 0.5, 0.2), 0.25 * a)
    else:
        px, py = cx - R * 0.72, cy - R * 0.55
        glow(img, px, py, 160 * S, (1.0, 0.8, 0.55), 6.0 * math.exp(-k / 0.18))
        glow(img, px, py, 60 * S, (1.0, 0.95, 0.85), 6.0 * math.exp(-k / 0.1))
        lay = np.zeros_like(img)
        rr = int((60 + 1400 * (1 - math.exp(-k / 0.6))) * S)
        b = math.exp(-k / 0.7)
        cv2.circle(lay, (int(px), int(py)), rr, (1.0 * b, 0.7 * b, 0.45 * b), max(3, int(12 * S)), cv2.LINE_AA)
        rng = np.random.default_rng(21)
        for i in range(120):
            a = rng.uniform(-2.6, 1.2); v = rng.uniform(200, 900) * S
            x = px + math.cos(a) * v * k; y = py + math.sin(a) * v * k + 90 * S * k * k
            cv2.circle(lay, (int(x), int(y)), max(1, int(rng.uniform(2, 7) * S)), (1.2 * b, 0.6 * b, 0.3 * b), -1, cv2.LINE_AA)
        img += lay + cv2.GaussianBlur(lay, (0, 0), 8 * S) * 0.8
    return img


def end_k(tg):
    s = SC["end"]
    return (tg - s["start"]) / (s["end"] - s["start"])


def sc_end(t, d, c, tg):
    img = sky(tg, 0.7)
    cx, cy = W / 2, H * 0.44
    glow(img, cx, cy, 22 * S, (1.0, 0.85, 0.6), 5.0); glow(img, cx, cy, 80 * S, (1.0, 0.7, 0.4), 0.5)
    lay = np.zeros_like(img)
    cv2.ellipse(lay, (int(cx), int(cy)), (int(430 * S), int(215 * S)), 0, 0, 360, (0.25, 0.45, 0.55), max(1, int(2 * S)), cv2.LINE_AA)
    k = end_k(tg)
    a0 = 110 + 150 * k
    cv2.ellipse(lay, (int(cx), int(cy)), (int(430 * S), int(215 * S)), 0, 110, a0, (0.4, 0.9, 1.1), max(3, int(6 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 6 * S) * 0.6
    a = math.radians(a0)
    ux, uy = cx + math.cos(a) * 430 * S, cy + math.sin(a) * 215 * S
    sd = np.array([cx - ux, -(cy - uy), 260 * S]); sd /= np.linalg.norm(sd)
    uranus(img, ux, uy, (62 + 28 * math.sin(a)) * S, 0.5 + 3.0 * t, inc=math.radians(10), sun=sd, gain=1.2)
    return img


RENDER = dict(hook=sc_hook, season=sc_season, cold=sc_cold, smell=sc_smell, crash=sc_crash, end=sc_end)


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

HL = {"URANUS", "SIDE", "TIPPED", "FORTY-TWO", "SUNLIGHT", "DARKNESS", "COLDEST", "MINUS", "TWO", "HUNDRED", "TWENTY-FOUR", "HYDROGEN",
      "SULFIDE", "ROTTEN", "EGGS", "EARTH", "SLAMMED", "KNOCKED", "ROLLING", "BOWLING", "BALL"}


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
    hk, se, co, smc, cr, en = (SC[n] for n in ("hook", "season", "cold", "smell", "crash", "end"))
    CY, GOLD, RED, GRN = (140, 235, 245), (255, 205, 120), (255, 120, 90), (190, 230, 90)
    if tg < se["start"]:
        big("URANUS", 190, 130, CY, 12)
        if tg > hk["cl"][1]:
            big("TILTED 98°", 300, 80, GOLD)
    elif tg < co["start"]:
        if tg < se["cl"][1] - 0.1:
            if tg > se["cl"][0] + 0.5:
                big("42 YEARS", 190, 120, GOLD, 11); big("OF DAYLIGHT", 300, 70)
        else:
            big("42 YEARS", 190, 120, (170, 190, 255), 11); big("OF NIGHT", 300, 70)
    elif tg < smc["start"]:
        big("COLDEST PLANET", 180, 80, CY, 9)
        v = -224 * ease((tg - co["cl"][1] + 0.3) / 2.2)
        if tg > co["cl"][1] - 0.3:
            big(f"{v:.0f}°C", 300, 140, (200, 235, 255), 12)
    elif tg < cr["start"]:
        if tg > smc["cl"][0] + 0.5:
            big("H₂S", 200, 150, GRN, 12)
        if tg > smc["cl"][1]:
            big("= ROTTEN EGGS 🥚" if False else "= ROTTEN EGGS", 320, 80, (255, 255, 255))
    elif tg < en["start"]:
        if tg < cr["cl"][1] + 0.15:
            if tg > cr["cl"][0] + 0.6:
                big("EARTH-SIZED IMPACT", 190, 76, RED)
        elif tg > cr["cl"][2]:
            big("KNOCKED OVER", 190, 100, GOLD, 10)
    else:
        if tg > en["cl"][1] + 0.4:
            big("ROLLING SIDEWAYS", 190, 90, CY, 10)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("season", "end"):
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
