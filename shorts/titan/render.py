"""'Titan' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Hazy orange Titan in front of Saturn, methane rain on a methane lake, the Huygens descent and touchdown,
NASA's Dragonfly drone over the dunes, and a person flying on strapped-on wings.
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


def make_titan(h=1024, w=2048):
    n1 = fbm(h, w, 6, 3, 7, 0.55, seed=301, wrap_x=True); n2 = fbm(h, w, 40, 20, 4, 0.55, seed=302, wrap_x=True)
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * 180
    col = np.array([0.8, 0.42, 0.1], f32) * (0.88 + 0.2 * n1[..., None]) * (0.95 + 0.1 * n2[..., None])
    dunes = sm((25 - np.abs(lat + (n1 - 0.5) * 20)) / 10) * sm((n1 - 0.45) / 0.1)
    col *= (1 - 0.12 * dunes)[..., None]
    band = 0.04 * np.sin(np.radians(lat) * 9)
    return (col * (1 + band[..., None])).astype(f32)


def make_satb(h=1024, w=2048):
    lat = (0.5 - (np.arange(h) + 0.5) / h)
    p = cv2.resize(np.random.default_rng(311).random((1, 60)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    n1 = fbm(h, w, 12, 6, 5, 0.5, seed=312, wrap_x=True)
    base = np.array([0.86, 0.74, 0.52], f32) * (1 + (p[:, None] - 0.5) * 0.25 + (n1 - 0.5) * 0.05)[..., None]
    pole = sm((np.abs(lat[:, None]) * 180 - 60) / 15)[..., None]
    return (base * (1 - pole * 0.35) + np.array([0.55, 0.6, 0.62], f32) * pole * 0.35).astype(f32)


def make_ring(n=8192):
    r = np.linspace(1.20, 2.33, n)
    rng = np.random.default_rng(321)
    fine = cv2.GaussianBlur(rng.random((1, n)).astype(f32), (0, 0), 6)[0]
    fine = (fine - fine.min()) / (fine.max() - fine.min() + 1e-6)
    op = np.zeros(n)
    op += 0.25 * sm((r - 1.24) / 0.05) * sm((1.52 - r) / 0.02)
    op += 0.85 * sm((r - 1.53) / 0.02) * sm((1.95 - r) / 0.01)
    op += 0.6 * sm((r - 2.03) / 0.01) * sm((2.27 - r) / 0.01)
    op *= 0.75 + 0.5 * fine
    op *= 1 - 0.8 * np.exp(-((r - 2.21) / 0.004) ** 2)
    c = np.stack([0.85 + 0.1 * fine, 0.76 + 0.08 * fine, 0.6 + 0.05 * fine], 1)
    return np.clip(op, 0, 0.95).astype(f32), c.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=141), "tit": make_titan(), "satb": make_satb()}
    A["rop"], A["rcol"] = make_ring()
    rng = np.random.default_rng(331)
    r1 = rng.random(8192).astype(f32)
    A["ridge"] = np.stack([cv2.GaussianBlur(np.tile(rng.random((1, 8192)).astype(f32), (1, 1)), (0, 0), s)[0] for s in (60, 25, 10, 4)])
    A["flow"] = fbm(1024, 1024, 4, 6, 7, 0.58, seed=332, wrap_x=True)
    w_ = (np.sin(np.pi * (np.arange(1024) + 0.5) / 1024) ** 2).astype(f32)[:, None]
    A["flow"] = A["flow"] * w_ + np.roll(A["flow"], 512, 0) * (1 - w_)
    A["gnd"] = fbm(HH, HW, 14, 40, 6, 0.6, seed=333)
    A["rip"] = fbm(HH, HW, 60, 6, 4, 0.6, seed=334)
    A["peb"] = rng.random((1400, 4)).astype(f32)
    A["rain"] = rng.random((500, 3)).astype(f32)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.55, 0.3, 0.78]); SUN /= np.linalg.norm(SUN)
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
RID = (A["ridge"] - A["ridge"].mean(1, keepdims=True)) / A["ridge"].std(1, keepdims=True)
HOR = np.array([0.8, 0.44, 0.15], f32)
TOP = np.array([0.1, 0.04, 0.012], f32)


def body(img, cx, cy, R, tex, rot, inc=0.35, roll=0.0, sun=SUN, gain=1.0, haze=0.0, hcol=(0.9, 0.55, 0.2), blue=0.0):
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * 1.15 + 4, R * 1.15 + 4)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    out = img[y0:y1, x0:x1]
    d2 = x * x + y * y; d = np.sqrt(d2); z = np.sqrt(np.clip(1 - d2, 0, 1))
    a = np.clip((1 - d) * R + 0.5, 0, 1)
    ndl = x * sun[0] + y * sun[1] + z * sun[2]
    if (a > 0).any():
        qn = x * n[0] + y * n[1] + z * n[2]
        q1 = x * e1[0] + y * e1[1] + z * e1[2]; q2 = x * e2[0] + y * e2[1] + z * e2[2]
        lat = np.arcsin(np.clip(qn, -1, 1)); lon = np.arctan2(q2, q1) + rot
        th, tw = A[tex].shape[:2]
        mx = ((lon / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
        col = cv2.remap(A[tex], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        lit = np.clip(ndl + 0.12 * haze, 0, 1) ** 0.75
        surf = col ** 1.25 * (lit * 1.15 * (0.7 + 0.3 * z ** 0.4) + 0.01)[..., None] * gain
        surf += ((1 - z) ** 2.5 * sm((ndl + 0.35) / 0.6) * haze)[..., None] * np.array(hcol, f32) * 0.6
        out[:] = out * (1 - a[..., None]) + surf * a[..., None]
    nl = (x * sun[0] + y * sun[1]) / np.maximum(d, 1e-3)
    fs = sm((nl + 0.6) / 0.9) + 0.05
    if haze > 0:
        rim = np.exp(-np.maximum(d - 1, 0) / 0.03) * (d >= 0.995) * fs
        out += (rim * haze * 0.6)[..., None] * np.array(hcol, f32)
    if blue > 0:
        bl = np.exp(-((d - 1.045) / 0.006) ** 2) * fs
        out += (bl * blue)[..., None] * np.array([0.35, 0.6, 1.0], f32)


def ridge(xs, k):
    i = (xs % 8192)
    return np.interp(i, np.arange(8192), RID[k], period=8192)


def landscape(t, hz, camx, mode="lake", rain=0.0, sunx=0.68):
    y = _hy / HH
    g = np.clip(y / hz, 0, 1) ** 1.6
    img = TOP * (1 - g[..., None]) + HOR * g[..., None]
    img += (np.exp(-(((_hx - sunx * HW) / (0.35 * HW)) ** 2 + ((_hy - 0.3 * HH) / (0.25 * HH)) ** 2)) * 0.35)[..., None] * np.array([1.0, 0.75, 0.45], f32)
    hzp = hz * HH
    xs = np.arange(HW, dtype=f32)
    for k, (par, amp, fog) in enumerate([(0.15, 0.045, 0.6), (0.4, 0.07, 0.35), (0.8, 0.1, 0.12)]):
        X = xs + camx * par + k * 2000
        hgt = amp * HH * (0.45 + 0.35 * np.tanh(0.7 * ridge(X / 3, 0) + 0.35 * ridge(X, 1) + 0.15 * ridge(X * 2, 2)))
        top = hzp - hgt + k * 4
        m = np.clip((_hy - top[None, :]) + 0.5, 0, 1) * (_hy < hzp + 2)
        colh = np.array([0.12, 0.055, 0.02], f32) * (1 - fog) + HOR * 0.85 * fog
        img = img * (1 - m[..., None]) + colh * m[..., None]
    below = _hy >= hzp
    dz = np.maximum(_hy - hzp, 0) / HH
    if mode == "lake":
        ry = np.clip(2 * hzp - _hy + (A["rip"] - 0.5) * 30 * dz * 4, 0, HH - 1).astype(f32)
        rx = (_hx + (A["rip"] - 0.5) * 40 * (0.2 + dz * 3)).astype(f32)
        refl = cv2.remap(img, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        lake = refl * np.array([0.55, 0.45, 0.38], f32) * (0.75 - 0.5 * np.clip(dz * 2, 0, 1))[..., None] + np.array([0.04, 0.02, 0.01], f32)
        glint = np.clip((A["rip"] - 0.62) * 6, 0, 1) * np.exp(-((_hx - sunx * HW) / (0.25 * HW)) ** 2) * np.exp(-dz / 0.15) * 0.6
        lake += glint[..., None] * np.array([1.0, 0.75, 0.45], f32)
        img = np.where(below[..., None], lake, img)
        if rain > 0:
            lay = np.zeros((HH, HW), f32)
            for i, (a_, b_, c_) in enumerate(A["rain"][:120].tolist()):
                ph = (t * 0.9 + c_) % 1
                yy = hzp + (b_ ** 1.5) * (HH - hzp)
                xx = (a_ * HW * 1.3 - camx * (0.3 + b_)) % HW
                r_ = (6 + 60 * ph) * (0.3 + b_ * 1.5)
                cv2.ellipse(lay, (int(xx), int(yy)), (int(r_), max(1, int(r_ * 0.18))), 0, 0, 360, float((1 - ph) * 0.5), 1, cv2.LINE_AA)
            img += (lay * rain)[..., None] * np.array([1.0, 0.75, 0.5], f32)
    elif mode == "dune":
        dd = np.maximum(_hy - hzp, 1.0)
        u = ((_hx - HW / 2) / dd * 40 + camx * 1.2).astype(f32)
        v = (8000 / dd).astype(f32)
        gn = cv2.remap(A["gnd"], (u % HW).astype(f32), (v % HH).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        stripe = 0.5 + 0.5 * np.sin(v * 0.06 + u * 0.004 + gn * 5)
        gcol = np.array([0.42, 0.24, 0.1], f32) * (0.55 + 0.6 * stripe[..., None]) * (0.8 + 0.4 * gn[..., None])
        fogk = np.exp(-dz / 0.045)[..., None]
        gcol = gcol * (1 - fogk * 0.6) + HOR * 0.85 * fogk * 0.6
        img = np.where(below[..., None], gcol, img)
    elif mode == "peb":
        gcol = np.array([0.3, 0.17, 0.07], f32) * (0.75 + 0.5 * A["gnd"][..., None])
        fogk = np.exp(-dz / 0.06)[..., None]
        gcol = gcol * (1 - fogk * 0.7) + HOR * 0.8 * fogk * 0.7
        img = np.where(below[..., None], gcol, img)
        lay = np.zeros((HH, HW, 3), f32)
        for a_, b_, c_, d_ in A["peb"][:800].tolist():
            yy = hzp + (b_ ** 2.2) * (HH - hzp) * 1.05
            sz = (2 + 90 * ((yy - hzp) / (HH - hzp)) ** 1.3) * (0.4 + 0.8 * c_)
            xx = a_ * HW
            cv2.ellipse(lay, (int(xx), int(yy + sz * 0.25)), (int(sz * 1.1), max(1, int(sz * 0.35))), 0, 0, 360, (-0.18, -0.12, -0.07), -1, cv2.LINE_AA)
            sh = 0.5 + 0.5 * d_
            cv2.ellipse(lay, (int(xx), int(yy)), (int(sz), max(1, int(sz * 0.55))), 0, 0, 360, (0.55 * sh, 0.38 * sh, 0.24 * sh), -1, cv2.LINE_AA)
            cv2.ellipse(lay, (int(xx - sz * 0.25), int(yy - sz * 0.18)), (max(1, int(sz * 0.4)), max(1, int(sz * 0.18))), 0, 0, 360, (0.25 * sh, 0.2 * sh, 0.15 * sh), -1, cv2.LINE_AA)
        msk = (np.abs(lay).sum(2) > 0)[..., None]
        img = np.where(msk, np.where(lay > 0, lay, img + lay), img)
    if rain > 0:
        lay = np.zeros((HH, HW), f32)
        for a_, b_, c_ in A["rain"].tolist():
            yy = ((b_ + t * (0.35 + 0.25 * c_)) % 1) * HH * 1.1 - 40
            xx = (a_ * HW + yy * 0.12) % HW
            L = 18 + 30 * c_
            cv2.line(lay, (int(xx), int(yy)), (int(xx + L * 0.12), int(yy + L)), float(0.25 + 0.35 * c_), 2, cv2.LINE_AA)
        img += (lay * rain * 0.8)[..., None] * np.array([1.0, 0.82, 0.6], f32)
    return img


def up(img):
    return cv2.resize(np.clip(img, 0, None) ** 1.2 * 1.15, (W, H), interpolation=cv2.INTER_CUBIC)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1 + 0.02 * t)
    sat_sun = np.array([-0.7, 0.25, 0.65]); sat_sun /= np.linalg.norm(sat_sun)
    draw_saturn(img, W * 0.84, H * 0.31, 240 * S, 0.3, -0.3, 0.2 * t, sun=sat_sun, tex="satb", halo_k=0.3)
    R = lerp(330, 410, ease(t / 3.3)) * S
    body(img, W * 0.45, H * 0.5, R, "tit", 0.4 + 0.05 * t, sun=sat_sun, gain=0.85, haze=0.8, hcol=(0.85, 0.45, 0.12), blue=0.7 * ease((t - c[1]) / 0.6) + 0.25)
    return img


def chute(lay, cx, cy, sw):
    """Huygens under its parachute (half-res coords)."""
    pc = (cx + sw * 120, cy - 300)
    pts = []
    for a in np.linspace(math.pi, 0, 40):
        pts.append((pc[0] + 180 * math.cos(a), pc[1] - 110 * math.sin(a)))
    pts += [(pc[0] + 150, pc[1] + 18), (pc[0] - 150, pc[1] + 18)]
    cv2.fillPoly(lay, [np.array(pts, np.int32)], (0.9, 0.85, 0.8), cv2.LINE_AA)
    for k in range(-3, 4, 2):
        a0 = math.pi / 2 + k * 0.22
        q = [(pc[0] + 180 * math.cos(a0 + da) * 0.98, pc[1] - 110 * math.sin(a0 + da) * 0.98) for da in np.linspace(-0.1, 0.1, 6)]
        q += [(pc[0] + 150 * math.cos(a0) * 0.85 + 12, pc[1] + 18), (pc[0] + 150 * math.cos(a0) * 0.85 - 12, pc[1] + 18)]
        cv2.fillPoly(lay, [np.array(q, np.int32)], (0.85, 0.35, 0.12), cv2.LINE_AA)
    for xo in (-150, -60, 60, 150):
        cv2.line(lay, (int(pc[0] + xo), int(pc[1] + 18)), (int(cx), int(cy - 20)), (0.5, 0.45, 0.4), 2, cv2.LINE_AA)
    probe(lay, cx, cy, 1.0)


def probe(lay, cx, cy, s):
    cv2.ellipse(lay, (int(cx), int(cy)), (int(70 * s), int(22 * s)), 0, 0, 360, (0.55, 0.52, 0.5), -1, cv2.LINE_AA)
    cv2.ellipse(lay, (int(cx), int(cy - 6 * s)), (int(52 * s), int(38 * s)), 0, 180, 360, (0.78, 0.75, 0.72), -1, cv2.LINE_AA)
    cv2.ellipse(lay, (int(cx - 14 * s), int(cy - 24 * s)), (int(16 * s), int(8 * s)), 0, 0, 360, (1.0, 0.98, 0.95), -1, cv2.LINE_AA)
    cv2.ellipse(lay, (int(cx), int(cy + 6 * s)), (int(70 * s), int(10 * s)), 0, 0, 180, (0.3, 0.28, 0.27), -1, cv2.LINE_AA)


def sc_huygens(t, d, c, tg):
    land = c[1] + 0.05
    if t < land:
        k = t / land
        y = _hy / HH
        img = TOP * (1 - y[..., None]) * 0.6 + HOR * (0.4 + 0.6 * y[..., None]) * 0.8
        fl = cv2.remap(A["flow"], (_hx * 0.7 % 1024).astype(f32), ((_hy * 0.7 + t * 260) % 1024).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        img = img * (0.45 + 1.0 * fl[..., None]) * 0.8
        gk = sm((y - (1.15 - 0.45 * k)) / 0.25)[..., None]
        img = img * (1 - gk) + np.array([0.3, 0.17, 0.07], f32) * gk
        lay = np.zeros_like(img)
        chute(lay, HW / 2 + 30 * math.sin(t * 1.3), HH * 0.5, math.sin(t * 2.1) * 0.15)
        m = (lay.sum(2) > 0)[..., None]
        img = np.where(m, lay, img)
        img = up(img)
        return img + 2.0 * math.exp(-t / 0.12)
    k = t - land
    shake = 8 * math.exp(-k / 0.25) * math.sin(k * 60)
    img = landscape(t, 0.34, 0, "peb")
    lay = np.zeros_like(img)
    probe(lay, HW / 2, HH * 0.66 + shake, 2.2)
    m = (lay.sum(2) > 0)[..., None]
    img = np.where(m, lay * np.array([1.0, 0.85, 0.7], f32), img)
    img = up(img)
    glow(img, W / 2, H * 0.62, 500 * S, (0.6, 0.38, 0.2), 0.9 * math.exp(-k / 0.8))
    return img + 1.8 * math.exp(-k / 0.1)


def drone(lay, cx, cy, t, s=1.0):
    tilt = 0.08 + 0.03 * math.sin(t * 1.7)
    def R_(pts):
        ca, sa = math.cos(tilt), math.sin(tilt)
        return np.array([(cx + (x * ca - y * sa) * s, cy + (x * sa + y * ca) * s) for x, y in pts], np.int32)
    for side, shade in ((-1, 0.55), (1, 1.0)):
        for ax in (-150, 150):
            cv2.line(lay, tuple(R_([(ax * 0.4, -20)])[0]), tuple(R_([(ax, -70 + side * 6)])[0]), (0.35 * shade, 0.33 * shade, 0.32 * shade), max(2, int(8 * s)), cv2.LINE_AA)
    cv2.fillPoly(lay, [R_([(-150, -25), (130, -25), (165, 5), (130, 35), (-150, 35), (-165, 5)])], (0.78, 0.75, 0.7), cv2.LINE_AA)
    cv2.fillPoly(lay, [R_([(-150, 12), (130, 12), (165, 5), (130, 35), (-150, 35)])], (0.45, 0.43, 0.42), cv2.LINE_AA)
    cv2.fillPoly(lay, [R_([(-230, -30), (-150, -30), (-150, 25), (-230, 25)])], (0.3, 0.28, 0.27), cv2.LINE_AA)
    for fy in (-25, -10, 5, 20):
        cv2.line(lay, tuple(R_([(-250, fy)])[0]), tuple(R_([(-210, fy)])[0]), (0.25, 0.23, 0.22), max(2, int(5 * s)), cv2.LINE_AA)
    for sx in (-90, 90):
        cv2.line(lay, tuple(R_([(sx, 35)])[0]), tuple(R_([(sx * 1.2, 75)])[0]), (0.3, 0.3, 0.3), max(2, int(6 * s)), cv2.LINE_AA)
    cv2.line(lay, tuple(R_([(-130, 75)])[0]), tuple(R_([(130, 75)])[0]), (0.3, 0.3, 0.3), max(2, int(6 * s)), cv2.LINE_AA)


def sc_drone(t, d, c, tg):
    img = landscape(t, 0.5, 260 * t, "dune")
    cx, cy = HW * 0.5 + 40 * math.sin(t * 0.8), HH * 0.4 + 14 * math.sin(t * 2.3)
    lay = np.zeros_like(img)
    drone(lay, cx, cy, t, 1.3)
    m = (lay.sum(2) > 0)[..., None]
    img = np.where(m, lay * np.array([1.0, 0.88, 0.75], f32), img)
    rot = np.zeros((HH, HW), f32)
    tilt = 0.08 + 0.03 * math.sin(t * 1.7)
    for ax in (-150, 150):
        for side in (-1, 1):
            x_, y_ = ax * 1.3, (-75 + side * 6) * 1.3
            px = cx + x_ * math.cos(tilt) - y_ * math.sin(tilt); py = cy + x_ * math.sin(tilt) + y_ * math.cos(tilt)
            cv2.ellipse(rot, (int(px), int(py)), (int(105 * 1.3), int(12 * 1.3)), math.degrees(tilt), 0, 360, 0.45 if side > 0 else 0.3, -1, cv2.LINE_AA)
    rot = cv2.GaussianBlur(rot, (0, 0), 2.5)
    img = img * (1 - rot[..., None]) + np.array([0.6, 0.58, 0.55], f32) * rot[..., None]
    img = up(img)
    return img + 1.8 * math.exp(-t / 0.12)


def flyer(lay, cx, cy, flap, s=1.0):
    """Side-on silhouette of a person gliding to the right with strapped-on wings."""
    m = np.zeros(lay.shape[:2], np.uint8)
    P = lambda x, y: (int(cx + x * s), int(cy + y * s))
    cv2.ellipse(m, P(0, 0), (int(90 * s), int(22 * s)), -6, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.circle(m, P(112, -14), int(21 * s), 255, -1, cv2.LINE_AA)
    cv2.line(m, P(80, -6), P(100, -12), 255, int(16 * s), cv2.LINE_AA)
    for dy, kk in ((0, 0), (10, 1)):
        cv2.line(m, P(-75, dy - 4), P(-150, dy + 4 + 8 * kk), 255, int(15 * s), cv2.LINE_AA)
        cv2.line(m, P(-150, dy + 4 + 8 * kk), P(-215, dy + 14 + 6 * kk), 255, int(12 * s), cv2.LINE_AA)
    for side, a in ((-1, 0.55), (1, 1.0)):
        sq = 1.0 if side > 0 else 0.5
        tipy = -230 * math.cos(flap) * sq
        arm = [(55, -8), (40, tipy * 0.5 - 8), (10, tipy)]
        wing = np.array([P(55, -8), P(40, tipy * 0.5 - 8), P(10, tipy), P(-40, tipy * 0.85 + 20 * sq), P(-60, -4)], np.int32)
        if side < 0:
            wing[:, 0] += int(20 * s)
        cv2.fillPoly(m, [wing], int(255 * a), cv2.LINE_AA)
        for (x0_, y0_), (x1_, y1_) in zip(arm[:-1], arm[1:]):
            cv2.line(m, P(x0_ + (20 if side < 0 else 0), y0_), P(x1_ + (20 if side < 0 else 0), y1_), int(255 * a), int(9 * s), cv2.LINE_AA)
    mf = m.astype(f32) / 255
    rim = np.clip(mf - cv2.GaussianBlur(mf, (0, 0), 2.5), 0, 1) * 2.0
    lay[:] = lay * (1 - mf[..., None]) + np.array([0.05, 0.025, 0.015], f32) * mf[..., None] + rim[..., None] * np.array([1.0, 0.7, 0.35], f32)


def sc_end(t, d, c, tg):
    img = landscape(t, 0.56, 40 * t, "lake", sunx=0.62)
    cx = lerp(HW * 0.3, HW * 0.58, ease(t / d) * 0.6 + 0.4 * t / d)
    cy = HH * 0.3 + 18 * math.sin(t * 1.6)
    flyer(img, cx, cy, 0.9 * math.sin(t * 4.2) + 0.25, 1.7)
    return up(img)


def sc_lakes(t, d, c, tg):
    img = landscape(t, 0.5, 60 * t, "lake", rain=1.0 - 0.6 * ease((t - c[2] + 0.2) / 0.8))
    img = up(img)
    if t > c[2] - 0.2:
        img *= 1 - 0.25 * ease((t - c[2] + 0.2) / 1.0) * np.array([1.0, 0.6, 0.2], f32)
    return img + 2.0 * math.exp(-t / 0.12)


RENDER = dict(hook=sc_hook, lakes=sc_lakes, huygens=sc_huygens, drone=sc_drone, end=sc_end)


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

HL = {"SATURN'S", "TITAN", "THICKER", "EARTH'S", "RAIN", "RIVERS", "LAKES", "LIQUID", "METHANE", "MINUS", "SEVENTY-NINE", "2005",
      "HUYGENS", "LANDED", "FARTHEST", "NASA", "NUCLEAR-POWERED", "DRONE", "ORANGE", "FLY", "WINGS", "GRAVITY", "THICK"}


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
    hk, la, hu, dn, en = (SC[n] for n in ("hook", "lakes", "huygens", "drone", "end"))
    OR, GOLD, CY, ICE = (255, 170, 80), (255, 210, 120), (140, 225, 255), (220, 235, 255)
    if tg < la["start"]:
        big("TITAN", 190, 140, OR, 12)
        if tg > hk["cl"][1]:
            big("1.5× EARTH'S AIR PRESSURE", 300, 64, GOLD)
    elif tg < hu["start"]:
        if tg < la["cl"][1]:
            if tg > la["cl"][0] + 0.3:
                big("METHANE RAIN", 190, 110, GOLD, 10)
        elif tg < la["cl"][2]:
            big("LAKES OF METHANE", 190, 96, GOLD, 10)
        else:
            v = -179 * ease((tg - la["cl"][2]) / 1.6)
            big(f"{v:.0f}°C", 210, 150, ICE, 12)
    elif tg < dn["start"]:
        big("HUYGENS · 2005", 190, 100, ICE, 10)
        if tg > hu["cl"][1] + 0.05:
            if tg < hu["cl"][2]:
                big("TOUCHDOWN", 300, 80, GOLD)
            else:
                big("FARTHEST LANDING EVER", 300, 68, GOLD)
    elif tg < en["start"]:
        big("DRAGONFLY", 190, 120, CY, 11)
        if tg > dn["cl"][0] + 1.2:
            big("NASA · NUCLEAR-POWERED", 300, 64, (255, 255, 255))
    else:
        if tg < en["cl"][1]:
            if tg > en["cl"][0] + 0.8:
                big("GRAVITY: 14% OF EARTH", 190, 74, GOLD, 9)
            if tg > en["cl"][0] + 1.8:
                big("AIR: 4× DENSER", 290, 74, CY, 9)
        else:
            big("YOU COULD FLY", 220, 120, GOLD, 12)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("drone", "end"):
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
