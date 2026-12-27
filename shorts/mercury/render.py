"""'Mercury' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Cratered Mercury by the Sun with day/year dials, the hot/cold terminator, ice in shadowed polar craters,
the shrinking planet with its huge iron core, and the Sun that rises, stops and goes back.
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


def make_mercury(h=2048, w=4096):
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=601, wrap_x=True); n2 = fbm(h, w, 60, 30, 5, 0.6, seed=602, wrap_x=True)
    hm = craters(h, w, 900, 603, 6, 140) + craters(h, w, 2500, 604, 2, 12)
    gy = cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3); gx = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3)
    shade = np.clip(1.0 - 0.9 * (gx * 0.6 + gy * 0.4), 0.4, 1.6)
    base = 0.5 * (0.8 + 0.35 * n1) * (0.92 + 0.16 * n2)
    col = np.stack([base, base * 0.96, base * 0.92], -1) * shade[..., None]
    return col.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=171), "mer": make_mercury()}
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    A["rock"] = fbm(1024, 1024, 12, 12, 6, 0.6, seed=611)
    g = craters(HH, HW, 260, 612, 8, 120, wrap=False) + craters(HH, HW, 1500, 613, 2, 10, wrap=False)
    A["ground"] = g.astype(f32)
    A["gtex"] = fbm(HH, HW, 30, 50, 6, 0.6, seed=614)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.75, 0.25, 0.6]); SUN /= np.linalg.norm(SUN)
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


def body(img, cx, cy, R, tex, rot, inc=0.2, roll=0.0, sun=SUN, gain=1.0, heat=0.0, cold=0.0):
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * 1.12 + 4, R * 1.12 + 4)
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
        lit = np.clip(ndl, 0, 1) ** 0.8
        surf = col * (lit * 0.85 + 0.004)[..., None] * gain
        if heat > 0:
            surf += (np.clip(ndl, 0, 1) ** 1.5 * heat)[..., None] * np.array([0.9, 0.3, 0.05], f32)
        if cold > 0:
            surf += (np.clip(-ndl + 0.1, 0, 1) ** 0.7 * cold)[..., None] * np.array([0.05, 0.18, 0.45], f32)
        out[:] = out * (1 - a[..., None]) + surf * a[..., None]


def sun_disc(img, x, y, r, amp=1.0):
    glow(img, x, y, r * 3.5, (1.0, 0.6, 0.25), 0.12 * amp)
    glow(img, x, y, r * 1.5, (1.0, 0.8, 0.5), 0.6 * amp)
    x0, x1, y0, y1 = box(x, y, r + 3, r + 3)
    if x1 > x0 and y1 > y0:
        dd = np.sqrt((XX[y0:y1, x0:x1] - x) ** 2 + (YY[y0:y1, x0:x1] - y) ** 2) / r
        a = np.clip((1 - dd) * r + 0.5, 0, 1)
        limb = (0.55 + 0.45 * np.sqrt(np.clip(1 - dd * dd, 0, 1)))
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a[..., None]) + (limb[..., None] * np.array([3.2, 2.6, 1.9], f32) * amp) * a[..., None]


def dial(img, cx, cy, r, frac, col):
    lay = np.zeros_like(img)
    cv2.circle(lay, (int(cx), int(cy)), int(r), (0.25, 0.25, 0.28), max(3, int(8 * S)), cv2.LINE_AA)
    if frac > 0:
        cv2.ellipse(lay, (int(cx), int(cy)), (int(r), int(r)), -90, 0, 360 * min(frac, 1.0), col, max(4, int(14 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 8 * S) * 0.6


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.7, zoom=1 + 0.015 * t)
    sun_disc(img, W * 0.08, H * 0.1, 260 * S, 0.9)
    R = lerp(330, 380, ease(t / 3.5)) * S
    body(img, W * 0.55, H * 0.42, R, "mer", 0.5 + 0.06 * t)
    k = ease((t - c[1] - 0.2) / 0.4)
    if k > 0:
        fy = (t - c[1] - 0.2) / 2.0
        dial(img, W * 0.3, 1060 * S, 95 * S * k, fy * 2, (0.4, 0.8, 1.2))
        dial(img, W * 0.7, 1060 * S, 95 * S * k, fy, (1.4, 0.7, 0.2))
    return img


def sc_temp(t, d, c, tg):
    img = sky(tg, 0.6)
    sun_disc(img, -W * 0.1, H * 0.42, 380 * S, 1.0)
    sun = np.array([-1.0, 0.0, 0.08]); sun /= np.linalg.norm(sun)
    R = 620 * S
    hk = 0.7 * ease(t / 1.2); ck = 0.5 * ease((t - c[1] + 0.2) / 0.8)
    body(img, W * 0.62, H * 0.47, R, "mer", 1.3 + 0.03 * t, sun=sun, heat=hk, cold=ck)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_ice(t, d, c, tg):
    k = 1 + 0.06 * t
    xx = (_hx - HW / 2) / k; yy = (_hy - HH * 0.48) / k
    dd = np.sqrt(xx * xx + (yy * 1.25) ** 2) / (0.42 * HW)
    gx_ = cv2.resize(A["gtex"], (HW, HH))
    ground = (0.17 * (0.8 + 0.4 * gx_))[..., None] * np.array([1.0, 0.97, 0.93], f32)
    gy = cv2.Sobel(A["ground"], cv2.CV_32F, 0, 1, ksize=3); gxs = cv2.Sobel(A["ground"], cv2.CV_32F, 1, 0, ksize=3)
    ground *= np.clip(1 - 1.2 * (gxs * 0.9 + gy * 0.2), 0.2, 1.8)[..., None]
    rim = np.exp(-((dd - 1) / 0.05) ** 2)
    ang = np.arctan2(yy, xx)
    rimlit = rim * np.clip(-np.cos(ang - 0.1), 0, 1) * 1.6
    inside = sm((1 - dd) / 0.03)
    shadow = inside * sm((xx / (0.42 * HW) + 0.55 - 0.35 * (1 - (yy / (0.34 * HW)) ** 2).clip(0, 1)) / 0.08)
    img = ground * (1 - inside[..., None] * 0.3)
    img += rimlit[..., None] * np.array([1.0, 0.95, 0.85], f32) * 0.4
    img *= (1 - shadow * 0.97)[..., None]
    ice = shadow * sm((A["gtex"] - 0.6) / 0.06) * 0.5 * sm((0.8 - dd) / 0.2)
    gl = ease((t - 0.8) / 1.5)
    img += (cv2.GaussianBlur(ice, (0, 0), 2) * gl * 0.3)[..., None] * np.array([0.45, 0.7, 1.0], f32)
    img += (cv2.GaussianBlur(ice, (0, 0), 10) * gl * 0.35)[..., None] * np.array([0.3, 0.55, 1.0], f32)
    img *= 1 - 0.85 * sm((_hy / HH - 0.0) * 0 + (0.1 - _hy / HH) / 0.1)[..., None]
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    return img + 1.8 * math.exp(-t / 0.12)


def cutaway(img, cx, cy, R, a0, a1, cool):
    x0, x1, y0, y1 = box(cx, cy, R * 1.1 + 4, R * 1.1 + 4)
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    d = np.sqrt(x * x + y * y); ang = np.arctan2(y, x)
    wm = np.clip(np.minimum((ang - a0) * d * R, (a1 - ang) * d * R) + 0.5, 0, 1)
    disc = np.clip((1 - d) * R + 0.5, 0, 1) * wm
    if not (disc > 0).any():
        return
    rk = cv2.resize(A["rock"], (x1 - x0, y1 - y0))
    crust = np.array([0.45, 0.42, 0.4], f32) * (0.8 + 0.4 * rk[..., None])
    mant = np.array([0.42, 0.3, 0.22], f32) * (0.7 + 0.5 * rk[..., None])
    hot = np.array([1.5, 0.5, 0.1], f32) * (1 - d[..., None] / 0.85 * 0.5)
    cold = np.array([0.3, 0.28, 0.27], f32) * (0.8 + 0.3 * rk[..., None])
    core = hot * (1 - cool) + cold * cool
    col = np.where((d > 0.96)[..., None], crust, np.where((d > 0.85)[..., None], mant, core))
    for r_ in (0.96, 0.85):
        col *= (1 - 0.5 * np.exp(-((d - r_) * R / (2 * S)) ** 2))[..., None]
    out = img[y0:y1, x0:x1]
    out[:] = out * (1 - disc[..., None]) + col * disc[..., None]


def sc_shrink(t, d, c, tg):
    img = sky(tg, 0.7)
    sun_disc(img, W * 0.05, H * 0.08, 220 * S, 0.8)
    s = 1 - 0.07 * ease((t - 0.4) / 2.5)
    R0_ = 430 * S
    cx, cy = W * 0.5, H * 0.46
    lay = np.zeros_like(img)
    for a in range(0, 360, 6):
        cv2.ellipse(lay, (int(cx), int(cy)), (int(R0_), int(R0_)), 0, a, a + 3, (0.4, 0.7, 1.0), max(2, int(4 * S)), cv2.LINE_AA)
    img += lay * ease((t - 0.3) / 0.5)
    body(img, cx, cy, R0_ * s, "mer", 0.9 + 0.05 * t)
    k = ease((t - c[1] + 0.3) / 0.7)
    if k > 0:
        cutaway(img, cx, cy, R0_ * s, math.radians(-20), math.radians(-20 + 100 * k), ease((t - c[1]) / 2.0) * 0.8)
    return img + 1.8 * math.exp(-t / 0.12)


def sun_y(t, c):
    """Rise, stop, back down a little (the end shot's apparent retrograde Sun)."""
    t1, t2 = c[1] + 0.1, c[2] + 0.2
    if t < t1:
        return lerp(0.0, 1.0, ease(t / t1))
    if t < t2:
        return 1.0
    return 1.0 - 0.55 * ease((t - t2) / 1.2)


def sc_end(t, d, c, tg):
    hz = 0.6
    img = sky(tg, 0.75)
    sh = sun_y(t, c)
    r = 260 * S
    sy = hz * H + r * 1.1 - sh * r * 2.0
    sun_disc(img, W * 0.5, sy, r, 1.0)
    dz = np.maximum(_hy - hz * HH, 1.0)
    u = ((_hx - HW / 2) / dz * 30).astype(f32); v = (32400 / dz).astype(f32)
    g = cv2.remap(A["ground"], (u % HW).astype(f32), (v % HH).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gt = cv2.remap(A["gtex"], (u % HW).astype(f32), (v % HH).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gv = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    lit = np.clip(0.6 - 2.5 * gv, 0, 2.5) * (0.15 + 0.85 * sh) * (0.7 + 0.5 * gt)
    ground = lit[..., None] * np.array([0.32, 0.29, 0.26], f32)
    ground += (np.exp(-np.abs(_hx - HW / 2) / (HW * 0.3)) * np.exp(-(dz / HH) / 0.08) * sh * 0.25)[..., None] * np.array([1.0, 0.75, 0.45], f32)
    m = (_hy > hz * HH).astype(f32)
    G = cv2.resize(ground * m[..., None], (W, H), interpolation=cv2.INTER_CUBIC)
    M = cv2.resize(m, (W, H))[..., None]
    img = img * (1 - M) + G * M
    return img


RENDER = dict(hook=sc_hook, temp=sc_temp, ice=sc_ice, shrink=sc_shrink, end=sc_end)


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

HL = {"MERCURY", "DAY", "LONGER", "YEAR", "DAYTIME", "FOUR", "HUNDRED", "THIRTY", "MINUS", "EIGHTY", "ICE", "CRATERS", "NEVER",
      "SHRINKING", "IRON", "CORE", "COOLS", "SUN", "RISES", "STOPS", "BACKWARDS"}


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
    hk, te, ic, sh, en = (SC[n] for n in ("hook", "temp", "ice", "shrink", "end"))
    GREY, OR, BLUE, GOLD = (230, 225, 220), (255, 140, 60), (140, 200, 255), (255, 210, 120)
    if tg < te["start"]:
        big("MERCURY", 170, 130, GREY, 12)
        if tg > hk["cl"][1] + 0.2:
            big("1 YEAR", 1200, 56, BLUE, 6, x=W * 0.3); big("88 DAYS", 1060, 46, (255, 255, 255), 5, x=W * 0.3)
            big("1 DAY", 1200, 56, OR, 6, x=W * 0.7); big("176 DAYS", 1060, 46, (255, 255, 255), 5, x=W * 0.7)
    elif tg < ic["start"]:
        v = 430 * ease((tg - te["start"] - 0.3) / 2.0)
        big(f"{v:.0f}°C", 180, 130, OR, 12, x=W * 0.33)
        if tg > te["cl"][1]:
            v2 = -180 * ease((tg - te["cl"][1]) / 1.6)
            big(f"{v2:.0f}°C", 1150, 120, BLUE, 12, x=W * 0.68)
    elif tg < sh["start"]:
        big("POLAR ICE", 190, 120, BLUE, 11)
        if tg > ic["cl"][1]:
            big("IN ETERNAL SHADOW", 300, 70, (255, 255, 255))
    elif tg < en["start"]:
        big("SHRINKING PLANET", 170, 96, GOLD, 10)
        if tg > sh["cl"][1]:
            big("IRON CORE: 85% OF ITS WIDTH", 1180, 50, OR, 6)
    else:
        if tg > en["cl"][1] - 0.05 and tg < en["cl"][2]:
            big("STOPS…", 200, 120, GOLD, 12)
        elif tg >= en["cl"][2]:
            big("…AND GOES BACK", 200, 104, GOLD, 11)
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
