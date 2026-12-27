"""'Io' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Volcanic Io in front of Jupiter: glowing hotspots, a lava lake, a limb plume, a lava fountain with a temperature
comparison, and the tidal flexing that makes its rocky ground rise and fall.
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
from scipy.spatial import cKDTree


def make_io(h=2048, w=4096):
    rng = np.random.default_rng(501)
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=502, wrap_x=True); n2 = fbm(h, w, 40, 20, 5, 0.6, seed=503, wrap_x=True)
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * 180
    col = np.array([0.9, 0.7, 0.2], f32) * (0.75 + 0.45 * n1[..., None]) * (0.9 + 0.2 * n2[..., None])
    wht = sm((n1 - 0.7) / 0.05)[..., None]
    col = col * (1 - wht * 0.35) + np.array([0.95, 0.93, 0.8], f32) * wht * 0.35
    red = sm((n2 - 0.62) / 0.06)[..., None] * 0.45
    col = col * (1 - red) + np.array([0.7, 0.3, 0.12], f32) * red
    pol = sm((np.abs(lat) - 55 + (n1 - 0.5) * 20) / 15)[..., None]
    col = col * (1 - pol * 0.6) + np.array([0.55, 0.32, 0.18], f32) * pol * 0.6
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    hot = []
    for k in range(70):
        cu, cvv = rng.uniform(0, 1), rng.uniform(0.15, 0.85)
        du = ((u[None, :] - cu + 0.5) % 1 - 0.5) * 2 * np.cos(np.radians((0.5 - cvv) * 180)); dv = (v[:, None] - cvv)
        r = np.sqrt(du * du + dv * dv * 4)
        sz = rng.uniform(0.004, 0.012)
        col *= (1 - 0.85 * np.exp(-(r / sz) ** 2))[..., None]
        if k < 8:
            ring = np.exp(-((r - sz * 6) / (sz * 1.5)) ** 2) * 0.6
            col = col * (1 - ring[..., None]) + np.array([0.75, 0.3, 0.15], f32) * ring[..., None]
        hot.append(((cvv - 0.5) * -np.pi, cu * TAU))
    return col.astype(f32), np.array(hot, f32)


def make_jup(h=1024, w=2048):
    rng = np.random.default_rng(411)
    lat = (0.5 - (np.arange(h) + 0.5) / h)
    warp = fbm(h, w, 16, 8, 6, 0.55, seed=412, wrap_x=True)
    n2 = fbm(h, w, 60, 30, 4, 0.55, seed=413, wrap_x=True)
    yy = lat[:, None] + (warp - 0.5) * 0.03
    p = cv2.resize(rng.random((1, 48)).astype(f32), (2048, 1), interpolation=cv2.INTER_CUBIC)[0]
    idx = np.clip(((yy + 0.5) * 2047).astype(int), 0, 2047)
    b = np.clip((p[idx] - 0.3) * 1.8, 0, 1)
    light, dark = np.array([0.9, 0.8, 0.64], f32), np.array([0.5, 0.29, 0.16], f32)
    col = light * (1 - b[..., None]) + dark * b[..., None]
    col *= (0.92 + 0.15 * n2[..., None])
    u = (np.arange(w) + 0.5) / w
    grs = np.exp(-(((u[None, :] - 0.3) / 0.035) ** 2 + ((lat[:, None] + 0.12) / 0.03) ** 2))
    col = col * (1 - grs[..., None] * 0.8) + np.array([0.78, 0.38, 0.22], f32) * grs[..., None] * 0.8
    return col.astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=161), "jup": make_jup()}
    A["io"], A["hot"] = make_io()
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    rng = np.random.default_rng(531)
    A["plp"] = rng.random((2400, 4)).astype(f32)
    A["lav"] = rng.random((90, 2)).astype(f32); A["lph"] = rng.uniform(0, TAU, (90, 2)).astype(f32)
    A["fine"] = fbm(HH, HW, 30, 50, 5, 0.6, seed=532)
    A["fnt"] = rng.random((900, 4)).astype(f32)
    np.savez(p, **A)
    return A


A = build()
YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIG = (1 - 0.5 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.72)) ** 2)).clip(0.3, 1)[..., None]
SUN = np.array([-0.6, 0.35, 0.72]); SUN /= np.linalg.norm(SUN)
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


def body(img, cx, cy, R, tex, rot, inc=0.3, roll=0.0, sun=SUN, gain=1.0, sq=0.0, night=0.0):
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * (1.1 + sq) + 4, R * 1.1 + 4)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R / (1 + sq); y = -(YY[y0:y1, x0:x1] - cy) / R * (1 + sq * 0.5)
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
    lit = np.clip(ndl, 0, 1) ** 0.75
    surf = col ** 1.2 * (lit * 1.2 * (0.7 + 0.3 * z ** 0.4) + 0.008)[..., None] * gain
    out[:] = out * (1 - a[..., None]) + surf * a[..., None]


def hotspots(img, cx, cy, R, rot, inc, k, amp, sun=SUN, sq=0.0, frac=1.0):
    """Glowing volcano markers at A['hot'] positions that face the viewer."""
    n, e1, e2 = axes(inc, 0.0)
    N = int(len(A["hot"]) * frac)
    for i, (la, lo) in enumerate(A["hot"][:N].tolist()):
        q1 = math.cos(la) * math.cos(lo - rot); q2 = math.cos(la) * math.sin(lo - rot); qn = math.sin(la)
        p = q1 * e1 + q2 * e2 + qn * n
        if p[2] < 0.15:
            continue
        night = 1 - max(0.0, float(p @ sun)) * 0.8
        x = cx + R * p[0] * (1 + sq); y = cy - R * p[1] / (1 + sq * 0.5)
        fl = 0.75 + 0.25 * math.sin(k * 7 + i * 1.7)
        glow(img, x, y, (5 + 4 * (i % 3)) * S * (0.5 + 0.5 * p[2]), (1.0, 0.45, 0.12), amp * fl * night * 2.0)
        glow(img, x, y, (2 + 1.5 * (i % 3)) * S, (1.0, 0.85, 0.5), amp * fl * night * 3.0)


def up(img):
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.015 * t)
    body(img, W * 0.95, H * 0.08, 820 * S, "jup", 0.6 + 0.02 * t, inc=0.05, gain=0.8)
    R = lerp(360, 420, ease(t / 3.6)) * S
    rot = 1.0 + 0.08 * t
    body(img, W * 0.5, H * 0.5, R, "io", rot)
    hotspots(img, W * 0.5, H * 0.5, R, rot, 0.3, t, 0.5 * ease((t - c[1] + 0.2) / 0.8))
    return img


def lava_lake(t, k):
    asp = 1.0
    p = A["lav"] + 0.02 * np.sin(t * 0.6 + A["lph"])
    pts = np.c_[p[:, 0] * HW, p[:, 1] * HH]
    pts = np.r_[pts, pts + [HW, 0], pts - [HW, 0], pts + [0, HH], pts - [0, HH]]
    tr = cKDTree(pts)
    sc = 1 + 0.08 * t
    gx = ((_hx - HW / 2) / sc + HW / 2 + 15 * t) % HW; gy = ((_hy - HH / 2) / sc + HH / 2) % HH
    dd, _ = tr.query(np.c_[gx.ravel(), gy.ravel()], k=2)
    edge = (dd[:, 1] - dd[:, 0]).reshape(HH, HW).astype(f32)
    seam = np.exp(-edge / (5 + 3 * math.sin(t * 2.0) ** 2))
    crust = np.array([0.06, 0.045, 0.04], f32) * (0.6 + 0.8 * A["fine"][..., None])
    lava = np.array([1.6, 0.55, 0.12], f32)
    img = crust * (1 - seam[..., None]) + lava * seam[..., None] * (0.8 + 0.4 * A["fine"][..., None])
    img += cv2.GaussianBlur(seam, (0, 0), 12)[..., None] * np.array([0.6, 0.18, 0.04], f32)
    return up(img)


def sc_count(t, d, c, tg):
    if t < c[1] - 0.05:
        img = sky(tg, 0.8)
        R = 470 * S; rot = 1.3 + 0.1 * t
        body(img, W * 0.5, H * 0.46, R, "io", rot, sun=np.array([0.5, 0.3, 0.81]) / np.linalg.norm([0.5, 0.3, 0.81]))
        hotspots(img, W * 0.5, H * 0.46, R, rot, 0.3, t, 1.0, sun=np.array([0.5, 0.3, 0.81]) / np.linalg.norm([0.5, 0.3, 0.81]), frac=min(1.0, 0.1 + t / 2.0))
        return img + 1.8 * math.exp(-t / 0.12)
    k = t - c[1] + 0.05
    return lava_lake(t, k) + 2.0 * math.exp(-k / 0.1)


def sc_plume(t, d, c, tg):
    img = sky(tg, 0.85)
    body(img, W * 0.15, H * 0.12, 600 * S, "jup", 0.2 + 0.02 * t, inc=0.06, gain=0.75)
    cx, cy, R = W * 0.5, 2050 * S, 1350 * S
    body(img, cx, cy, R, "io", 2.0 + 0.004 * t, inc=0.1, sun=np.array([-0.8, 0.45, 0.4]) / np.linalg.norm([-0.8, 0.45, 0.4]))
    px, py = cx + 0.12 * R, cy - math.sqrt(1 - 0.12 ** 2) * R
    lay = np.zeros((HH, HW), f32)
    grow = ease(t / 1.2)
    for a_, b_, c_, d_ in A["plp"].tolist():
        per = 3.0
        tau = (t + d_ * per) % per
        if t < per:
            tau = min(tau, t)
        ang = (a_ - 0.5) * 1.1
        v0 = 560 + 200 * b_
        vx = math.sin(ang) * v0; vy = math.cos(ang) * v0
        x = px / 2 + vx * tau; yh = vy * tau - 0.5 * 330 * tau * tau
        if yh < 0:
            continue
        y = py / 2 - yh
        cv2.circle(lay, (int(x), int(y)), 1 + int(2.5 * c_), float(0.3 + 0.45 * c_), -1, cv2.LINE_AA)
    lay = cv2.resize(lay, (W, H))
    lay = lay + cv2.GaussianBlur(lay, (0, 0), 14 * S) * 2.2
    img += lay[..., None] * np.array([0.55, 0.75, 1.1], f32) * grow
    glow(img, px, py, 40 * S, (1.0, 0.6, 0.3), 1.0)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_hot(t, d, c, tg):
    hz = 0.42
    y = _hy / HH
    g = np.clip(y / hz, 0, 1)
    img = np.array([0.0, 0.0, 0.01], f32) * (1 - g[..., None]) + np.array([0.08, 0.03, 0.02], f32) * g[..., None]
    dz = np.maximum(_hy - hz * HH, 1.0)
    u = ((_hx - HW / 2) / dz * 300 + t * 20).astype(f32); v = (20000 / dz).astype(f32)
    gn = cv2.remap(A["fine"], (u % HW).astype(f32), (v % HH).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    ground = np.array([0.1, 0.07, 0.05], f32) * (0.5 + gn[..., None])
    river = np.exp(-(((_hx - HW * 0.5 - (_hy - hz * HH) * 0.35 - 60 * np.sin(_hy / 90)) / (6 + (_hy - hz * HH) * 0.12))) ** 2)
    flow = 0.7 + 0.3 * np.sin(v * 0.02 - t * 4 + gn * 6)
    ground += (river * flow)[..., None] * np.array([1.6, 0.5, 0.1], f32)
    ground += cv2.GaussianBlur(river, (0, 0), 20)[..., None] * np.array([0.5, 0.12, 0.02], f32)
    img = np.where((_hy > hz * HH)[..., None], ground, img)
    lay = np.zeros((HH, HW), f32)
    vx0, vy0 = HW * 0.5, hz * HH + 10
    for a_, b_, c_, d_ in A["fnt"].tolist():
        per = 1.6
        tau = (t + d_ * per) % per
        vx = (a_ - 0.5) * 220; vy = 520 + 380 * b_
        x = vx0 + vx * tau; yh = vy * tau - 0.5 * 900 * tau * tau
        if yh < 0:
            continue
        cv2.circle(lay, (int(x), int(vy0 - yh)), 1 + int(3 * c_), float(0.6 + 0.4 * c_), -1, cv2.LINE_AA)
    img += (lay + cv2.GaussianBlur(lay, (0, 0), 10) * 1.5)[..., None] * np.array([1.6, 0.6, 0.15], f32)
    img = up(img)
    glow(img, W * 0.5, hz * H, 260 * S, (1.0, 0.4, 0.1), 0.6)
    if t > c[1] - 0.1:
        k = ease((t - c[1] + 0.1) / 0.8)
        img *= 1 - 0.55 * k
        for i, (val, col) in enumerate(((1600, (1.4, 0.45, 0.1)), (1200, (0.9, 0.5, 0.25)))):
            x0_ = int(W * (0.3 + 0.4 * i) - 90 * S); x1_ = int(W * (0.3 + 0.4 * i) + 90 * S)
            ytop = int(1180 * S - 700 * S * val / 1600 * k)
            cv2.rectangle(img, (x0_, ytop), (x1_, int(1180 * S)), col, -1, cv2.LINE_AA)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_end(t, d, c, tg):
    img = sky(tg, 0.75)
    body(img, -W * 0.15, 880 * S, 800 * S, "jup", 0.4 + 0.03 * t, inc=0.05, gain=0.8)
    sq = 0.07 * (0.5 + 0.5 * math.sin(TAU * t / 1.5))
    cx, cy, R = W * 0.56, 880 * S, 285 * S
    rot = 0.4 + 0.05 * t
    body(img, cx, cy, R, "io", rot, inc=0.2, sq=sq)
    hotspots(img, cx, cy, R, rot, 0.2, t, 0.8, sq=sq)
    lay = np.zeros_like(img)
    ax = cx + R * (1 + sq) + 70 * S
    h = 110 * S
    for sgn in (-1, 1):
        cv2.arrowedLine(lay, (int(ax), int(cy)), (int(ax + sgn * h * (0.6 + sq * 5)), int(cy)), (1.0, 0.85, 0.4), max(3, int(7 * S)), cv2.LINE_AA, tipLength=0.35)
    cv2.circle(lay, (int(ax), int(cy)), int(9 * S), (1.0, 0.85, 0.4), -1, cv2.LINE_AA)
    img += lay * ease((t - c[0] - 1.0) / 0.5)
    return img


RENDER = dict(hook=sc_hook, count=sc_count, plume=sc_plume, hot=sc_hot, end=sc_end)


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

HL = {"JUPITER'S", "IO", "VOLCANIC", "FOUR", "HUNDRED", "ACTIVE", "VOLCANOES", "LAKES", "LAVA", "PLUMES", "KILOMETERS", "SPACE",
      "SIXTEEN", "CELSIUS", "HOTTER", "EARTH", "GRAVITY", "RISE", "FALL", "METERS", "TIDE", "ROCK"}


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
    hk, co, pl, ho, en = (SC[n] for n in ("hook", "count", "plume", "hot", "end"))
    YEL, OR, BLUE, GOLD = (255, 230, 110), (255, 140, 60), (140, 200, 255), (255, 210, 120)
    if tg < co["start"]:
        big("IO", 190, 160, YEL, 13)
        if tg > hk["cl"][1]:
            big("MOST VOLCANIC WORLD", 310, 70, OR)
    elif tg < pl["start"]:
        if tg < co["cl"][1] - 0.05:
            v = 400 * ease((tg - co["start"] - 0.2) / 2.0)
            big(f"{v:.0f}+", 190, 140, OR, 12)
            big("ACTIVE VOLCANOES", 310, 70, (255, 255, 255))
        else:
            big("LAVA LAKES", 190, 120, OR, 11)
    elif tg < ho["start"]:
        big("VOLCANIC PLUMES", 190, 96, BLUE, 10)
        if tg > pl["cl"][1]:
            v = 400 * ease((tg - pl["cl"][1]) / 1.3)
            big(f"{v:.0f} KM HIGH", 300, 88, GOLD)
    elif tg < en["start"]:
        if tg < ho["cl"][1] - 0.1:
            v = 1600 * ease((tg - ho["start"] - 0.3) / 2.2)
            big(f"{v:,.0f}°C", 200, 150, OR, 12)
        else:
            big("HOTTEST LAVA", 160, 100, OR, 10)
            big("IO", 1250, 64, (255, 255, 255), 7, x=W * 0.3)
            big("EARTH", 1250, 64, (255, 255, 255), 7, x=W * 0.7)
            k = ease((tg - ho["cl"][1] + 0.1) / 0.8)
            big("1,600°C", 1180 - 700 * k - 50, 56, OR, 6, x=W * 0.3)
            big("~1,200°C", 1180 - 525 * k - 50, 56, (255, 200, 150), 6, x=W * 0.7)
    else:
        if tg < en["cl"][1]:
            if tg > en["cl"][0] + 1.6:
                big("GROUND MOVES 100 M", 190, 84, GOLD, 9)
        else:
            big("TIDES OF ROCK", 200, 120, OR, 12)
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
