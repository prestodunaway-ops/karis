"""'Pluto' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Ray-cast Pluto with its nitrogen-ice heart, convection cells, backlit water-ice mountains and blue haze,
a size comparison with the Moon, the Pluto-Charon barycentre and the mutual tidal lock.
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
from scipy.spatial import cKDTree


def heart_mask(h, w, cu, cv_, wu, hv, rot=0.0):
    """Heart-shaped mask in equirect texture space. cu/cv_: centre (0..1), wu/hv: size (fraction of width/height)."""
    u = (np.arange(w) + 0.5) / w; v = (np.arange(h) + 0.5) / h
    du = ((u[None, :] - cu + 0.5) % 1 - 0.5) / wu * 2.4; dv = -(v[:, None] - cv_) / hv * 2.4
    cr, sr = math.cos(rot), math.sin(rot)
    a = du * cr - dv * sr; b = du * sr + dv * cr
    f = (a * a + b * b - 1) ** 3 - a * a * b ** 3
    return f


def make_pluto(h=2048, w=4096):
    rng = np.random.default_rng(201)
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=202, wrap_x=True); n2 = fbm(h, w, 40, 20, 5, 0.55, seed=203, wrap_x=True)
    n3 = fbm(h, w, 120, 60, 3, 0.5, seed=204, wrap_x=True)
    v = (np.arange(h) + 0.5) / h; u = (np.arange(w) + 0.5) / w
    lat = (0.5 - v)[:, None] * 180; lon = u[None, :] * 360
    col = np.array([0.74, 0.55, 0.4], f32) * (0.7 + 0.5 * n1[..., None]) * (0.85 + 0.3 * n2[..., None])
    # dark reddish equatorial belt (Cthulhu-like) on the far side of the heart
    belt = sm((14 - np.abs(lat + 4 + (n1 - 0.5) * 30)) / 8) * sm((np.cos(np.radians(lon - 95)) - 0.45 + (n2 - 0.5) * 0.5) / 0.2)
    col = col * (1 - belt[..., None] * 0.8) + np.array([0.28, 0.13, 0.08], f32) * belt[..., None] * 0.8
    # bright north polar cap with a slight blue-grey tint
    cap = sm((lat - 58 + (n1 - 0.5) * 16) / 10)[..., None]
    col = col * (1 - cap * 0.6) + np.array([0.82, 0.8, 0.78], f32) * cap * 0.6
    # the heart (Tombaugh Regio): left lobe smooth nitrogen ice, right lobe slightly duskier
    f = heart_mask(h, w, 0.5, 0.38, 0.2, 0.34)
    hm = sm((-f + (n2 - 0.5) * 0.08) / 0.05)
    left = sm((0.5 - u[None, :]) / 0.02 + 0.6)
    ice = np.array([0.96, 0.93, 0.88], f32)
    lobe = hm * (0.65 + 0.35 * left)
    # convection-cell troughs on the left lobe
    pts = rng.uniform(0, 1, (900, 2)) * [w, h]
    tr = cKDTree(pts, boxsize=[w, h * 4])
    yy, xx = np.mgrid[0:h:2, 0:w:2]
    dd, _ = tr.query(np.c_[xx.ravel(), yy.ravel()], k=2)
    edge = (dd[:, 1] - dd[:, 0]).reshape(yy.shape).astype(f32)
    edge = cv2.resize(edge, (w, h))
    trough = (1 - sm(edge / 6.0)) * left * hm
    col = col * (1 - lobe[..., None]) + ice * (0.9 + 0.12 * n3[..., None]) * lobe[..., None]
    col *= (1 - trough * 0.35)[..., None]
    return col.astype(f32), hm.astype(f32)


def make_charon(h=1024, w=2048):
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=211, wrap_x=True); n2 = fbm(h, w, 50, 25, 4, 0.6, seed=212, wrap_x=True)
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * 180
    col = np.array([0.58, 0.57, 0.56], f32) * (0.7 + 0.5 * n1[..., None]) * (0.85 + 0.3 * n2[..., None])
    red = sm((lat - 52 + (n1 - 0.5) * 20) / 12)[..., None]
    col = col * (1 - red * 0.85) + np.array([0.36, 0.17, 0.1], f32) * red * 0.85
    canyon = np.exp(-((lat - 12 - (n1 - 0.5) * 18) / 2.5) ** 2) * (n2 > 0.45)
    col *= (1 - canyon * 0.4)[..., None]
    return col.astype(f32)


def make_moon(h=1024, w=2048):
    n1 = fbm(h, w, 6, 3, 7, 0.55, seed=221, wrap_x=True); n2 = fbm(h, w, 60, 30, 4, 0.6, seed=222, wrap_x=True)
    mare = sm((n1 - 0.63) / 0.05)
    col = np.array([0.7, 0.69, 0.67], f32) * (0.85 + 0.3 * n2[..., None])
    return (col * (1 - mare[..., None] * 0.5)).astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(H * 1.2), int(H * 1.2), seed=131)}
    A["plu"], A["hmask"] = make_pluto()
    A["cha"] = make_charon(); A["moo"] = make_moon()
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    rng = np.random.default_rng(231)
    A["lseed"] = rng.uniform(0, 1, (70, 2)).astype(f32); A["lph"] = rng.uniform(0, TAU, (70, 2)).astype(f32)
    A["fine"] = fbm(H // 2, W // 2, 30, 50, 5, 0.55, seed=232)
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
def FACE(u):
    """rot that puts texture column u at the centre of the visible disc."""
    return u * TAU + math.pi / 2


def body(img, cx, cy, R, tex, rot, inc=0.35, roll=0.0, sun=SUN, gain=1.0, haze=0.0, hglow=0.0):
    """Ray-cast textured sphere (in place), soft anti-aliased edge, optional blue haze rim and heart glow."""
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * 1.12 + 4, R * 1.12 + 4)
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    out = img[y0:y1, x0:x1]
    d2 = x * x + y * y; d = np.sqrt(d2); z = np.sqrt(np.clip(1 - d2, 0, 1))
    a = np.clip((1 - d) * R + 0.5, 0, 1)
    if (a > 0).any():
        qn = x * n[0] + y * n[1] + z * n[2]
        q1 = x * e1[0] + y * e1[1] + z * e1[2]; q2 = x * e2[0] + y * e2[1] + z * e2[2]
        lat = np.arcsin(np.clip(qn, -1, 1)); lon = np.arctan2(q2, q1) + rot
        th, tw = A[tex].shape[:2]
        mx = ((lon / TAU) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
        col = cv2.remap(A[tex], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        ndl = x * sun[0] + y * sun[1] + z * sun[2]
        lit = np.clip(ndl, 0, 1) ** 0.75
        limb = 0.7 + 0.3 * z ** 0.4
        surf = col ** 1.25 * (lit * 1.2 * limb + 0.01)[..., None] * gain
        if hglow > 0:
            hm = cv2.remap(A["hmask"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            surf += (hm * hglow * (0.3 + 0.7 * lit))[..., None] * np.array([1.0, 0.55, 0.45], f32)
        if haze > 0:
            surf += ((1 - z) ** 4 * sm((ndl + 0.2) / 0.5) * haze)[..., None] * np.array([0.25, 0.45, 0.9], f32)
        out[:] = out * (1 - a[..., None]) + surf * a[..., None]
    if haze > 0:
        nl = (x * sun[0] + y * sun[1]) / np.maximum(d, 1e-3)
        rim = np.exp(-np.maximum(d - 1, 0) / 0.018) * (d >= 0.995) * (sm((nl + 0.5) / 0.8) + 0.15)
        out += (rim * haze * 0.55)[..., None] * np.array([0.35, 0.6, 1.0], f32)


def sky_rot(tg, ang, gain=0.8):
    s = A["sky"]; sh, sw = s.shape[:2]
    M = cv2.getRotationMatrix2D((sw / 2, sh / 2), ang, 1.0)
    M[0, 2] -= (sw - W) / 2; M[1, 2] -= (sh - H) / 2
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.015 * t)
    R = lerp(300, 400, ease(t / 3.2)) * S
    hg = 0.45 * math.exp(-((t - c[0] - 1.0) / 0.45) ** 2) + 0.12 * ease((t - c[1]) / 0.6)
    body(img, W / 2, H * 0.45, R, "plu", FACE(0.5) + 0.35 - 0.11 * t, haze=0.8, hglow=hg)
    return img


QW, QH = W // 4, H // 4


def sc_cells(t, d, c, tg):
    asp = QH / QW
    k = 1.0 + 0.05 * t
    p = A["lseed"] + 0.035 * np.sin(t * 0.9 + A["lph"])
    pts = np.c_[p[:, 0] * QW, p[:, 1] * QH]
    pts = np.r_[pts, pts + [QW, 0], pts - [QW, 0], pts + [0, QH], pts - [0, QH]]
    tr = cKDTree(pts)
    gy, gx = np.mgrid[0:QH, 0:QW].astype(f32)
    gx = (gx - QW / 2) / k + QW / 2 + 6 * t; gy = (gy - QH / 2) / k + QH / 2 - 3 * t
    dd, _ = tr.query(np.c_[gx.ravel() % QW, gy.ravel() % QH], k=2)
    edge = (dd[:, 1] - dd[:, 0]).reshape(QH, QW).astype(f32)
    h = sm(edge / 26.0) ** 0.7
    h = cv2.GaussianBlur(h, (0, 0), 1.2)
    gxs = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3); gys = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    shade = np.clip(0.8 - 2.2 * (gxs * 0.75 + gys * 0.45), 0.25, 1.6)
    img = np.array([0.92, 0.8, 0.68], f32) * (shade * (0.55 + 0.45 * h))[..., None]
    trough = (1 - sm(edge / 5.0))[..., None]
    img = img * (1 - trough * 0.6) + np.array([0.32, 0.25, 0.22], f32) * trough * 0.6
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    img *= (0.9 + 0.2 * cv2.resize(A["fine"], (W, H)))[..., None]
    img *= 1.0 + 0.15 * math.sin(t * 1.3)
    return img * 0.62 + 2.5 * math.exp(-t / 0.12)


PEAKS = np.random.default_rng(241).uniform(0, 1, (18, 3))


def sc_mount(t, d, c, tg):
    img = sky(tg, 0.75)
    cx, cy, R = W / 2, 2050 * S, 1350 * S
    phs = math.pi / 2 + 0.12
    glow(img, cx + math.cos(phs) * R * 1.0, cy - math.sin(phs) * R * 1.0, 60 * S, (1.0, 0.92, 0.8), 2.5)
    y0 = 0
    x = (XX[y0:] - cx) / R; y = -(YY[y0:] - cy) / R
    dd = np.sqrt(x * x + y * y); ph = np.arctan2(y, x)
    elev = np.zeros_like(dd)
    for a_, w_, hh in PEAKS:
        pc = math.pi / 2 - 0.55 + 1.1 * a_ - 0.035 * t
        ww = 0.015 + 0.06 * w_
        elev += (0.012 + 0.05 * hh) * np.clip(1 - np.abs(ph - pc) / ww, 0, 1) ** 1.6
    elev = np.maximum(elev, 0)
    top = 1 + elev
    inside = np.clip((top - dd) * R + 0.5, 0, 1)
    fs = 0.35 + 0.65 * np.exp(-((ph - phs) / 0.5) ** 2)
    rimlit = np.exp(-np.maximum(top - dd, 0) * R / (2.5 * S)) * fs * 1.6
    s_ = np.maximum(dd - 1, 0)
    haze = np.exp(-s_ / 0.06) * 0.3
    for k in range(1, 7):
        haze += np.exp(-((s_ - k * 0.018) / 0.0035) ** 2) * 0.6 * 0.8 ** k
    haze *= fs * (dd > top - 0.002)
    out = img[y0:]
    out += (haze * 1.5)[..., None] * np.array([0.28, 0.52, 1.0], f32)
    gr = cv2.resize(A["fine"], (W, H))[y0:]
    surf = np.array([0.007, 0.008, 0.015], f32) * (0.5 + gr[..., None]) * (1 + 3 * np.exp(-np.maximum(top - dd, 0) / 0.08))[..., None] + rimlit[..., None] * np.array([0.75, 0.85, 1.0], f32)
    out[:] = out * (1 - inside[..., None]) + surf * inside[..., None]
    return img


def sc_small(t, d, c, tg):
    img = sky(tg, 0.75)
    sh = ease((t - 0.5) / 1.3)
    body(img, 290 * S, 760 * S, 250 * S, "moo", 0.4 + 0.05 * t, inc=0.1)
    body(img, 790 * S, 760 * S, lerp(250, 171, sh) * S, "plu", FACE(0.5) + 0.05 * t, haze=0.6)
    return img + 2.0 * math.exp(-t / 0.12)


def sc_charon(t, d, c, tg):
    img = sky(tg, 0.75)
    bx, by = W / 2, 860 * S
    th = -math.pi / 2 + 0.5 + TAU * t / 5.0
    lay = np.zeros_like(img)
    for rr in (190, 470):
        cv2.ellipse(lay, (int(bx), int(by)), (int(rr * S), int(rr * 0.3 * S)), 0, 0, 360, (0.22, 0.4, 0.55), max(2, int(2 * S)), cv2.LINE_AA)
    img += lay
    pp = (bx - 190 * S * math.cos(th), by - 190 * 0.3 * S * math.sin(th), -math.sin(th))
    cp = (bx + 470 * S * math.cos(th), by + 470 * 0.3 * S * math.sin(th), math.sin(th))
    def drawP():
        body(img, pp[0], pp[1], 118 * S * (1 + 0.06 * pp[2]), "plu", FACE(0.5) - (th + math.pi / 2), inc=0.3, haze=0.6)
    def drawC():
        body(img, cp[0], cp[1], 60 * S * (1 + 0.06 * cp[2]), "cha", FACE(0.0) - (th + math.pi / 2), inc=0.3)
    cross = ease((t - c[1] - 0.3) / 0.5)
    def drawX():
        if cross > 0:
            l = np.zeros_like(img); L = int(26 * S)
            cv2.line(l, (int(bx - L), int(by)), (int(bx + L), int(by)), (0.4, 1.0, 1.2), max(3, int(5 * S)), cv2.LINE_AA)
            cv2.line(l, (int(bx), int(by - L)), (int(bx), int(by + L)), (0.4, 1.0, 1.2), max(3, int(5 * S)), cv2.LINE_AA)
            img[:] += (l + cv2.GaussianBlur(l, (0, 0), 6 * S)) * cross
    order = sorted([(pp[2], drawP), (cp[2], drawC), (0.0, drawX)], key=lambda q: q[0])
    for _, f in order:
        f()
    return img


def sc_end(t, d, c, tg):
    img = sky_rot(tg, 5.0 * t, 0.75)
    k = 1 + 0.025 * t
    ox, oy = W / 2, 900 * S
    px, py, pr = ox + (330 * S - ox) * k, oy + (950 * S - oy) * k, 235 * S * k
    qx, qy, qr = ox + (835 * S - ox) * k, oy + (880 * S - oy) * k, 120 * S * k
    sun = np.array([0.1, 0.45, 0.88]); sun /= np.linalg.norm(sun)
    tt = ease((t - c[0] - 1.2) / 0.6)
    if tt > 0:
        lay = np.zeros_like(img)
        x0_, y0_, x1_, y1_ = px + pr, py, qx - qr, qy
        for j in range(16):
            f0 = (j / 16 + t * 0.35) % 1
            xa, ya = lerp(x0_, x1_, f0), lerp(y0_, y1_, f0)
            xb, yb = lerp(x0_, x1_, min(1, f0 + 0.03)), lerp(y0_, y1_, min(1, f0 + 0.03))
            cv2.line(lay, (int(xa), int(ya)), (int(xb), int(yb)), (0.5 * tt, 0.9 * tt, 1.2 * tt), max(3, int(5 * S)), cv2.LINE_AA)
        img += lay + cv2.GaussianBlur(lay, (0, 0), 8 * S)
    body(img, px, py, pr, "plu", 1.775 * math.pi, inc=0.25, sun=sun, haze=0.8)
    body(img, qx, qy, qr, "cha", 0.0, inc=0.25, sun=sun)
    return img


RENDER = dict(hook=sc_hook, cells=sc_cells, mount=sc_mount, small=sc_small, charon=sc_charon, end=sc_end)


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

HL = {"PLUTO'S", "HEART", "FROZEN", "TEXAS", "NITROGEN", "LAVA", "LAMP", "WATER", "ICE", "ALPS", "SMALLER", "MOON", "2006",
      "PLANET", "TITLE", "CHARON", "EMPTY", "SPACE", "SAME", "FACE", "LOCKED", "FOREVER"}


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
    hk, ce, mo, smc, ch, en = (SC[n] for n in ("hook", "cells", "mount", "small", "charon", "end"))
    PK, ICE, GOLD, RED, CY = (255, 150, 140), (225, 235, 255), (255, 205, 120), (255, 90, 80), (140, 235, 245)
    if tg < ce["start"]:
        big("PLUTO", 190, 130, (240, 210, 185), 12)
        if tg > hk["cl"][1]:
            big("BIGGER THAN TEXAS", 300, 72, PK)
    elif tg < mo["start"]:
        big("NITROGEN ICE", 190, 105, ICE, 10)
        if tg > ce["cl"][1]:
            big("ALWAYS CHURNING", 300, 70, GOLD)
    elif tg < smc["start"]:
        big("WATER-ICE MOUNTAINS", 190, 80, ICE, 9)
        if tg > mo["cl"][1]:
            big("UP TO 6 KM TALL", 300, 72, GOLD)
    elif tg < ch["start"]:
        big("MOON", 1080, 56, (220, 220, 220), 6, x=290 * S)
        big("PLUTO", 1080, 56, (240, 210, 185), 6, x=790 * S)
        if tg < smc["cl"][1] + 0.9:
            if tg > smc["cl"][0] + 0.8:
                big("SMALLER THAN THE MOON", 200, 74, GOLD)
        else:
            k = tg - smc["cl"][1] - 0.9
            big("PLANET", 200, 120, (255, 255, 255), 11)
            if k > 0.25:
                w_ = dr.textlength("PLANET", font=font(120)); yy = 200 * S
                dr.line([(W / 2 - w_ / 2 - 20 * S, yy + 30 * S), (W / 2 + w_ / 2 + 20 * S, yy - 30 * S)], fill=RED, width=int(16 * S))
            if k > 0.6:
                big("DWARF PLANET · 2006", 320, 70, RED)
    elif tg < en["start"]:
        big("CHARON", 190, 120, (200, 200, 205), 11)
        if tg > ch["cl"][1] + 0.3:
            big("CENTER OF MASS", 990, 44, CY, 5)
            big("IN EMPTY SPACE", 300, 72, CY)
    else:
        if tg > en["cl"][1] - 0.1:
            big("TIDALLY LOCKED", 190, 100, GOLD, 10)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("small", "end"):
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
