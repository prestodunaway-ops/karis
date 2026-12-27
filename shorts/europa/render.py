"""'Europa' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Europa in front of Jupiter with a cutaway to its hidden ocean, its water versus all of Earth's, tidal heating,
water plumes, the Europa Clipper flyby and a dive under the ice.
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


def make_europa(h=2048, w=4096):
    rng = np.random.default_rng(401)
    n1 = fbm(h, w, 8, 4, 7, 0.55, seed=402, wrap_x=True); n2 = fbm(h, w, 50, 25, 5, 0.6, seed=403, wrap_x=True)
    col = np.array([0.86, 0.83, 0.77], f32) * (0.85 + 0.25 * n1[..., None]) * (0.92 + 0.12 * n2[..., None])
    chaos = sm((n1 - 0.6) / 0.08) * sm((n2 - 0.4) / 0.2)
    col = col * (1 - chaos[..., None] * 0.55) + np.array([0.55, 0.36, 0.24], f32) * chaos[..., None] * 0.55
    lay = np.zeros((h, w), np.uint8)
    for k in range(160):
        a = rng.uniform(0.05, 0.35) * h; f = rng.integers(1, 4); ph = rng.uniform(0, TAU); c = rng.uniform(0.25, 0.75) * h
        xs = np.arange(0, w + 8, 8); ys = c + a * np.sin(xs / w * TAU * f + ph) * rng.uniform(0.2, 1.0)
        x0, x1 = sorted(rng.integers(0, w, 2))
        if x1 - x0 < w * 0.15:
            x1 = min(w, x0 + int(w * rng.uniform(0.15, 0.6)))
        sel = (xs >= x0) & (xs <= x1)
        pts = np.c_[xs[sel], ys[sel]].astype(np.int32)
        th = int(rng.integers(2, 7))
        cv2.polylines(lay, [pts], False, int(rng.integers(120, 255)), th, cv2.LINE_AA)
    ln = cv2.GaussianBlur(lay.astype(f32) / 255, (0, 0), 1.2)
    col = col * (1 - ln[..., None] * 0.7) + np.array([0.5, 0.27, 0.15], f32) * ln[..., None] * 0.7
    return col.astype(f32)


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
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=151), "eur": make_europa(), "jup": make_jup()}
    A["ecol"], A["ecloud"], _, _ = assets.make_earth(2048, 1024)
    A["wat"] = (np.array([0.1, 0.35, 0.85], f32) * (0.8 + 0.4 * fbm(512, 1024, 8, 4, 5, 0.55, seed=421, wrap_x=True))[..., None]).astype(f32)
    A["rock"] = fbm(1024, 1024, 12, 12, 6, 0.6, seed=422)
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    rng = np.random.default_rng(431)
    A["plp"] = rng.random((2200, 4)).astype(f32)
    A["snow"] = rng.random((600, 3)).astype(f32)
    A["shaft"] = rng.random((14, 3)).astype(f32)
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


def body(img, cx, cy, R, tex, rot, inc=0.3, roll=0.0, sun=SUN, gain=1.0, haze=0.0, hcol=(0.4, 0.65, 1.0)):
    n, e1, e2 = axes(inc, roll)
    x0, x1, y0, y1 = box(cx, cy, R * 1.1 + 4, R * 1.1 + 4)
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
        lit = np.clip(ndl, 0, 1) ** 0.75
        surf = col ** 1.2 * (lit * 1.2 * (0.7 + 0.3 * z ** 0.4) + 0.008)[..., None] * gain
        if haze > 0:
            hv = (x * 0.3 - y * 0.45 + z * 0.84)
            surf += (np.clip(hv, 0, 1) ** 40 * haze * 1.5)[..., None]
        out[:] = out * (1 - a[..., None]) + surf * a[..., None]
    if haze > 0:
        rim = np.exp(-np.maximum(d - 1, 0) / 0.04) * (d >= 0.995)
        out += (rim * haze * 0.5)[..., None] * np.array(hcol, f32)


def cutaway(img, cx, cy, R, a0, a1, core=0.0, sq=0.0, full=False):
    """Layered cross-section of Europa (ice shell, ocean, rock, core) inside the wedge a0..a1 (rad, CCW from +x)."""
    x0, x1, y0, y1 = box(cx, cy, R * 1.2 + 4, R * 1.2 + 4)
    x = (XX[y0:y1, x0:x1] - cx) / R; y = -(YY[y0:y1, x0:x1] - cy) / R
    xs = x / (1 + sq); ys = y * (1 + sq * 0.5)
    d = np.sqrt(xs * xs + ys * ys)
    ang = np.arctan2(y, x)
    if full:
        wm = np.ones_like(d)
    else:
        wm = np.clip(np.minimum((ang - a0) * d * R, (a1 - ang) * d * R) + 0.5, 0, 1)
    disc = np.clip((1 - d) * R + 0.5, 0, 1) * wm
    if not (disc > 0).any():
        return
    rk = cv2.resize(A["rock"], (x1 - x0, y1 - y0))
    ice = np.array([0.82, 0.88, 0.95], f32) * (0.85 + 0.2 * rk[..., None]) * (0.75 + 0.25 * sm((d - 0.9) / 0.1))[..., None]
    oc = np.array([0.02, 0.14, 0.45], f32) * (0.6 + 0.8 * sm((d - 0.78) / 0.14))[..., None]
    oc += (np.exp(-((d - 0.785) / 0.02) ** 2) * core * 0.8)[..., None] * np.array([1.0, 0.5, 0.2], f32)
    rock = np.array([0.42, 0.28, 0.18], f32) * (0.6 + 0.6 * rk[..., None]) * (0.6 + 0.4 * d / 0.78)[..., None]
    cor = np.array([0.6, 0.55, 0.5], f32) + core * np.array([1.2, 0.55, 0.2], f32) * (1 - d / 0.28)[..., None].clip(0, 1)
    col = np.where((d > 0.9)[..., None], ice, np.where((d > 0.78)[..., None], oc, np.where((d > 0.28)[..., None], rock, cor)))
    for r_ in (0.9, 0.78, 0.28):
        col *= (1 - 0.5 * np.exp(-((d - r_) * R / (2 * S)) ** 2))[..., None]
    out = img[y0:y1, x0:x1]
    out[:] = out * (1 - disc[..., None]) + col * disc[..., None]
    if core > 0:
        out += (np.exp(-np.maximum(d - 0.0, 0) / 0.25) * core * 0.4 * wm * (d < 0.78))[..., None] * np.array([1.0, 0.5, 0.2], f32)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.8, zoom=1 + 0.015 * t)
    body(img, W * 0.95, H * 0.08, 820 * S, "jup", 0.6 + 0.02 * t, inc=0.05, gain=0.8)
    R = lerp(360, 420, ease(t / 3.6)) * S
    cx, cy = W * 0.5, H * 0.5
    body(img, cx, cy, R, "eur", 1.2 + 0.06 * t)
    k = ease((t - c[1] + 0.4) / 0.7)
    if k > 0:
        cutaway(img, cx, cy, R, math.radians(-15), math.radians(-15 + 95 * k))
    return img


def sc_water(t, d, c, tg):
    img = sky(tg, 0.75)
    ex, ey, er = W * 0.34, 640 * S, 340 * S
    draw_earth(img, ex, ey, er, 1.0 + 0.08 * t)
    ux, uy, ur = W * 0.8, 820 * S, er * 1561 / 6371
    body(img, ux, uy, ur, "eur", 1.0 + 0.08 * t)
    k1 = ease((t - 0.5) / 0.5); k2 = ease((t - c[1] + 0.1) / 0.5)
    rw1, rw2 = er * 692 / 6371, er * 895 / 6371
    for kk, xx, rr in ((k1, ex, rw1), (k2, ux, rw2)):
        if kk > 0:
            body(img, xx, 1110 * S, rr * kk, "wat", 0.3 * t, haze=0.8)
            glow(img, xx, 1110 * S, rr * 1.6 * kk, (0.2, 0.45, 1.0), 0.35 * kk)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_heat(t, d, c, tg):
    img = sky(tg, 0.7)
    body(img, -W * 0.12, 880 * S, 760 * S, "jup", 0.4 + 0.03 * t, inc=0.05, gain=0.95)
    sq = 0.09 * (0.5 + 0.5 * math.sin(TAU * t / 1.3))
    heat = 0.3 + 0.7 * ease(t / 2.5)
    cx, cy, R = W * 0.68, 880 * S, 300 * S
    lay = np.zeros_like(img)
    for k in range(5):
        ph = (t * 0.7 + k / 5) % 1
        xx = lerp(W * 0.3, cx - R * 1.15, ph)
        cv2.ellipse(lay, (int(xx), int(cy)), (int(40 * S), int(160 * S * (1 - 0.4 * ph))), 0, -60, 60, (1.0 * (1 - ph), 0.7 * (1 - ph), 0.4 * (1 - ph)), max(3, int(6 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 6 * S)
    cutaway(img, cx, cy, R, 0, 0, core=heat * (0.7 + 0.3 * sq / 0.09), sq=sq, full=True)
    return img + 1.8 * math.exp(-t / 0.12)


def sc_plume(t, d, c, tg):
    img = sky(tg, 0.85)
    hzy = 0.6 * H
    body(img, W * 0.42, hzy + 120 * S, 760 * S, "jup", 0.2 + 0.02 * t, inc=0.06, sun=np.array([-0.85, 0.2, 0.48]) / np.linalg.norm([-0.85, 0.2, 0.48]))
    hz = hzy / 2
    dd = np.maximum(_hy - hz, 1.0)
    u = ((_hx - HW / 2) / dd * 900 + t * 40).astype(f32)
    v = (60000 / dd).astype(f32)
    th, tw = A["eur"].shape[:2]
    gcol = cv2.remap(A["eur"], (u % tw).astype(f32), (v % th).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gcol = gcol * (0.38 + 0.22 * np.clip((_hy - hz) / (HH - hz), 0, 1))[..., None] * np.array([0.95, 0.97, 1.0], f32)
    below = (_hy >= hz)[..., None]
    g = cv2.resize(np.where(below, gcol, 0).astype(f32), (W, H), interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(below.astype(f32)[..., 0], (W, H))[..., None]
    img = img * (1 - m) + g * m
    px, py = W * 0.56, H * 0.66
    lay = np.zeros((HH, HW), f32)
    gscale = 1.0
    for a_, b_, c_, d_ in A["plp"].tolist():
        per = 2.6
        tau = ((t + d_ * per) % per)
        if t < 0.3:
            tau = min(tau, t)
        vx = (a_ - 0.5) * 230; vy = 520 + 300 * b_
        x = px / 2 + vx * tau; y = py / 2 - (vy * tau - 0.5 * 260 * tau * tau) * gscale
        if y > py / 2 + 2:
            continue
        cv2.circle(lay, (int(x), int(y)), 1 + int(2.5 * c_), float(0.35 + 0.5 * c_) * (1 - tau / per * 0.6), -1, cv2.LINE_AA)
    lay = cv2.resize(lay, (W, H))
    lay = lay + cv2.GaussianBlur(lay, (0, 0), 16 * S) * 2.0
    img += lay[..., None] * np.array([0.8, 0.9, 1.05], f32)
    glow(img, px, py, 60 * S, (0.8, 0.9, 1.0), 0.6)
    return img + 1.8 * math.exp(-t / 0.12)


def clipper(img, cx, cy, s):
    lay = np.zeros_like(img)
    P = lambda x, y: (int(cx + x * s), int(cy + y * s))
    for side in (-1, 1):
        for k in range(5):
            x0_ = side * (70 + k * 78); x1_ = side * (70 + k * 78 + 74)
            cv2.rectangle(lay, P(min(x0_, x1_), -32), P(max(x0_, x1_), 32), (0.06, 0.1, 0.25), -1, cv2.LINE_AA)
            for gy in range(-24, 32, 16):
                cv2.line(lay, P(min(x0_, x1_), gy), P(max(x0_, x1_), gy), (0.12, 0.2, 0.42), max(1, int(1.5 * s)), cv2.LINE_AA)
            cv2.rectangle(lay, P(min(x0_, x1_), -32), P(max(x0_, x1_), 32), (0.5, 0.5, 0.52), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.line(lay, P(side * 40, 0), P(side * 70, 0), (0.6, 0.6, 0.6), max(2, int(5 * s)), cv2.LINE_AA)
    cv2.rectangle(lay, P(-40, -45), P(40, 55), (0.72, 0.7, 0.66), -1, cv2.LINE_AA)
    cv2.rectangle(lay, P(-40, 10), P(40, 55), (0.55, 0.45, 0.25), -1, cv2.LINE_AA)
    cv2.ellipse(lay, P(0, -55), (int(62 * s), int(20 * s)), 0, 0, 360, (0.92, 0.92, 0.9), -1, cv2.LINE_AA)
    cv2.ellipse(lay, P(0, -52), (int(62 * s), int(12 * s)), 0, 0, 180, (0.6, 0.6, 0.6), -1, cv2.LINE_AA)
    cv2.line(lay, P(30, 50), P(160, 150), (0.7, 0.7, 0.7), max(1, int(2 * s)), cv2.LINE_AA)
    m = (lay.sum(2) > 0)[..., None]
    img[:] = np.where(m, lay * 1.3, img)


def sc_end(t, d, c, tg):
    under = c[1] - 0.05
    if t < under:
        img = sky(tg, 0.8)
        body(img, W * 0.08, H * 0.12, 520 * S, "jup", 0.3, inc=0.05, gain=0.9)
        body(img, W * 0.5, H * 1.25, 1250 * S, "eur", 0.8 + 0.01 * t)
        k = t / under
        clipper(img, lerp(W * 1.15, W * 0.35, k), H * 0.42 + 40 * S * math.sin(t), 1.15 * S)
        return img
    k = t - under
    y = YY / H
    img = np.array([0.0, 0.03, 0.09], f32) * (1 - y[..., None]) + np.array([0.0, 0.005, 0.02], f32) * y[..., None]
    for a_, b_, c_ in A["shaft"].tolist():
        x0_ = (a_ + 0.02 * math.sin(k * 0.7 + c_ * 6)) * W
        wdt = (30 + 90 * b_) * S
        img += (np.exp(-((XX - x0_ - (YY * 0.12)) / wdt) ** 2) * np.exp(-y / 0.55) * (0.05 + 0.08 * c_))[..., None] * np.array([0.3, 0.6, 0.9], f32)
    ceil = sm((0.06 - y + 0.01 * np.sin(XX / (60 * S))) / 0.04)
    img = img * (1 - ceil[..., None]) + np.array([0.2, 0.35, 0.5], f32) * ceil[..., None]
    lay = np.zeros((HH, HW), f32)
    for a_, b_, c_ in A["snow"].tolist():
        xx = (a_ * HW + 10 * math.sin(k + c_ * 9)) % HW; yy = (b_ * HH + k * 20 * (0.5 + c_)) % HH
        cv2.circle(lay, (int(xx), int(yy)), 1 + int(c_ * 1.5), float(0.15 + 0.3 * c_), -1, cv2.LINE_AA)
    img += cv2.resize(lay, (W, H))[..., None] * np.array([0.4, 0.6, 0.8], f32)
    sx = lerp(-0.4 * W, 1.3 * W, k / 2.8); sy = H * 0.48 + 30 * S * math.sin(k * 1.5)
    sm_ = np.zeros((HH, HW), np.uint8)
    L = int(380 * S / 2)
    cv2.ellipse(sm_, (int(sx / 2), int(sy / 2)), (L, int(L * 0.22)), 3, 0, 360, 255, -1, cv2.LINE_AA)
    tail = np.array([(sx / 2 - L * 0.9, sy / 2), (sx / 2 - L * 1.35, sy / 2 - L * 0.32 * (1 + 0.3 * math.sin(k * 5))), (sx / 2 - L * 1.3, sy / 2 + L * 0.3 * (1 - 0.3 * math.sin(k * 5)))], np.int32)
    cv2.fillPoly(sm_, [tail], 255, cv2.LINE_AA)
    sil = cv2.GaussianBlur(cv2.resize(sm_.astype(f32) / 255, (W, H)), (0, 0), 6 * S)
    img *= (1 - 0.75 * sil)[..., None]
    for j in range(9):
        bx = sx - L * 2 * 0.7 + j * L * 2 * 0.17; by = sy + 10 * S * math.sin(j)
        glow(img, bx, by, 9 * S, (0.2, 0.9, 1.0), 0.9 * (0.6 + 0.4 * math.sin(k * 4 + j)))
    return img + 1.5 * math.exp(-k / 0.1)


RENDER = dict(hook=sc_hook, water=sc_water, heat=sc_heat, plume=sc_plume, end=sc_end)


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

HL = {"ICE", "JUPITER'S", "EUROPA", "HIDDEN", "OCEAN", "TWICE", "WATER", "EARTH'S", "OCEANS", "GRAVITY", "SQUEEZES", "LIQUID",
      "HUBBLE", "PLUMES", "TWO", "HUNDRED", "KILOMETERS", "SPACE", "NASA'S", "CLIPPER", "2030", "SWIMMING"}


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
    hk, wa, he, pl, en = (SC[n] for n in ("hook", "water", "heat", "plume", "end"))
    ICE, BLUE, GOLD, OR = (225, 238, 255), (110, 190, 255), (255, 210, 120), (255, 160, 80)
    if tg < wa["start"]:
        big("EUROPA", 190, 140, ICE, 12)
        if tg > hk["cl"][1]:
            big("HIDDEN OCEAN", 300, 84, BLUE)
    elif tg < he["start"]:
        if tg > wa["cl"][0] + 0.6:
            big("2× EARTH'S WATER", 160, 96, BLUE, 10)
        if tg > wa["start"] + 0.6:
            big("ALL EARTH'S WATER", 1200, 40, (200, 220, 255), 5, x=W * 0.34)
        if tg > wa["cl"][1]:
            big("EUROPA'S OCEAN", 1200, 40, (200, 220, 255), 5, x=W * 0.8)
    elif tg < pl["start"]:
        big("TIDAL HEATING", 190, 108, OR, 10)
        if tg > he["cl"][1]:
            big("OCEAN STAYS LIQUID", 300, 70, BLUE)
    elif tg < en["start"]:
        big("WATER PLUMES", 190, 110, ICE, 10)
        if tg > pl["cl"][1]:
            v = 200 * ease((tg - pl["cl"][1]) / 1.4)
            big(f"{v:.0f} KM HIGH", 300, 90, GOLD)
    else:
        if tg < en["cl"][1] - 0.05:
            big("EUROPA CLIPPER", 190, 104, ICE, 10)
            if tg > en["cl"][0] + 1.3:
                big("ARRIVES 2030", 300, 80, GOLD)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("heat", "end"):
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
