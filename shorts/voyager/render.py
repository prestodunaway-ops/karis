"""'Voyager 1' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
A vector-drawn Voyager probe, a zoom out past the planets' orbits to its distance, a light-speed signal crawling home,
glowing RTGs, the spinning Golden Record, and the probe drifting toward a distant star.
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


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=201)}
    A["ecol"], A["ecloud"], _, _ = assets.make_earth(2048, 1024)
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    A["grain"] = fbm(1024, 1024, 40, 40, 5, 0.6, seed=211)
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
def probe(img, cx, cy, s, ang=0.0, rtg=0.0, light=1.0):
    """Voyager-like spacecraft: big white dish, decagonal bus, RTG boom, magnetometer boom, antennas."""
    lay = np.zeros_like(img)
    ca, sa = math.cos(ang), math.sin(ang)

    def P(x, y):
        return (int(cx + (x * ca - y * sa) * s), int(cy + (x * sa + y * ca) * s))
    lw = lambda k: max(2, int(k * s / 100))
    # magnetometer boom (long, thin, towards upper right)
    cv2.line(lay, P(0.1, 0.25), P(3.6, -1.15), (0.55, 0.52, 0.48), lw(1.5), cv2.LINE_AA)
    for k in np.linspace(0.2, 1.0, 9):
        q = (0.1 + 3.5 * k, 0.25 - 1.4 * k)
        cv2.circle(lay, P(*q), lw(1.6), (0.6, 0.58, 0.55), -1, cv2.LINE_AA)
    # RTG boom to the left with three canisters
    cv2.line(lay, P(-0.2, 0.35), P(-1.9, 0.75), (0.55, 0.5, 0.45), lw(3), cv2.LINE_AA)
    for k in range(3):
        x0 = -1.15 - k * 0.27; y0 = 0.57 + k * 0.064
        pts = np.array([P(x0, y0 - 0.1), P(x0 - 0.22, y0 - 0.05), P(x0 - 0.22, y0 + 0.15), P(x0, y0 + 0.1)], np.int32)
        cv2.fillConvexPoly(lay, pts, (0.32, 0.28, 0.25), cv2.LINE_AA)
        for f in range(4):
            cv2.line(lay, P(x0 - 0.05 * f - 0.02, y0 - 0.12), P(x0 - 0.05 * f - 0.02, y0 + 0.14), (0.2, 0.18, 0.16), lw(1.2), cv2.LINE_AA)
    # science boom down-right with scan platform
    cv2.line(lay, P(0.25, 0.4), P(1.25, 1.05), (0.55, 0.5, 0.45), lw(3), cv2.LINE_AA)
    cv2.rectangle(lay, P(1.12, 0.95), P(1.42, 1.22), (0.45, 0.42, 0.38), -1, cv2.LINE_AA)
    cv2.circle(lay, P(1.3, 1.12), lw(5), (0.08, 0.08, 0.1), -1, cv2.LINE_AA)
    # long whip antennas
    cv2.line(lay, P(-0.1, 0.45), P(-0.55, 1.2), (0.5, 0.48, 0.45), lw(1.0), cv2.LINE_AA)
    cv2.line(lay, P(0.0, 0.45), P(0.3, 1.25), (0.5, 0.48, 0.45), lw(1.0), cv2.LINE_AA)
    # decagonal bus
    bus = np.array([P(0.42 * math.cos(a), 0.4 + 0.13 * math.sin(a)) for a in np.linspace(0, TAU, 11)[:-1]], np.int32)
    bus2 = np.array([P(0.42 * math.cos(a), 0.55 + 0.13 * math.sin(a)) for a in np.linspace(0, TAU, 11)[:-1]], np.int32)
    cv2.fillPoly(lay, [np.vstack([bus[5:], bus[:1], bus2[:1][::-1], bus2[5:][::-1]])], (0.42, 0.36, 0.22), cv2.LINE_AA)
    cv2.fillPoly(lay, [bus2], (0.5, 0.42, 0.25), cv2.LINE_AA)
    cv2.fillPoly(lay, [bus], (0.62, 0.55, 0.38), cv2.LINE_AA)
    # dish (seen slightly from below), with shaded bowl and feed
    dh = 0.36
    cv2.ellipse(lay, P(0, 0), (int(1.0 * s), int(dh * s)), math.degrees(ang), 0, 360, (0.92, 0.92, 0.9), -1, cv2.LINE_AA)
    cv2.ellipse(lay, P(0, 0.04), (int(0.86 * s), int(dh * 0.78 * s)), math.degrees(ang), 0, 360, (0.78, 0.79, 0.8), -1, cv2.LINE_AA)
    cv2.ellipse(lay, P(0, 0.08), (int(0.55 * s), int(dh * 0.48 * s)), math.degrees(ang), 0, 360, (0.66, 0.67, 0.7), -1, cv2.LINE_AA)
    cv2.ellipse(lay, P(0, 0), (int(1.0 * s), int(dh * s)), math.degrees(ang), 0, 360, (0.5, 0.5, 0.5), lw(2), cv2.LINE_AA)
    for a in (0.6, 2.5, 4.4):
        cv2.line(lay, P(0.8 * math.cos(a), 0.05 + dh * 0.8 * math.sin(a)), P(0, -0.42), (0.6, 0.6, 0.6), lw(1.3), cv2.LINE_AA)
    cv2.circle(lay, P(0, -0.42), lw(5), (0.75, 0.72, 0.65), -1, cv2.LINE_AA)
    lay *= light
    m = (lay.max(-1, keepdims=True) > 0).astype(f32)
    img[:] = img * (1 - m) + lay
    if rtg > 0:
        for k in range(3):
            x0 = -1.15 - k * 0.27 - 0.11; y0 = 0.57 + k * 0.064 + 0.02
            q = P(x0, y0)
            glow(img, q[0], q[1], 0.18 * s, (1.0, 0.45, 0.12), rtg)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1 + 0.02 * t)
    glow(img, W * 0.12, H * 0.08, 30 * S, (1.0, 0.9, 0.75), 2.0)
    s = lerp(300, 360, ease(t / d)) * S
    probe(img, W * 0.47, H * 0.42, s, ang=-0.12 + 0.03 * t, light=1.0)
    return img


def sc_far(t, d, c, tg):
    img = sky(tg, 0.6)
    k = ease(t / (c[1] - 0.2))
    z = lerp(1.0, 0.012, k)
    sx, sy = W * 0.5, H * 0.62
    lay = np.zeros_like(img)
    for au in (1, 1.52, 5.2, 9.5, 19.2, 30.1):
        r = au * 120 * S * z
        if 6 * S < r < W * 2:
            cv2.ellipse(lay, (int(sx), int(sy)), (int(r), int(r * 0.42)), 0, 0, 360, (0.25, 0.4, 0.65), max(2, int(3 * S)), cv2.LINE_AA)
    vx, vy = sx + 163 * 120 * S * z * 0.35, sy - 163 * 120 * S * z * 0.42
    vx, vy = min(vx, W * 0.75 + (vx - W * 0.75) * 0.0), vy
    vx = lerp(sx + 0.35 * 163 * 120 * S, W * 0.72, k); vy = lerp(sy - 0.42 * 163 * 120 * S, H * 0.18, k)
    cv2.line(lay, (int(sx), int(sy)), (int(vx), int(vy)), (0.5, 0.6, 0.8), max(2, int(3 * S)), cv2.LINE_AA)
    img += lay * (0.6 + 0.4 * k)
    glow(img, sx, sy, max(14 * S, 80 * S * z), (1.0, 0.85, 0.55), 2.0)
    ex, ey = sx + 120 * S * z, sy
    glow(img, ex, ey, 8 * S, (0.4, 0.7, 1.2), 2.0 * (1 - k * 0.5))
    glow(img, vx, vy, 10 * S, (1.0, 1.0, 1.0), 2.5)
    if t > c[1] - 0.1:
        kk = ((t - c[1] + 0.1) / 1.4) % 1.0
        px, py = lerp(vx, sx, kk), lerp(vy, sy, kk)
        for j in range(6):
            q = max(0, kk - j * 0.015)
            glow(img, lerp(vx, sx, q), lerp(vy, sy, q), (14 - 2 * j) * S, (0.4, 1.0, 0.7), 1.5 - 0.2 * j)
    return img + 1.5 * math.exp(-t / 0.12)


def bar(img, x, y, w, h, frac, col):
    lay = np.zeros_like(img)
    cv2.rectangle(lay, (int(x), int(y)), (int(x + w), int(y + h)), (0.25, 0.25, 0.3), max(2, int(4 * S)), cv2.LINE_AA)
    if frac > 0:
        cv2.rectangle(lay, (int(x + 6 * S), int(y + 6 * S)), (int(x + 6 * S + (w - 12 * S) * frac), int(y + h - 6 * S)), col, -1, cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 6 * S) * 0.5


def sc_power(t, d, c, tg):
    img = sky(tg, 0.6)
    s = 470 * S
    probe(img, W * 0.62, H * 0.38, s, ang=-0.25 + 0.02 * t, rtg=0.6 + 0.25 * math.sin(t * 5), light=0.85)
    return img + 1.5 * math.exp(-t / 0.12)


_ry, _rx = np.mgrid[0:1400, 0:1400].astype(f32)
_rr = np.sqrt((_rx - 700) ** 2 + (_ry - 700) ** 2) / 700; _rth = np.arctan2(_ry - 700, _rx - 700)


def record_tex(t):
    gr = A["grain"]
    g = cv2.resize(gr, (1400, 1400))
    grooves = 0.75 + 0.25 * np.cos(_rr * 900 + g * 2)
    sweep = 0.4 * t + 0.8
    spec = np.clip(np.cos(2 * (_rth - sweep)), 0, 1) ** 6 * 1.6 + np.clip(np.cos(2 * (_rth - sweep + 1.3)), 0, 1) ** 10 * 0.5
    gold = np.array([1.0, 0.72, 0.28], f32)
    base = (0.28 + 0.12 * g) * grooves * (1 + spec)
    col = base[..., None] * gold
    lab = _rr < 0.34
    col[lab] = ((0.5 + 0.2 * g[lab] + 0.4 * np.clip(np.cos(2 * (_rth[lab] - sweep)), 0, 1) ** 4)[..., None] * gold * 1.1)
    col *= np.where(np.abs(_rr - 0.34) < 0.004, 0.4, 1.0)[..., None]
    a = np.clip((1 - _rr) * 700, 0, 1) * np.clip((_rr - 0.025) * 700, 0, 1)
    col = col * a[..., None]
    lay = np.zeros((1400, 1400, 3), f32)
    rng = np.random.default_rng(3)
    for k in range(14):
        an = rng.uniform(0, TAU); ln = rng.uniform(0.08, 0.3)
        cv2.line(lay, (700, 700), (int(700 + math.cos(an) * ln * 700), int(700 + math.sin(an) * ln * 700)), (0.2, 0.12, 0.04), 3, cv2.LINE_AA)
    cv2.circle(lay, (700, 1020), 26, (0.2, 0.12, 0.04), 3, cv2.LINE_AA); cv2.circle(lay, (760, 1020), 26, (0.2, 0.12, 0.04), 3, cv2.LINE_AA)
    col = col - lay * 1.5
    return np.clip(col, 0, None), a


def sc_record(t, d, c, tg):
    img = sky(tg, 0.4)
    col, a = record_tex(t)
    size = int(lerp(0.78, 0.92, ease(t / d)) * W)
    tilt = lerp(0.55, 0.95, ease(t / d))
    M = np.array([[size / 1400, 0, W / 2 - size / 2], [0, size / 1400 * tilt, H * 0.42 - size * tilt / 2]], f32)
    rec = cv2.warpAffine(col, M, (W, H), flags=cv2.INTER_AREA)
    al = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    img = img * (1 - al) + rec
    glow(img, W / 2, H * 0.42, size * 0.5, (1.0, 0.7, 0.3), 0.06)
    return img + 1.5 * math.exp(-t / 0.12)


def sc_end(t, d, c, tg):
    img = sky(tg, 0.75, drift=(-30, 12))
    k = ease(t / d)
    sx, sy = W * 0.66, H * 0.25
    glow(img, sx, sy, lerp(30, 70, k) * S, (1.0, 0.82, 0.6), 2.4)
    glow(img, sx, sy, lerp(150, 380, k) * S, (1.0, 0.6, 0.35), 0.25)
    lay = np.zeros_like(img)
    for j in range(2):
        a = j * math.pi / 2 + 0.3
        L = lerp(200, 520, k) * S
        cv2.line(lay, (int(sx - math.cos(a) * L), int(sy - math.sin(a) * L)), (int(sx + math.cos(a) * L), int(sy + math.sin(a) * L)), (1.0, 0.85, 0.65), max(2, int(3 * S)), cv2.LINE_AA)
    img += cv2.GaussianBlur(lay, (0, 0), 3 * S) * 0.5
    s = lerp(230, 150, k) * S
    probe(img, lerp(W * 0.36, W * 0.46, k), lerp(H * 0.5, H * 0.42, k), s, ang=-0.5 + 0.05 * t, light=0.6)
    return img


RENDER = dict(hook=sc_hook, far=sc_far, power=sc_power, record=sc_record, end=sc_end)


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

HL = {"VOYAGER", "1", "FARTHEST", "HUMANS", "TWENTY-FOUR", "BILLION", "KILOMETERS", "TWENTY-TWO", "HOURS", "TWO", "HUNDRED",
      "WATTS", "SIXTY-NINE", "KILOBYTES", "GOLDEN", "RECORD", "MUSIC", "GREETINGS", "EARTH", "FORTY", "THOUSAND", "YEARS", "STAR"}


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
    hk, fa, pw, rc, en = (SC[n] for n in ("hook", "far", "power", "record", "end"))
    GOLD, BLUE, GREEN, WHITE, OR = (255, 205, 110), (150, 205, 255), (120, 255, 170), (255, 255, 255), (255, 160, 80)
    if tg < fa["start"]:
        big("VOYAGER 1", 180, 136, GOLD, 12)
        if tg > hk["cl"][1]:
            big("LAUNCHED 1977", 300, 70, WHITE)
    elif tg < pw["start"]:
        v = 24.9 * ease((tg - fa["start"] - 0.2) / 2.4)
        big(f"{v:.1f} BILLION KM", 170, 96, GOLD, 10)
        if tg > fa["cl"][1] - 0.1:
            h = 23 * ease((tg - fa["cl"][1]) / 2.0)
            big(f"SIGNAL DELAY: {h:.0f} H", 280, 66, GREEN)
        big("SUN", 1290, 40, (255, 220, 160), 5, x=W * 0.5)
    elif tg < rc["start"]:
        big("≈200 WATTS", 200, 120, OR, 11, x=W * 0.5)
        if tg > pw["cl"][1]:
            big("69 KB MEMORY", 1150, 100, BLUE, 10)
            big("A PHONE HAS ~100,000× MORE RAM", 1240, 46, WHITE, 5)
    elif tg < en["start"]:
        big("THE GOLDEN RECORD", 180, 96, GOLD, 10)
        if tg > rc["cl"][1]:
            big("55 LANGUAGES · 90 MIN MUSIC", 290, 56, WHITE, 6)
    else:
        if tg < en["cl"][1]:
            v = 40000 * ease((tg - en["start"] - 0.2) / 1.6)
            big(f"+{v:,.0f} YEARS", 1150, 100, GOLD, 10)
        else:
            big("GLIESE 445", 1150, 100, (255, 200, 150), 10)
            big("1.6 LIGHT-YEARS AWAY AT CLOSEST", 1240, 44, WHITE, 5)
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
