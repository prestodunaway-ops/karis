"""'Pale Blue Dot' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
An emotional cut: Voyager turns around for one last look, the camera viewfinder powers down, the scattered-light
frame where Earth is a fraction of a pixel, a slow push into the dot until it becomes Earth, then the cameras go dark.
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
_PROBE_SRC = None


def probe(img, cx, cy, s, ang=0.0, light=1.0, beacon=0.0):
    """Voyager-like spacecraft: big white dish, decagonal bus, RTG boom, magnetometer boom, antennas."""
    lay = np.zeros_like(img)
    ca, sa = math.cos(ang), math.sin(ang)

    def P(x, y):
        return (int(cx + (x * ca - y * sa) * s), int(cy + (x * sa + y * ca) * s))
    lw = lambda k: max(2, int(k * s / 100))
    cv2.line(lay, P(0.1, 0.25), P(3.6, -1.15), (0.55, 0.52, 0.48), lw(1.5), cv2.LINE_AA)
    for k in np.linspace(0.2, 1.0, 9):
        cv2.circle(lay, P(0.1 + 3.5 * k, 0.25 - 1.4 * k), lw(1.6), (0.6, 0.58, 0.55), -1, cv2.LINE_AA)
    cv2.line(lay, P(-0.2, 0.35), P(-1.9, 0.75), (0.55, 0.5, 0.45), lw(3), cv2.LINE_AA)
    for k in range(3):
        x0 = -1.15 - k * 0.27; y0 = 0.57 + k * 0.064
        pts = np.array([P(x0, y0 - 0.1), P(x0 - 0.22, y0 - 0.05), P(x0 - 0.22, y0 + 0.15), P(x0, y0 + 0.1)], np.int32)
        cv2.fillConvexPoly(lay, pts, (0.32, 0.28, 0.25), cv2.LINE_AA)
    cv2.line(lay, P(0.25, 0.4), P(1.25, 1.05), (0.55, 0.5, 0.45), lw(3), cv2.LINE_AA)
    cv2.rectangle(lay, P(1.12, 0.95), P(1.42, 1.22), (0.45, 0.42, 0.38), -1, cv2.LINE_AA)
    cv2.line(lay, P(-0.1, 0.45), P(-0.55, 1.2), (0.5, 0.48, 0.45), lw(1.0), cv2.LINE_AA)
    cv2.line(lay, P(0.0, 0.45), P(0.3, 1.25), (0.5, 0.48, 0.45), lw(1.0), cv2.LINE_AA)
    bus = np.array([P(0.42 * math.cos(a), 0.4 + 0.13 * math.sin(a)) for a in np.linspace(0, TAU, 11)[:-1]], np.int32)
    bus2 = np.array([P(0.42 * math.cos(a), 0.55 + 0.13 * math.sin(a)) for a in np.linspace(0, TAU, 11)[:-1]], np.int32)
    cv2.fillPoly(lay, [np.vstack([bus[5:], bus[:1], bus2[:1][::-1], bus2[5:][::-1]])], (0.42, 0.36, 0.22), cv2.LINE_AA)
    cv2.fillPoly(lay, [bus2], (0.5, 0.42, 0.25), cv2.LINE_AA)
    cv2.fillPoly(lay, [bus], (0.62, 0.55, 0.38), cv2.LINE_AA)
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
    if beacon > 0:
        q = P(1.3, 1.12)
        glow(img, q[0], q[1], 10 * S, (0.4, 0.8, 1.0), beacon * 2.0)


def heart(tg):
    """Heartbeat envelope (lub-dub every 1.1 s) used for picture pulse; the music hits the same beats."""
    if tg > 16.4 and tg < 23.6:
        return 0.0
    ph = (tg - 0.5) % 1.1
    return math.exp(-(ph / 0.06) ** 2) + 0.6 * math.exp(-((ph - 0.26) / 0.06) ** 2)


DOTX, DOTY = 0.5 * W, 0.42 * H


def bands(z, t):
    """Pale-blue-dot style frame: dark field crossed by scattered-sunlight bands, zoomed by z about the dot."""
    sc = 2.0
    x = (np.arange(0, W, sc, dtype=f32) - DOTX) / z; y = (np.arange(0, H, sc, dtype=f32) - DOTY) / z
    X, Y = np.meshgrid(x, y)
    img = np.zeros(X.shape + (3,), f32)
    ang = math.radians(-58)
    u = X * math.cos(ang) + Y * math.sin(ang); v = -X * math.sin(ang) + Y * math.cos(ang)
    gr = A["grain"]
    for off, wdt, col, amp in ((0.0, 70, (0.75, 0.55, 0.4), 0.5), (-420, 45, (0.45, 0.55, 0.75), 0.3), (520, 90, (0.6, 0.42, 0.35), 0.22), (950, 35, (0.4, 0.5, 0.7), 0.2)):
        d = (v - off * S) / (wdt * S)
        mx = ((u / (900 * S) * 1024) % 1024).astype(f32); my = ((v / (12 * S)) % 1024).astype(f32)
        streak = cv2.remap(gr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        img += (np.exp(-d * d) * amp * (0.6 + 0.8 * streak))[..., None] * np.array(col, f32)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    return img * 0.32


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.6, zoom=1 + 0.03 * t)
    glow(img, W * 0.2, H * 0.78, 14 * S, (1.0, 0.92, 0.8), 1.6)
    glow(img, W * 0.2, H * 0.78, 90 * S, (1.0, 0.7, 0.4), 0.12)
    k = ease((t - c[2] + 0.2) / 2.2)
    s = lerp(220, 330, ease(t / d)) * S
    ang = lerp(-2.6, -0.45, k)
    probe(img, lerp(W * 0.52, W * 0.5, k), lerp(H * 0.36, H * 0.42, k), s, ang=ang, light=lerp(0.35, 0.95, k))
    return img


def hud(img, t, power, rec=True):
    lay = np.zeros_like(img)
    m, L, th = 90 * S, 120 * S, max(3, int(5 * S))
    col = (0.85, 0.85, 0.85)
    for sx, sy in ((m, m * 1.6), (W - m, m * 1.6), (m, H - m * 2.2), (W - m, H - m * 2.2)):
        dx = L if sx < W / 2 else -L; dy = L if sy < H / 2 else -L
        cv2.line(lay, (int(sx), int(sy)), (int(sx + dx), int(sy)), col, th, cv2.LINE_AA)
        cv2.line(lay, (int(sx), int(sy)), (int(sx), int(sy + dy)), col, th, cv2.LINE_AA)
    bx, by = int(W - m - 200 * S), int(H - m * 2.2 - 90 * S)
    cv2.rectangle(lay, (bx, by), (bx + int(160 * S), by + int(60 * S)), col, th, cv2.LINE_AA)
    nb = int(math.ceil(power * 4))
    for i in range(nb):
        c_ = (1.0, 0.25, 0.2) if power < 0.3 else (0.85, 0.85, 0.85)
        cv2.rectangle(lay, (bx + int((10 + 37 * i) * S), by + int(10 * S)), (bx + int((40 + 37 * i) * S), by + int(50 * S)), c_, -1, cv2.LINE_AA)
    img += lay * 0.7
    if rec and (t % 1.0) < 0.6:
        glow(img, m + 40 * S, H - m * 2.2 - 60 * S, 14 * S, (1.0, 0.1, 0.08), 3.0)


def sc_far(t, d, c, tg):
    img = sky(tg, 0.75, zoom=1.0 + 0.01 * t)
    k = ease(t / d)
    glow(img, W * 0.3, H * 0.62, 9 * S, (1.0, 0.92, 0.8), 2.4)
    glow(img, W * 0.3, H * 0.62, 60 * S, (1.0, 0.7, 0.4), 0.1)
    lay = np.zeros_like(img)
    px, py = W * 0.68, H * 0.3
    for j in range(40):
        a0 = j / 40; a1 = a0 + 0.012
        cv2.line(lay, (int(lerp(px, W * 0.3, a0)), int(lerp(py, H * 0.62, a0))), (int(lerp(px, W * 0.3, a1)), int(lerp(py, H * 0.62, a1))), (0.4, 0.5, 0.7), max(2, int(3 * S)), cv2.LINE_AA)
    img += lay * 0.5
    dim = 1 - 0.75 * ease((t - c[1]) / 2.5)
    probe(img, px, py, 70 * S, ang=-0.4, light=0.8 * dim, beacon=dim)
    hud(img, t, max(0.05, 1 - ease((t - c[1]) / (c[2] - c[1] + 0.2)) * 0.95))
    fl = math.exp(-max(0, t - c[2] - 0.15) / 0.12) if t > c[2] + 0.15 else 0
    return img + fl * 2.0


def sc_photo(t, d, c, tg):
    z = math.exp(lerp(0, math.log(6), ease(t / d) * 0.7 + 0.3 * t / d))
    img = bands(z, t)
    r = 2.2 * S * z ** 0.85
    glow(img, DOTX, DOTY, r, (0.55, 0.7, 1.0), 1.4)
    glow(img, DOTX, DOTY, r * 3, (0.4, 0.55, 0.9), 0.25)
    k = ease((t - c[1] - 0.6) / 0.5)
    if k > 0:
        lay = np.zeros_like(img)
        cv2.circle(lay, (int(DOTX), int(DOTY)), int(lerp(300, 90, k) * S), (0.9, 0.9, 0.95), max(2, int(4 * S)), cv2.LINE_AA)
        img += lay * k * 0.7
    return img


def sc_dot(t, d, c, tg):
    z = 6 * math.exp(t * 0.25)
    k = ease(t / d)
    img = bands(z, t) * (1 - 0.7 * k)
    R = lerp(14, 470, ease(t / d) * 0.8 + 0.2 * (t / d)) * S
    a = ease(t / 1.2)
    glow(img, DOTX, DOTY, R * 1.15, (0.35, 0.55, 1.0), 0.18 * a)
    e = np.zeros_like(img)
    draw_earth(e, DOTX, DOTY, R, 2.2 + 0.03 * t)
    img = img + e * a
    return img


def sc_end(t, d, c, tg):
    img = sky(tg, 0.6, drift=(-12, 6))
    k = ease(t / d)
    dim = 1 - ease((t - c[0] - 0.3) / 0.9) * 0.9
    probe(img, lerp(W * 0.5, W * 0.56, k), lerp(H * 0.42, H * 0.38, k), lerp(260, 200, k) * S, ang=0.35 + 0.04 * t, light=0.85 * max(dim, 0.25), beacon=dim)
    return img


RENDER = dict(hook=sc_hook, far=sc_far, photo=sc_photo, dot=sc_dot, end=sc_end)


def scene_img(i, tg):
    s = SCENES[i]
    img = RENDER[s["name"]](tg - s["start"], s["end"] - s["start"], [x - s["start"] for x in s["cl"]], tg)
    return img * (1 + 0.06 * heart(tg))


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

HL = {"1990", "FOREVER", "HOME", "SIX", "BILLION", "DARK", "GOOD", "FINAL", "PIXEL", "LOVED", "SUNRISE", "ALL", "THERE", "NEVER", "AGAIN"}
CUT = 27.3


def overlay(fr, tg):
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    for t0, t1, words in CHUNKS:
        if t0 <= tg < t1:
            k = min(1, (tg - t0) / 0.18)
            size = 100
            tot = sum(dr.textlength(w_, font=font(size)) for w_ in words) + size * S * 0.28 * (len(words) - 1)
            if tot > W * 0.86:
                size = size * W * 0.86 / tot; tot = W * 0.86
            x = W / 2 - tot / 2
            y = H * 0.72 + (1 - k) * 18 * S
            for w_ in words:
                hl = w_.strip("?!.,") in HL
                base = (255, 214, 140) if hl else (255, 255, 255)
                colr = tuple(int(v * k) for v in base)
                dr.text((x, y), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(5, int(size * S) // 12), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * S * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=6, a=1.0):
        c_ = tuple(int(v * a) for v in col)
        dr.text((W / 2, y * S), s, font=font(sz), anchor="mm", fill=c_, stroke_width=int(sw * S), stroke_fill=(0, 0, 0))
    hk, fa, ph, dt, en = (SC[n] for n in ("hook", "far", "photo", "dot", "end"))
    if tg < fa["start"]:
        big("FEBRUARY 14, 1990", 230, 64, (220, 225, 235), 5, min(1, max(0, tg - 0.3) / 0.6))
    elif tg < ph["start"]:
        v = 6.0 * ease((tg - fa["start"] - 0.2) / 2.0)
        big(f"{v:.1f} BILLION KM FROM HOME", 230, 66, (220, 225, 235), 5)
    elif tg < dt["start"]:
        if tg > ph["cl"][1] + 1.0:
            big("0.12 PIXEL", 230, 80, (170, 200, 255), 6, min(1, (tg - ph["cl"][1] - 1.0) / 0.5))
    return np.asarray(im)


# ------------------------------------------------------------------ post + render loop
GRAIN = np.random.default_rng(9).normal(0, 1, (6, H // 2, W // 2)).astype(f32)


def post(img, fi):
    img = np.maximum(img, 0)
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(small - 0.7, 0)
    img = img + cv2.resize(cv2.GaussianBlur(br, (0, 0), 3) * 0.5 + cv2.GaussianBlur(br, (0, 0), 14) * 0.7, (W, H))
    x = img * (VIG ** 1.6) * 1.05
    x = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1) ** (1 / 2.2) + cv2.resize(GRAIN[fi % 6], (W, H), interpolation=cv2.INTER_NEAREST)[..., None] * 0.008
    x = x * np.array([0.97, 1.0, 1.04], f32)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def frame(fi):
    tg = fi / FPS
    i = max(k for k, s in enumerate(SCENES) if s["start"] <= tg or k == 0)
    img = scene_img(i, tg)
    s = SCENES[i]
    XF = {"far": 0.5, "photo": 0.35, "dot": 0.6, "end": 0.5}
    xf = XF.get(s["name"], 0)
    if i > 0 and tg - s["start"] < xf:
        a = ease((tg - s["start"]) / xf)
        img = img * a + scene_img(i - 1, tg) * (1 - a)
    out = overlay(post(img, fi), tg).astype(f32)
    fade = 1 - ease((tg - (CUT - 1.3)) / 1.1)
    return (out * max(fade, 0)).astype(np.uint8)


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
