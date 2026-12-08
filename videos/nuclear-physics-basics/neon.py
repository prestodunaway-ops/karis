"""Tiny neon vector-graphics engine: anti-aliased strokes on a float canvas + glow post-process."""
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
f32 = np.float32
SH = 4  # subpixel bits
S = 1 << SH

C = dict(cyan=(0.15, 0.85, 1.0), mag=(1.0, 0.22, 0.72), yel=(1.0, 0.82, 0.22), grn=(0.35, 1.0, 0.45),
         org=(1.0, 0.48, 0.12), pur=(0.62, 0.38, 1.0), red=(1.0, 0.22, 0.22), wht=(0.92, 0.95, 1.0),
         blu=(0.3, 0.5, 1.0), gry=(0.45, 0.5, 0.6))


def col(c, a=1.0):
    c = C[c] if isinstance(c, str) else c
    return tuple(float(v) * a for v in c)


def sm(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def A(t, t0, dur=0.35):
    """Neon 'switch-on' alpha with a short flicker."""
    x = (t - t0) / dur
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    return x if int(x * 7) % 2 == 0 else x * 0.2


def F(t, t0, dur=0.4):
    return 1 - sm((t - t0) / dur)


def P(t, t0, dur):
    return sm((t - t0) / dur)


def _p(pt):
    return (int(round(pt[0] * S)), int(round(pt[1] * S)))


def line(img, p0, p1, c, a=1.0, th=3, prog=1.0):
    if a <= 0.003 or prog <= 0:
        return
    p1 = (p0[0] + (p1[0] - p0[0]) * prog, p0[1] + (p1[1] - p0[1]) * prog)
    cv2.line(img, _p(p0), _p(p1), col(c, a), th, cv2.LINE_AA, SH)


def circle(img, c0, r, c, a=1.0, th=3, prog=1.0, start=-90, fill=0.0):
    if a <= 0.003 or prog <= 0 or r <= 0:
        return
    if fill > 0:
        cv2.circle(img, _p(c0), int(r * S), col(c, a * fill), -1, cv2.LINE_AA, SH)
    if th > 0:
        if prog >= 1:
            cv2.circle(img, _p(c0), int(r * S), col(c, a), th, cv2.LINE_AA, SH)
        else:
            cv2.ellipse(img, _p(c0), (int(r * S), int(r * S)), 0, start, start + 360 * prog, col(c, a), th, cv2.LINE_AA, SH)


def dot(img, c0, r, c, a=1.0):
    if a > 0.003:
        cv2.circle(img, _p(c0), max(1, int(r * S)), col(c, a), -1, cv2.LINE_AA, SH)


def ellipse(img, c0, ax, ang, c, a=1.0, th=3, prog=1.0, start=0):
    if a <= 0.003 or prog <= 0:
        return
    cv2.ellipse(img, _p(c0), (int(ax[0] * S), int(ax[1] * S)), ang, start, start + 360 * prog, col(c, a), th, cv2.LINE_AA, SH)


def poly(img, pts, c, a=1.0, th=3, prog=1.0, closed=False):
    if a <= 0.003 or prog <= 0 or len(pts) < 2:
        return
    pts = np.asarray(pts, np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    if prog < 1:
        seg = np.hypot(*np.diff(pts, axis=0).T)
        cum = np.concatenate([[0], np.cumsum(seg)])
        L = cum[-1] * prog
        k = int(np.searchsorted(cum, L))
        k = max(1, min(k, len(pts) - 1))
        fr = (L - cum[k - 1]) / max(seg[k - 1], 1e-9)
        end = pts[k - 1] + (pts[k] - pts[k - 1]) * fr
        pts = np.vstack([pts[:k], end])
    cv2.polylines(img, [np.round(pts * S).astype(np.int32)], False, col(c, a), th, cv2.LINE_AA, SH)


def rect(img, x0, y0, x1, y1, c, a=1.0, th=3, prog=1.0, fill=0.0):
    if fill > 0 and a > 0:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), col(c, a * fill), -1)
    poly(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], c, a, th, prog, closed=True)


def arrow(img, p0, p1, c, a=1.0, th=3, prog=1.0, head=18):
    if a <= 0.003 or prog <= 0:
        return
    e = (p0[0] + (p1[0] - p0[0]) * prog, p0[1] + (p1[1] - p0[1]) * prog)
    line(img, p0, e, c, a, th)
    ang = math.atan2(e[1] - p0[1], e[0] - p0[0])
    for s in (2.6, -2.6):
        line(img, e, (e[0] + head * math.cos(ang + s), e[1] + head * math.sin(ang + s)), c, a, th)


def spring(img, p0, p1, c, a=1.0, th=2, n=7, amp=6, phase=0.0, prog=1.0):
    d = np.array(p1, float) - np.array(p0, float)
    L = np.hypot(*d) + 1e-9
    nv = np.array([-d[1], d[0]]) / L
    s = np.linspace(0, prog, 60)
    off = amp * np.sin(s * n * 2 * np.pi + phase) * np.sin(np.pi * np.clip(s, 0, 1))
    pts = np.array(p0)[None] + d[None] * s[:, None] + nv[None] * off[:, None]
    poly(img, pts, c, a, th)


def dashed(img, p0, p1, c, a=1.0, th=2, dash=14, gap=10, offset=0.0):
    d = np.array(p1, float) - np.array(p0, float)
    L = np.hypot(*d)
    if L < 1:
        return
    u = d / L
    s = -((offset) % (dash + gap))
    while s < L:
        s0, s1 = max(s, 0), min(s + dash, L)
        if s1 > s0:
            line(img, tuple(np.array(p0) + u * s0), tuple(np.array(p0) + u * s1), c, a, th)
        s += dash + gap


# ---------------------------------------------------------------- text
FONTS = {"bold": "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
         "black": "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf",
         "semi": "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
         "light": "/usr/share/fonts/opentype/inter/Inter-Medium.otf"}
_tc, _fc = {}, {}


def _font(name, size):
    k = (name, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONTS[name], size)
    return _fc[k]


def _mask(s, size, font, rot):
    k = (s, size, font, rot)
    if k not in _tc:
        if len(_tc) > 1500:  # live counters create new strings every frame: keep the cache bounded
            _tc.clear()
        f = _font(font, size)
        x0, y0, x1, y1 = f.getbbox(s)
        pad = 6
        im = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - x0, pad - y0), s, font=f, fill=255)
        m = np.asarray(im, f32) / 255.0
        if rot:
            m = np.ascontiguousarray(np.rot90(m, rot))
        _tc[k] = m
    return _tc[k]


def text(img, s, pos, size, c, a=1.0, anchor="mm", font="bold", rot=0):
    if a <= 0.003 or not s:
        return
    m = _mask(s, size, font, rot)
    h, w = m.shape
    x, y = pos
    x0 = int(x - (w / 2 if anchor[0] == "m" else (w if anchor[0] == "r" else 0)))
    y0 = int(y - (h / 2 if anchor[1] == "m" else (h if anchor[1] == "b" else 0)))
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if X1 <= X0 or Y1 <= Y0:
        return
    sub = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * np.array(col(c, a), f32)
    reg = img[Y0:Y1, X0:X1]
    np.maximum(reg, sub, out=reg)


def text_width(s, size, font="bold"):
    return _mask(s, size, font, 0).shape[1] - 12


# ---------------------------------------------------------------- particles
_pack = {}


def pack(n, seed=0):
    k = (n, seed)
    if k not in _pack:
        i = np.arange(n)
        r = 1.0 * np.sqrt(i + 0.5)
        th = i * 2.39996323 + seed
        pts = np.stack([r * np.cos(th), r * np.sin(th)], 1)
        rng = np.random.default_rng(seed + 100)
        order = rng.permutation(n)
        _pack[k] = (pts, order)
    return _pack[k]


def nucleus(img, cx, cy, Z, N, rn, a=1.0, t=0.0, seed=0, jit=0.0, offsets=None, plus=None):
    """Draw Z protons (magenta) and N neutrons (cyan). Returns absolute positions and proton mask."""
    n = Z + N
    pts, order = pack(n, seed)
    is_p = np.zeros(n, bool)
    is_p[order[:Z]] = True
    xy = pts * rn * 1.85 + np.array([cx, cy])
    if jit:
        k = np.arange(n)
        xy = xy + jit * np.stack([np.sin(t * 9 + k * 1.7), np.cos(t * 8 + k * 2.3)], 1)
    if offsets is not None:
        xy = xy + offsets
    th = max(1, int(rn / 7))
    if plus is None:
        plus = rn >= 22
    for i in np.argsort(-np.hypot(*(xy - [cx, cy]).T)):
        c = "mag" if is_p[i] else "cyan"
        circle(img, xy[i], rn, c, a, th, fill=0.28)
        if plus and is_p[i]:
            q = rn * 0.38
            line(img, (xy[i][0] - q, xy[i][1]), (xy[i][0] + q, xy[i][1]), "wht", a * 0.8, max(1, th - 1))
            line(img, (xy[i][0], xy[i][1] - q), (xy[i][0], xy[i][1] + q), "wht", a * 0.8, max(1, th - 1))
    return xy, is_p


def nuc_radius(n, rn):
    return rn * 1.85 * math.sqrt(n) + rn


# ---------------------------------------------------------------- post
YY, XX = np.mgrid[0:H, 0:W].astype(f32)


def make_bg():
    bg = np.zeros((H, W, 3), f32) + np.array([0.010, 0.008, 0.026], f32)
    grid = ((XX % 80) < 1.2) | ((YY % 80) < 1.2)
    bg += grid[..., None] * np.array([0.022, 0.012, 0.04], f32)
    vig = 1 - 0.55 * (((XX - W / 2) / W) ** 2 + ((YY - H / 2) / H) ** 2) * 2
    return bg * vig[..., None].clip(0.3, 1)


BG = make_bg()


def post(img):
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g1 = cv2.GaussianBlur(img, (0, 0), 2.5)
    g2 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (W, H), interpolation=cv2.INTER_LINEAR)
    g3 = cv2.resize(cv2.GaussianBlur(small, (0, 0), 22), (W, H), interpolation=cv2.INTER_LINEAR)
    x = img * 0.9 + g1 * 0.9 + g2 * 1.4 + g3 * 0.9
    lum = x.max(-1, keepdims=True)
    x = x + np.maximum(lum - 0.85, 0) * 0.45  # white-hot cores
    x = 1 - np.exp(-x * 1.25)
    x = BG + x * (1 - BG)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)
