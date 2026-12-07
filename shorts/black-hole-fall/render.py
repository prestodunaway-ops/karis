"""Render the Short's video frames and pipe them to ffmpeg.

usage: python3 render.py BUILD_DIR [--stills t1,t2,...] [--workers N]
"""
import sys, os, math, argparse, subprocess, time
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common import W, H, FPS, load_timeline, scene_at, pulsar_axis, pulsar_flash, smooth
import assets

f32 = np.float32
ap = argparse.ArgumentParser()
ap.add_argument("build"); ap.add_argument("--stills"); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--range")
args = ap.parse_args()
BUILD = args.build
DUR, CLAUSES, SCENES = load_timeline(BUILD)
A = assets.build_all(f"{BUILD}/cache", W, H)
RIN, ROUT = 3.0, 14.0
TWOPI = 2 * np.pi
FONT = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
_fonts = {}


def font(sz):
    if sz not in _fonts:
        _fonts[sz] = ImageFont.truetype(FONT, sz)
    return _fonts[sz]


YY, XX = np.mgrid[0:H, 0:W].astype(f32)
VIGNETTE = (1 - 0.55 * (((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.7)) ** 2)).clip(0.25, 1)[..., None]
GRAIN = np.random.default_rng(9).normal(0, 1, (8, H // 2, W // 2)).astype(f32)


def ease(x):
    return smooth(x)


def affine(img, zoom=1.0, rot=0.0, cx=W / 2, cy=H / 2, sx=1.0, sy=1.0, dx=0, dy=0):
    a = np.radians(rot)
    c, s = math.cos(a), math.sin(a)
    M = np.array([[c * zoom * sx, -s * zoom * sy, 0], [s * zoom * sx, c * zoom * sy, 0]], f32)
    M[:, 2] = np.array([W / 2 + dx, H / 2 + dy]) - M[:, :2] @ np.array([cx, cy])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def sky(t, drift=(8, -14), zoom=1.0, gain=1.0):
    s = A["sky"]
    sh, sw = s.shape[:2]
    ox = (sw - W) / 2 + drift[0] * t; oy = (sh - H) / 2 + drift[1] * t
    M = np.array([[zoom, 0, 0], [0, zoom, 0]], f32)
    M[:, 2] = [-(ox + W / 2) * zoom + W / 2 + (zoom - 1) * 0, -(oy + H / 2) * zoom + H / 2]
    M = np.array([[zoom, 0, W / 2 - zoom * (ox + W / 2)], [0, zoom, H / 2 - zoom * (oy + H / 2)]], f32)
    return cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) * gain


# ------------------------------------------------------------------ black hole
DISK = A["disk"]
BHM = {}
for name in assets.BH_CONFIGS:
    hr = A[f"{name}_hr"]
    rs = np.maximum(hr, RIN)
    valid = hr > 0
    g = np.where(valid, A[f"{name}_hg"], 1.0)
    edge = np.clip((rs - RIN) / 0.6, 0, 1) ** 0.7 * np.clip((ROUT - rs) / 5.0, 0, 1) ** 1.5
    I = (RIN / rs) ** 2.6 * edge
    Tk = 4600 * (RIN / rs) ** 0.8 * g
    col = assets.kelvin_rgb(Tk) ** 1.7 * (I * np.clip(g, 0.05, 3) ** 4 * 2.6)[..., None]
    BHM[name] = dict(
        valid=valid, edge=(edge * valid).astype(f32), col=col.astype(f32),
        rad=((rs - RIN) / (ROUT - RIN) * (DISK.shape[0] - 1)).astype(f32),
        omega=(0.75 * (RIN / rs) ** 1.5).astype(f32), phi=A[f"{name}_hp"], bg=A[f"{name}_bg"])


def black_hole(name, tdisk):
    m = BHM[name]
    C = np.zeros((H, W, 3), f32); T = np.ones((H, W), f32)
    for k in range(3):
        if not m["valid"][k].any():
            continue
        ang = (((m["phi"][k] - m["omega"][k] * tdisk) / TWOPI) % 1.0 * DISK.shape[1]).astype(f32)
        tex = cv2.remap(DISK, ang, m["rad"][k], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        al = np.clip((0.15 + 1.15 * tex) * m["edge"][k], 0, 1)
        lum = (0.25 + 1.6 * tex * tex)
        C += (T * al * lum)[..., None] * m["col"][k]
        T *= 1 - al
    C += T[..., None] * m["bg"] * 1.3
    return C


# disk clock: slows down during "time itself slows down"
_close = scene_at(SCENES, "bh_close")
_tg = np.arange(0, DUR + 1, 1 / 240)
_rate = np.ones_like(_tg)
_s = (_tg - (_close["start"] + 0.8)) / (_close["end"] - _close["start"] - 1.2)
_rate = 1 - 0.93 * smooth(_s)
_rate[_tg > _close["end"]] = 1.0
DISK_CLOCK = np.concatenate([[0], np.cumsum(_rate[:-1]) / 240])


def disk_time(t):
    return float(np.interp(t, _tg, DISK_CLOCK)) + 4.0


def sc_bh_hook(t, d, tg):
    z = 1.55 - 0.3 * ease(t / d)
    img = black_hole("far", disk_time(tg) * 1.6)
    return affine(img, zoom=z, rot=-9 + 3 * t / d, cy=H / 2)


def sc_bh_near(t, d, tg):
    img = black_hole("far", disk_time(tg))
    z = 1.0 + 0.32 * ease(t / d)
    fade = smooth(t / 0.6)
    return affine(img, zoom=z, rot=-6 + 4 * t / d) * fade


def sc_bh_close(t, d, tg):
    img = black_hole("near", disk_time(tg))
    z = 1.05 + 0.25 * ease(t / d)
    slow = smooth((t - 1.0) / (d - 1.5))
    # gravitational redshift / desaturation as time freezes
    lum = img.mean(-1, keepdims=True)
    img = img * (1 - 0.45 * slow) + lum * np.array([1.25, 0.75, 0.55], f32) * 0.45 * slow
    return affine(img, zoom=z, rot=-3 + 2 * t / d)


def sc_dive(t, d, tg):
    p = t / d
    img = black_hole("dive", disk_time(tg) * 1.0 + t * 1.5)
    z = 1.0 * np.exp(1.15 * ease(p) ** 1.4)
    sy = 1 + 1.4 * ease((p - 0.25) / 0.6)
    shake = 6 * p
    rng = np.random.default_rng(int(tg * 1000))
    cy = H / 2 - 40
    base = affine(img, zoom=z, rot=-4 + 30 * p ** 2, cy=cy, sx=1 / math.sqrt(sy), sy=sy,
                  dx=rng.normal() * shake, dy=rng.normal() * shake)
    # spaghettification: radial streak blur
    acc = base.copy(); n = 6
    for i in range(1, n):
        acc += affine(base, zoom=1 + 0.035 * i * (0.3 + 2 * p), cy=H / 2, cx=W / 2)
    out = acc / n
    # chromatic stretch
    out[..., 0] = affine(out[..., 0:1].copy(), zoom=1 + 0.01 * p, sy=1 + 0.02 * p)
    fade = 1 - smooth((t - (d - 0.9)) / 0.85)
    return out * fade


def sc_center(t, d, tg):
    img = np.zeros((H, W, 3), f32)
    rng = np.random.default_rng(77)
    n = 2500
    r0 = rng.random(n) * 900 + 40; a0 = rng.random(n) * TWOPI; sp = rng.random(n) * 0.25 + 0.08
    r = r0 * np.exp(-sp * (t + 2)) ; a = a0 + 2.5 * (t + 2) / np.sqrt(r / 100 + 0.3)
    x = (W / 2 + r * np.cos(a)).astype(int); y = (H / 2 - 80 + r * np.sin(a) * 0.9).astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    b = (0.2 + 0.8 * rng.random(n)) * np.clip(r / 300, 0.1, 1)
    np.add.at(img, (y[ok], x[ok]), (b[ok, None] * np.array([0.9, 0.6, 0.35], f32)) * 1.2)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) * 3
    pulse = 0.5 + 0.5 * math.sin(t * 5)
    glow = np.exp(-((XX - W / 2) ** 2 + (YY - H / 2 + 80) ** 2) / (2 * (6 + 3 * pulse) ** 2))
    img += glow[..., None] * np.array([1.0, 0.95, 1.2], f32) * (2.0 + pulse) * smooth(t / 0.8)
    fadein = smooth(t / 0.5)
    fadeout = 1 - smooth((t - (d - 0.4)) / 0.4)
    return img * fadein * fadeout


# ------------------------------------------------------------------ warp
_wr = np.random.default_rng(55)
WN = 3200
WX = _wr.uniform(-1, 1, WN) * 2.2; WY = _wr.uniform(-1, 1, WN) * 2.2
WZ0 = _wr.uniform(0.05, 6, WN)
WCOL = assets.kelvin_rgb(_wr.choice([4500, 7000, 10000, 20000, 30000], WN))
WB = _wr.uniform(0.3, 1.2, WN)


def sc_warp(t, d, tg):
    img = np.zeros((H, W, 3), f32)
    s = 0.6 * t + 2.2 * t * t  # distance travelled (accelerating)
    v = 0.6 + 4.4 * t
    z = (WZ0 - s) % 6 + 0.05
    F = 520
    cx, cy = W / 2, H / 2 - 60
    L = min(0.04 + 0.12 * v, 1.2)
    for i in range(14):
        zz = z + L * i / 13
        x = (cx + F * WX / zz).astype(int); y = (cy + F * WY / zz).astype(int)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        br = (WB / (zz ** 1.2) * 0.35 * (1 - i / 14))[ok]
        np.add.at(img, (y[ok], x[ok]), WCOL[ok] * br[:, None])
    img = cv2.GaussianBlur(img, (0, 0), 1.6) * 9
    r = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
    tunnel = np.exp(-r / 380) * (0.15 + 0.1 * math.sin(t * 9))
    img += tunnel[..., None] * np.array([0.25, 0.45, 1.0], f32) * min(1, t)
    bg = sky(tg, zoom=1 + 0.25 * t)
    img += bg * 0.6
    flash = np.exp(-t / 0.18) * 3
    return img + flash


# ------------------------------------------------------------------ earth
ECOL, ECLOUD, ELIGHT, ELAND = A["earth_col"], A["earth_cloud"], A["earth_lights"], A["earth_land"]


def draw_earth(img, cx, cy, R, rot, sun):
    m = int(R * 1.12) + 4
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    if x1 <= x0 or y1 <= y0:
        return
    x = (XX[y0:y1, x0:x1] - cx) / R; y = (YY[y0:y1, x0:x1] - cy) / R
    d2 = x * x + y * y; d = np.sqrt(d2)
    inside = d2 < 1
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    tl = np.radians(-20); xt = x * math.cos(tl) - y * math.sin(tl); yt = x * math.sin(tl) + y * math.cos(tl)
    lat = np.arcsin(np.clip(-yt, -1, 1)); lon = np.arctan2(xt, z)
    th, tw = ECOL.shape[:2]
    mx = (((lon + rot) / TWOPI) % 1 * tw).astype(f32); my = ((0.5 - lat / np.pi) * th).astype(f32)
    col = cv2.remap(ECOL, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mxc = (((lon + rot * 1.25 + 0.4) / TWOPI) % 1 * tw).astype(f32)
    cl = cv2.remap(ECLOUD, mxc, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    li = cv2.remap(ELIGHT, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    land = cv2.remap(ELAND, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    n = np.stack([x, -y, z], -1)
    ndl = n @ sun
    day = np.clip(ndl, 0, 1) ** 0.8
    term = smooth((ndl + 0.08) / 0.3)
    surf = col * (day * 1.35)[..., None]
    surf = surf * (1 - cl[..., None]) + (cl * day * 1.0)[..., None] * np.array([0.95, 0.97, 1.0], f32)
    hv = sun + np.array([0, 0, 1.0]); hv /= np.linalg.norm(hv)
    spec = np.clip(n @ hv, 0, 1) ** 400 * (1 - land) * (1 - cl) * 1.2
    surf += spec[..., None] * np.array([1.0, 0.85, 0.6], f32)
    night = (1 - term) * (1 - cl * 0.8)
    surf += (li * night * 1.6)[..., None] * np.array([1.0, 0.62, 0.28], f32)
    rim = (1 - z) ** 2.2 * smooth((ndl + 0.25) / 0.5)
    surf += rim[..., None] * np.array([0.25, 0.55, 1.4], f32)
    out = img[y0:y1, x0:x1]
    out[:] = np.where(inside[..., None], surf, out)
    # outer atmosphere glow
    nl = np.stack([x / np.maximum(d, 1e-3), -y / np.maximum(d, 1e-3), np.zeros_like(x)], -1) @ sun
    halo = np.exp(-np.maximum(d - 1, 0) / 0.022) * smooth((nl + 0.35) / 0.7) * (~inside)
    out += halo[..., None] * np.array([0.30, 0.6, 1.5], f32)


def sc_earth(t, d, tg):
    p = ease(t / d)
    img = sky(tg, gain=0.8)
    sun = np.array([-0.75, 0.35, 0.55]); sun /= np.linalg.norm(sun)
    R = 1300 * math.exp(-math.log(1300 / 9) * ease(min(1, t / (d * 0.82))) ** 0.9)
    cx = W / 2 + 120 * (1 - p); cy = H * 0.44 + 900 * (1 - p) ** 2 * 0.5
    draw_earth(img, cx, cy, R, 1.2 + t * 0.12, sun)
    if R < 40:  # pale blue dot sparkle
        g = np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * 5.0 ** 2))
        img += g[..., None] * np.array([0.4, 0.7, 1.6], f32) * (1 - R / 40) * 2.5
    return img


# ------------------------------------------------------------------ saturn
SCOL, ROP, RCOL = A["sat_col"], A["ring_op"], A["ring_col"]


def sc_saturn(t, d, tg):
    img = sky(tg, gain=0.7)
    p = t / d
    R = 205 + 50 * ease(p)
    cx, cy = W / 2, H * 0.42
    roll = np.radians(-22 + 6 * p)
    inc = np.radians(24)
    sun = np.array([-0.7, 0.45, 0.55]); sun /= np.linalg.norm(sun)
    m = int(R * 2.4)
    x0, x1 = max(0, int(cx - m)), min(W, int(cx + m)); y0, y1 = max(0, int(cy - m)), min(H, int(cy + m))
    xs = (XX[y0:y1, x0:x1] - cx) / R; ys = (YY[y0:y1, x0:x1] - cy) / R
    x = xs * math.cos(roll) + ys * math.sin(roll); y = -xs * math.sin(roll) + ys * math.cos(roll)
    out = img[y0:y1, x0:x1]
    # rings (in plane coordinates)
    a = x; b = y / math.sin(inc)
    rr = np.sqrt(a * a + b * b)
    ri = ((rr - 1.24) / (2.30 - 1.24) * (len(ROP) - 1))
    inring = (ri >= 0) & (ri < len(ROP) - 1)
    rii = np.clip(ri, 0, len(ROP) - 1).astype(int)
    op = ROP[rii] * inring
    rc = RCOL[rii]
    # planet shadow on the far side of the rings
    shadow = (b < 0) & (np.abs(a + 0.5 * b) < 0.98) & (a > -0.2)
    rlight = np.where(shadow, 0.08, 1.0) * 1.15
    yo = y / 0.9
    pd2 = x * x + yo * yo
    planet = pd2 < 1
    far = (b < 0)
    # composite: far ring -> planet -> near ring
    out[:] = np.where((far & inring)[..., None], out * (1 - op[..., None]) + rc * (op * rlight)[..., None], out)
    z = np.sqrt(np.clip(1 - pd2, 0, 1))
    n = np.stack([x, -yo, z], -1)
    # rotate into the planet frame (tilted toward viewer) for latitude bands
    ny = n[..., 1] * math.cos(inc) + n[..., 2] * math.sin(inc)
    lat = np.arcsin(np.clip(ny, -1, 1))
    lon = np.arctan2(n[..., 0], n[..., 2]) + t * 0.15
    th, tw = SCOL.shape[:2]
    col = cv2.remap(SCOL, ((lon / TWOPI) % 1 * tw).astype(f32), ((0.5 - lat / np.pi) * th).astype(f32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    # rotate the normal back to screen roll for lighting
    nsx = n[..., 0] * math.cos(-roll) + (-n[..., 1]) * math.sin(-roll)
    nsy = -(-n[..., 0] * math.sin(-roll) + (-n[..., 1]) * math.cos(-roll))
    ndl = nsx * sun[0] + nsy * sun[1] + z * sun[2]
    shade = np.clip(ndl, 0, 1) ** 0.9 * 1.6 + 0.01
    # ring shadow band on the planet
    rsh = 1.0
    psurf = col * (shade * rsh)[..., None]
    out[:] = np.where(planet[..., None], psurf, out)
    near = (b >= 0) & inring
    out[:] = np.where(near[..., None], out * (1 - op[..., None]) + rc * (op * 1.15)[..., None], out)
    return img


# ------------------------------------------------------------------ pulsar
def sc_pulsar(t, d, tg):
    img = sky(tg, gain=0.55, drift=(-10, 6))
    cx, cy = W / 2, H * 0.43
    m = pulsar_axis(t)
    flash = pulsar_flash(t)
    dx, dy = XX - cx, YY - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    for sgn in (1, -1):
        mx, my = sgn * m[0], -sgn * m[1]
        f = math.hypot(mx, my) + 1e-4
        ux, uy = mx / f, my / f
        along = dx * ux + dy * uy
        perp = np.abs(dx * uy - dy * ux)
        width = 10 + along * 0.16
        beam = np.exp(-(perp / np.maximum(width, 1)) ** 2) * np.exp(-along / (1400 * f + 60)) * (along > 0)
        beam *= 0.8 + 0.2 * np.sin(along / 23 - t * 40)
        img += beam[..., None] * np.array([0.55, 0.75, 1.6], f32) * 0.9
    # magnetic field loops
    th = np.arctan2(dy, dx) - math.atan2(-m[1], m[0])
    s2 = np.sin(th) ** 2
    for L in (180, 300, 460):
        lr = L * s2
        img += (np.exp(-((r - lr) / 2.2) ** 2) * (r > 30) * 0.18)[..., None] * np.array([0.4, 0.6, 1.2], f32)
    core = np.exp(-(r / 26) ** 2) * 8 + np.exp(-r / 90) * 1.2 + np.exp(-r / 400) * 0.25
    img += core[..., None] * np.array([0.75, 0.85, 1.2], f32)
    img += flash * (np.exp(-r / 350)[..., None] * np.array([0.9, 1.0, 1.4], f32) * 1.0 + 0.06)
    return affine(img, zoom=1 + 0.08 * t / d + 0.02 * flash)


# ------------------------------------------------------------------ outro
def sc_outro(t, d, tg):
    img = sky(tg, zoom=1 + 0.05 * t, drift=(4, -20), gain=1.3)
    fadein = smooth(t / 0.5)
    fadeout = 1 - smooth((t - (d - 0.7)) / 0.7)
    return img * fadein * fadeout


RENDER = {"bh_hook": sc_bh_hook, "warp": sc_warp, "earth": sc_earth, "saturn": sc_saturn,
          "pulsar": sc_pulsar, "bh_near": sc_bh_near, "bh_close": sc_bh_close, "dive": sc_dive,
          "center": sc_center, "outro": sc_outro}
XFADE = {"saturn": 0.3, "pulsar": 0.3, "earth": 0.25}


def scene_img(i, tg):
    s = SCENES[i]
    return RENDER[s["name"]](tg - s["start"], s["end"] - s["start"], tg)


# ------------------------------------------------------------------ captions
HL = {"BLACK", "HOLE", "FALL", "LIGHT", "EARTH", "EVERYONE", "SATURN", "FLOAT", "NEUTRON", "STAR", "MOUNTAIN",
      "ESCAPE", "TIME", "FOREVER", "SPAGHETTI", "SPAGHETTIFICATION", "NOBODY", "KNOWS", "FOLLOW", "FURTHER",
      "TEASPOON", "SLOWS", "RING", "HUNDREDS"}
CHUNKS = []
for c in CLAUSES:
    words = c["text"].upper().replace(",", "").replace(".", " ").replace("…", " ").split()
    groups, cur = [], []
    for w_ in words:
        cur.append(w_)
        if len(cur) == 3 or len(" ".join(cur)) > 13:
            groups.append(cur); cur = []
    if cur:
        groups.append(cur)
    tot = sum(len(" ".join(g)) + 3 for g in groups)
    t0 = c["start"]
    for g in groups:
        dt = (c["end"] - c["start"]) * (len(" ".join(g)) + 3) / tot
        CHUNKS.append([t0, t0 + dt, g]); t0 += dt
for i, ch in enumerate(CHUNKS):  # hold each chunk until the next one (max 0.5s gap)
    nxt = CHUNKS[i + 1][0] if i + 1 < len(CHUNKS) else ch[1] + 0.6
    ch[1] = min(nxt, ch[1] + 0.5)

CAP_Y = int(H * 0.665)


def draw_text_centered(draw, words, cy, size, colors, stroke=10):
    f = font(size)
    space = size * 0.28
    widths = [draw.textlength(w_, font=f) for w_ in words]
    total = sum(widths) + space * (len(words) - 1)
    x = W / 2 - total / 2
    for w_, wd, col in zip(words, widths, colors):
        draw.text((x, cy), w_, font=f, fill=col, anchor="lm", stroke_width=stroke, stroke_fill=(0, 0, 0))
        x += wd + space
    return total


def overlay(frame, tg):
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    for t0, t1, words in CHUNKS:
        if t0 <= tg < t1:
            k = min(1, (tg - t0) / 0.09)
            size = int(108 * (1.18 - 0.18 * k))
            tmpf = font(size)
            total = sum(draw.textlength(w_, font=tmpf) for w_ in words) + size * 0.28 * (len(words) - 1)
            if total > W * 0.88:
                size = int(size * W * 0.88 / total)
            cols = [(255, 214, 10) if w_.strip("?!") in HL else (255, 255, 255) for w_ in words]
            draw_text_centered(draw, words, CAP_Y, size, cols, stroke=max(6, size // 10))
    # hook title
    hook = scene_at(SCENES, "bh_hook")
    if tg < hook["end"]:
        a = smooth((hook["end"] - tg) / 0.3)
        f = font(64)
        for j, line in enumerate(["WHAT IF YOU FELL", "INTO A BLACK HOLE?"]):
            draw.text((W / 2, 300 + j * 82), line, font=f, anchor="mm", fill=(255, 255, 255, int(255 * a)),
                      stroke_width=7, stroke_fill=(0, 0, 0))
    out = scene_at(SCENES, "outro")
    if tg > out["start"] + 0.3:
        a = smooth((tg - out["start"] - 0.3) / 0.5) * (1 - smooth((tg - (out["end"] - 0.6)) / 0.6))
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0)); dl = ImageDraw.Draw(layer)
        dl.text((W / 2, 330), "PART 2", font=font(130), anchor="mm", fill=(255, 214, 10, int(255 * a)),
                stroke_width=10, stroke_fill=(0, 0, 0, int(255 * a)))
        dl.text((W / 2, 450), "THE EDGE OF THE UNIVERSE", font=font(58), anchor="mm",
                fill=(255, 255, 255, int(255 * a)), stroke_width=6, stroke_fill=(0, 0, 0, int(255 * a)))
        im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
    return np.asarray(im)


# ------------------------------------------------------------------ post
def post(img, tg, fi):
    img = np.maximum(img, 0)
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    br = np.maximum(small - 0.75, 0)
    bloom = cv2.GaussianBlur(br, (0, 0), 3) * 0.5 + cv2.GaussianBlur(br, (0, 0), 14) * 0.6
    img = img + cv2.resize(bloom, (W, H), interpolation=cv2.INTER_LINEAR)
    img = img * VIGNETTE * 1.05
    x = img
    x = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    x = np.clip(x, 0, 1) ** (1 / 2.2)
    g = cv2.resize(GRAIN[fi % 8], (W, H), interpolation=cv2.INTER_NEAREST)
    x = x + g[..., None] * 0.012
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def render_frame(fi):
    tg = fi / FPS
    i = next(k for k, s in enumerate(SCENES) if s["start"] <= tg < s["end"]) if tg < DUR else len(SCENES) - 1
    img = scene_img(i, tg)
    s = SCENES[i]
    xf = XFADE.get(s["name"], 0)
    if i > 0 and xf and tg - s["start"] < xf:
        a = smooth((tg - s["start"]) / xf)
        img = img * a + scene_img(i - 1, tg) * (1 - a)
    return overlay(post(img, tg, fi), tg)


if __name__ == "__main__":
    if args.stills:
        os.makedirs(f"{BUILD}/stills", exist_ok=True)
        for ts in args.stills.split(","):
            t = float(ts); t0 = time.time()
            fr = render_frame(int(round(t * FPS)))
            cv2.imwrite(f"{BUILD}/stills/{t:05.2f}.jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            print(f"still {t} {time.time() - t0:.2f}s")
        sys.exit()
    import multiprocessing as mp
    n = int(math.ceil(DUR * FPS))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", f"{BUILD}/video.mp4"]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, fr in enumerate(pool.imap(render_frame, range(n), chunksize=2)):
            ff.stdin.write(fr.tobytes())
            if k % 150 == 0:
                print(f"frame {k}/{n}  {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close(); ff.wait()
    print("done", time.time() - t0)
