"""'Opportunity' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
An emotional cut: the rover under a blue Martian sunset, the planet-wide dust storm, the last telemetry flatlining,
NASA's dish calling into the dark, and the rover alone at dusk.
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


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=231)}
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    A["grain"] = fbm(1024, 1024, 40, 40, 5, 0.6, seed=241)
    g = craters(HH, HW, 120, 242, 10, 160, wrap=True) + craters(HH, HW, 900, 243, 2, 12, wrap=True)
    A["ground"] = (g + (fbm(HH, HW, 6, 6, 6, 0.55, seed=244, wrap_x=True) - 0.5) * 1.5).astype(f32)
    A["gtex"] = fbm(HH, HW, 30, 50, 6, 0.6, seed=245, wrap_x=True)
    A["dust"] = fbm(1024, 1024, 5, 5, 6, 0.6, seed=246, wrap_x=True)
    rng = np.random.default_rng(247)
    A["hill"] = np.cumsum(rng.normal(0, 1, 4096)).astype(f32)
    A["hill2"] = np.cumsum(rng.normal(0, 1, 4096)).astype(f32)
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
HZ = 0.55


def hills(arr, amp, seed_off, hz):
    hl = cv2.GaussianBlur(np.interp(np.arange(HW), np.linspace(0, HW, len(arr)), np.roll(arr, seed_off)).astype(f32)[None, :], (0, 0), 30)[0]
    hl = (hl - hl.min()) / (hl.max() - hl.min() + 1e-6)
    return hz * HH - hl * amp


def land(tg, sky_top, sky_hor, sun=(0.5, 0.5), sun_amp=1.0, blue=0.0, light=1.0, dust=0.0, stars=0.0, pan=0.0):
    """Martian landscape at half res -> full res: gradient sky, sun with blue halo, two hill layers, perspective ground."""
    yy = _hy / HH
    g = np.clip((yy - 0.0) / HZ, 0, 1)[..., None]
    img = np.array(sky_top, f32) * (1 - g) + np.array(sky_hor, f32) * g
    if stars > 0:
        st = cv2.resize(sky(tg, 0.9), (HW, HH), interpolation=cv2.INTER_AREA)
        img += st * stars * (1 - g) ** 0.5
    sx, sy = sun[0] * HW, sun[1] * HH
    d = np.sqrt((_hx - sx) ** 2 + (_hy - sy) ** 2) / HH
    if sun_amp > 0:
        img += (np.exp(-(d / 0.012) ** 2) * 3.0 * sun_amp)[..., None] * np.array([1.0, 0.97, 0.9], f32)
        img += (np.exp(-(d / 0.07) ** 2) * 0.55 * sun_amp)[..., None] * np.array([0.35 + 0.6 * (1 - blue), 0.55, 0.5 + 0.5 * blue], f32)
        img += (np.exp(-(d / 0.25) ** 2) * 0.12 * sun_amp)[..., None] * np.array([0.6, 0.5, 0.45 + 0.3 * blue], f32)
    # far hills with haze
    top2 = hills(A["hill2"], 90 * S / 2, int(pan * 40), HZ)
    top1 = hills(A["hill"], 150 * S / 2, int(pan * 90) + 700, HZ + 0.015)
    far = np.array(sky_hor, f32) * 0.75
    m2 = sm((_hy - top2[None, :]) / 1.5)[..., None]
    img = img * (1 - m2) + far * m2
    mid = np.array(sky_hor, f32) * 0.45 + np.array([0.05, 0.02, 0.01], f32) * light
    m1 = sm((_hy - top1[None, :]) / 1.5)[..., None]
    img = img * (1 - m1) + mid * m1
    # perspective ground
    h0 = (HZ + 0.03) * HH
    dz = np.maximum(_hy - h0, 1.0)
    u = ((_hx - HW / 2) / dz * 40 + pan * 300).astype(f32); v = (26000 / dz + tg * 3).astype(f32)
    gm = cv2.remap(A["ground"], u % HW, v % HH, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gt = cv2.remap(A["gtex"], u % HW, v % HH, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    gv = cv2.Sobel(gm, cv2.CV_32F, 0, 1, ksize=3)
    lit = np.clip(0.55 + 2.2 * gv, 0.05, 2.0) * (0.7 + 0.5 * gt)
    col = np.array([0.36, 0.17, 0.08], f32) * light
    ground = lit[..., None] * col
    fog = np.exp(-(dz / HH) / 0.05)[..., None]
    ground = ground * (1 - fog * 0.8) + mid * fog * 0.8
    mg = sm((_hy - h0) / 1.5)[..., None]
    img = img * (1 - mg) + ground * mg
    if dust > 0:
        dd = cv2.resize(A["dust"], (HW, HH))
        sh = int(tg * 60) % HW
        dd = np.roll(dd, sh, axis=1)
        dcol = np.array(sky_hor, f32) * 0.9
        a = np.clip(dust * (0.6 + 0.6 * dd), 0, 0.97)[..., None]
        img = img * (1 - a) + dcol * a
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)


def rover(img, gx, gy, s, light=1.0, dust=0.0, col_key=(1.0, 0.85, 0.7)):
    """Side view of a twin-panel Mars rover facing right; (gx, gy) = ground contact under the middle wheel."""
    lay = np.zeros_like(img); mask = np.zeros(img.shape[:2], f32)
    P = lambda x, y: (int(gx + x * s), int(gy + y * s))
    lw = lambda k: max(2, int(k * s / 100))
    metal = np.array([0.5, 0.48, 0.45]) * light
    gold = np.array([0.55, 0.42, 0.2]) * light
    panel = np.array([0.06, 0.08, 0.16]) * (0.4 + 0.6 * light)
    tint = np.array([0.35, 0.2, 0.12])
    metal = metal * (1 - dust) + tint * light * dust; gold = gold * (1 - dust) + tint * light * dust
    panel = panel * (1 - dust) + tint * 0.8 * light * dust

    def draw(fn, c):
        fn(lay, tuple(float(v) for v in c)); fn(mask, 1.0)
    for x in (-0.66, 0.0, 0.66):
        draw(lambda L, c, x=x: cv2.circle(L, P(x, -0.13), int(0.13 * s), c, -1, cv2.LINE_AA), metal * 0.45)
        draw(lambda L, c, x=x: cv2.circle(L, P(x, -0.13), int(0.05 * s), c, -1, cv2.LINE_AA), metal)
    for a_, b_ in (((-0.66, -0.13), (-0.33, -0.36)), ((0.0, -0.13), (-0.33, -0.36)), ((-0.33, -0.36), (0.1, -0.42)), ((0.66, -0.13), (0.1, -0.42))):
        draw(lambda L, c, a_=a_, b_=b_: cv2.line(L, P(*a_), P(*b_), c, lw(3.5), cv2.LINE_AA), metal * 0.8)
    draw(lambda L, c: cv2.rectangle(L, P(-0.5, -0.62), P(0.48, -0.4), c, -1, cv2.LINE_AA), gold)
    draw(lambda L, c: cv2.rectangle(L, P(-0.82, -0.68), P(0.9, -0.62), c, -1, cv2.LINE_AA), panel)
    draw(lambda L, c: cv2.line(L, P(0.52, -0.66), P(0.52, -1.18), c, lw(3.5), cv2.LINE_AA), metal)
    draw(lambda L, c: cv2.rectangle(L, P(0.4, -1.28), P(0.72, -1.16), c, -1, cv2.LINE_AA), metal * 1.1)
    draw(lambda L, c: cv2.line(L, P(-0.35, -0.68), P(-0.35, -1.0), c, lw(1.5), cv2.LINE_AA), metal)
    draw(lambda L, c: cv2.line(L, P(-0.6, -0.68), P(-0.6, -0.82), c, lw(2.5), cv2.LINE_AA), metal)
    draw(lambda L, c: cv2.circle(L, P(-0.6, -0.86), int(0.05 * s), c, -1, cv2.LINE_AA), metal)
    m = mask[..., None]
    img[:] = img * (1 - m) + lay
    # rim light from behind
    edge = cv2.GaussianBlur(mask, (0, 0), 2 * S) - cv2.GaussianBlur(mask, (0, 0), 0.8 * S)
    img += (np.clip(-edge, 0, 1) * 1.6 * light)[..., None] * np.array(col_key, f32)
    return mask


def sc_hook(t, d, c, tg):
    k = ease(t / d)
    img = land(tg, (0.01, 0.012, 0.03), (0.2, 0.13, 0.12), sun=(0.36, HZ - 0.02 - 0.03 * (1 - k)), sun_amp=1.0, blue=1.0, light=0.3, stars=0.7, pan=0.1 * t)
    rover(img, W * lerp(0.6, 0.58, k), H * 0.8, lerp(440, 500, k) * S, light=0.3, col_key=(0.6, 0.75, 1.0))
    return img


def sc_storm(t, d, c, tg):
    k = ease(t / d)
    dusty = ease((t - 0.3) / (d - 0.3))
    top = tuple(lerp(a, b, dusty) for a, b in zip((0.12, 0.08, 0.07), (0.06, 0.03, 0.015)))
    hor = tuple(lerp(a, b, dusty) for a, b in zip((0.42, 0.27, 0.18), (0.26, 0.12, 0.05)))
    img = land(tg, top, hor, sun=(0.7, 0.2), sun_amp=1.0 - 0.95 * dusty, blue=0.0, light=1.0 - 0.75 * dusty, dust=0.2 + 0.75 * dusty, pan=0.2 + 0.08 * t)
    rover(img, W * 0.5, H * 0.8, 430 * S, light=0.75 - 0.6 * dusty)
    # approaching dust wall in the first seconds
    wall = ease(t / 2.5)
    x0 = lerp(-0.6, 1.2, wall) * W
    dm = sm((x0 - XX) / (W * 0.25)) * sm((YY - H * 0.2) / (H * 0.2)) * (1 - dusty)
    img = img * (1 - 0.6 * dm[..., None]) + dm[..., None] * np.array([0.35, 0.16, 0.06], f32) * 0.6
    return img


def sc_last(t, d, c, tg):
    img = land(tg, (0.03, 0.015, 0.008), (0.1, 0.045, 0.02), sun_amp=0, light=0.18, dust=0.9, pan=0.5)
    rover(img, W * 0.5, H * 0.8, 430 * S, light=0.18, dust=0.4)
    img *= 0.8
    lay = np.zeros_like(img)
    x0, x1, yc = W * 0.1, W * 0.9, H * 0.28
    flat = ease((t - c[3]) / (d - c[3] - 0.2))
    pts = []
    for i in range(300):
        x = lerp(x0, x1, i / 299)
        ph = (x - x0) / (x1 - x0) * 4 - t * 1.1
        blip = math.exp(-((ph % 1.0 - 0.5) / 0.03) ** 2) - 0.5 * math.exp(-((ph % 1.0 - 0.56) / 0.03) ** 2)
        amp = (1 - flat) * (1 - 0.5 * ease(t / d))
        pts.append((x, yc - blip * 150 * S * amp))
    cv2.polylines(lay, [np.array(pts, np.int32)], False, (0.3, 1.0, 0.5) if flat < 0.9 else (1.0, 0.25, 0.2), max(3, int(5 * S)), cv2.LINE_AA)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 8 * S) * 0.8
    return img


def sc_wait(t, d, c, tg):
    img = sky(tg, 0.85, zoom=1 + 0.01 * t)
    img *= np.array([0.9, 0.95, 1.05], f32)
    # radio dish silhouette on a dark Earth horizon
    gy0 = H * 0.8
    img[int(gy0):] = img[int(gy0):] * 0.05 + np.array([0.004, 0.005, 0.008], f32)
    img += (np.exp(-np.abs(gy0 - YY) / (0.14 * H)) * (YY < gy0))[..., None] * np.array([0.05, 0.09, 0.2], f32)
    lay = np.zeros(img.shape[:2], f32)
    cx, cy, R = W * 0.42, H * 0.62, 420 * S
    cv2.ellipse(lay, (int(cx), int(cy)), (int(R), int(R * 0.42)), -35, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.line(lay, (int(cx), int(cy)), (int(cx + R * 0.45), int(cy - R * 0.62)), 1.0, max(3, int(10 * S)), cv2.LINE_AA)
    pts = np.array([(cx - 120 * S, gy0), (cx + 160 * S, gy0), (cx + 60 * S, cy + 90 * S), (cx - 30 * S, cy + 90 * S)], np.int32)
    cv2.fillConvexPoly(lay, pts, 1.0, cv2.LINE_AA)
    cv2.rectangle(lay, (0, int(gy0)), (W, H), 1.0, -1)
    img = img * (1 - lay[..., None]) + lay[..., None] * np.array([0.006, 0.007, 0.012], f32)
    fx, fy = cx + R * 0.45, cy - R * 0.62
    glow(img, fx, fy, 12 * S, (1.0, 0.6, 0.3), 1.2 + 0.8 * math.sin(t * 6))
    rl = np.zeros_like(img)
    for k in range(6):
        ph = (t * 0.7 - k * 0.32)
        if ph < 0:
            continue
        ph %= 1.6
        r = ph * 900 * S
        cv2.ellipse(rl, (int(fx), int(fy)), (int(r), int(r * 0.9)), -35 - 90, -50, 50, (0.5, 0.8, 1.0), max(2, int(4 * S)), cv2.LINE_AA)
        rl *= 1.0
    fade_r = 1.0
    img += (rl + cv2.GaussianBlur(rl, (0, 0), 6 * S)) * 0.5 * fade_r
    return img


def sc_end(t, d, c, tg):
    k = ease(t / d)
    img = land(tg, (0.015, 0.02, 0.05), (0.2, 0.16, 0.2), sun=(0.66, HZ + 0.01), sun_amp=0.55 * (1 - k), blue=1.0, light=0.35 * (1 - 0.5 * k), stars=0.7, dust=0.15, pan=0.15)
    rover(img, W * 0.44, H * 0.8, lerp(400, 440, k) * S, light=0.35 * (1 - 0.5 * k), dust=0.5, col_key=(0.55, 0.7, 1.0))
    return img


RENDER = dict(hook=sc_hook, storm=sc_storm, last=sc_last, wait=sc_wait, end=sc_end)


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

HL = {"NINETY", "DAYS", "MARS", "FOURTEEN", "YEARS", "ENTIRE", "PLANET", "DARK", "FINAL", "TWO", "NUMBERS", "POWER", "LIGHT",
      "EIGHT", "MONTHS", "AGAIN", "LOVE", "SONG", "NEVER", "ANSWERED"}
CUT = 25.6


def overlay(fr, tg):
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    for t0, t1, words in CHUNKS:
        if t0 <= tg < t1:
            k = min(1, (tg - t0) / 0.12)
            size = 100
            tot = sum(dr.textlength(w_, font=font(size)) for w_ in words) + size * S * 0.28 * (len(words) - 1)
            if tot > W * 0.86:
                size = size * W * 0.86 / tot; tot = W * 0.86
            x = W / 2 - tot / 2
            y = H * 0.42 + (1 - k) * 18 * S
            for w_ in words:
                hl = w_.strip("?!.,") in HL
                base = (255, 190, 140) if hl else (255, 255, 255)
                colr = tuple(int(v * k) for v in base)
                dr.text((x, y), w_, font=font(size), fill=colr, anchor="lm", stroke_width=max(5, int(size * S) // 12), stroke_fill=(0, 0, 0))
                x += dr.textlength(w_, font=font(size)) + size * S * 0.28

    def big(s, y, sz, col=(255, 255, 255), sw=6, a=1.0):
        c_ = tuple(int(v * a) for v in col)
        dr.text((W / 2, y * S), s, font=font(sz), anchor="mm", fill=c_, stroke_width=int(sw * S), stroke_fill=(0, 0, 0))
    hk, st, la, wa, en = (SC[n] for n in ("hook", "storm", "last", "wait", "end"))
    SOFT = (225, 225, 235)
    if tg < st["start"]:
        if tg < hk["cl"][1]:
            big("MISSION: 90 DAYS", 230, 70, SOFT, 5, min(1, max(0, tg - 0.3) / 0.6))
        else:
            yrs = 14 * ease((tg - hk["cl"][1] - 0.2) / 2.0)
            big(f"SURVIVED: {yrs:.0f} YEARS", 230, 70, (255, 200, 150), 5)
    elif tg < la["start"]:
        big("JUNE 2018", 230, 64, SOFT, 5, min(1, (tg - st["start"]) / 0.6))
    elif tg < wa["start"]:
        if tg < la["cl"][3] + 0.9:
            big("SOLAR POWER: 22 WATT-HOURS", 210, 58, (140, 255, 170), 5, min(1, (tg - la["start"] - 0.2) / 0.4))
            big("SKY OPACITY: 10.8", 290, 58, (140, 255, 170), 5, min(1, (tg - la["cl"][1]) / 0.4) if tg > la["cl"][1] else 0)
        else:
            big("SIGNAL LOST", 250, 100, (255, 80, 70), 8)
    elif tg < en["start"]:
        n = 1000 * ease((tg - wa["start"] - 0.2) / 3.0)
        big(f"{n:,.0f}+ CALLS HOME", 230, 74, (160, 205, 255), 6)
    else:
        if tg > en["cl"][1]:
            big("FEBRUARY 12, 2019", 230, 60, SOFT, 5, min(1, (tg - en["cl"][1]) / 0.6))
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
    XF = {"storm": 0.6, "last": 0.5, "wait": 0.7, "end": 0.9}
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
