"""'Andromeda' Short: 4K 2160x3840 at 60 fps, rendered in resumable segments (see ../RENDER_STANDARD.md).
Procedural spiral galaxies: Andromeda approaching, the naked-eye smudge over a hilltop, the collision with
the Milky Way, stars passing without hitting, and the merger into "Milkdromeda".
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
GN = 2048


def make_galaxy(seed, arms=2, pitch=0.22, armcol=(0.55, 0.7, 1.0), corecol=(1.0, 0.82, 0.55), bar=0.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:GN, 0:GN].astype(f32)
    x = (xx - GN / 2) / (GN / 2); y = (yy - GN / 2) / (GN / 2)
    r = np.sqrt(x * x + y * y) + 1e-4; th = np.arctan2(y, x)
    n1 = fbm(GN, GN, 10, 10, 7, 0.6, seed=seed + 1); n2 = fbm(GN, GN, 40, 40, 5, 0.6, seed=seed + 2)
    phase = arms * (th - np.log(r) / math.tan(pitch)) + (n1 - 0.5) * 2.0
    arm = (0.5 + 0.5 * np.cos(phase)) ** 3
    disk = np.exp(-r / 0.32) * sm((1.0 - r) / 0.25)
    dust = (0.5 + 0.5 * np.cos(phase + 0.7)) ** 6 * sm((r - 0.12) / 0.1) * sm((0.85 - r) / 0.2)
    bulge = np.exp(-(r / 0.09) ** 1.2)
    if bar > 0:
        bulge += bar * np.exp(-((x * math.cos(0.5) + y * math.sin(0.5)) / 0.25) ** 2 - ((-x * math.sin(0.5) + y * math.cos(0.5)) / 0.06) ** 2)
    lum = disk * (0.25 + 1.2 * arm * (0.6 + 0.8 * n2))
    col = lum[..., None] * np.array(armcol, f32) + (bulge * 2.2)[..., None] * np.array(corecol, f32)
    col += (disk * 0.35)[..., None] * np.array(corecol, f32)
    col *= (1 - 0.75 * dust * (0.5 + n2))[..., None]
    hii = (np.clip((n2 - 0.72) * 8, 0, 1) * arm * disk * sm((r - 0.15) / 0.1))
    col += (hii * 1.2)[..., None] * np.array([1.0, 0.35, 0.55], f32)
    stars = np.zeros((GN, GN), f32)
    pts = rng.random((26000, 2))
    keep = rng.random(26000) < np.interp(np.sqrt(((pts - 0.5) ** 2).sum(1)) * 2, [0, 1, 1.5], [1, 0.25, 0])
    for px, py in (pts[keep] * GN).astype(int):
        stars[py % GN, px % GN] = rng.uniform(0.3, 1.5)
    stars = cv2.GaussianBlur(stars, (0, 0), 0.9) * 4
    col += stars[..., None] * np.array([0.9, 0.95, 1.0], f32) * sm((1.1 - r) / 0.3)[..., None]
    return np.clip(col, 0, None).astype(f32)


def build():
    p = f"{B}/assets.npz"
    if os.path.exists(p):
        return dict(np.load(p))
    A = {"sky": assets.make_flatsky(int(W * 1.3), int(H * 1.3), seed=181)}
    A["and"] = make_galaxy(701, 2, 0.2, (0.6, 0.72, 1.0), (1.0, 0.85, 0.6))
    A["mw"] = make_galaxy(711, 2, 0.26, (0.65, 0.75, 1.0), (1.0, 0.78, 0.5), bar=1.0)
    A["rop"] = np.zeros(16, f32); A["rcol"] = np.zeros((16, 3), f32)
    rng = np.random.default_rng(721)
    A["st1"] = rng.random((260, 3)).astype(f32); A["st2"] = rng.random((260, 3)).astype(f32)
    A["hill"] = np.cumsum(rng.normal(0, 1, 4096)).astype(f32)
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
_gy, _gx = np.mgrid[0:1024, 0:1024].astype(f32)
_gr = np.sqrt((_gx - 512) ** 2 + (_gy - 512) ** 2) / 512; _gth = np.arctan2(_gy - 512, _gx - 512)
SMALL = {}


def gtex(name, rot=0.0, swirl=0.0):
    if name not in SMALL:
        SMALL[name] = cv2.resize(A[name], (1024, 1024), interpolation=cv2.INTER_AREA)
    if abs(rot) < 1e-6 and abs(swirl) < 1e-6:
        return SMALL[name]
    th = _gth - rot - swirl * (_gr ** 1.5) * 2.5
    mx = (512 + _gr * 512 * np.cos(th)).astype(f32); my = (512 + _gr * 512 * np.sin(th)).astype(f32)
    return cv2.remap(SMALL[name], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def draw_gal(img, name, cx, cy, size, inc, pa, gain=1.0, rot=0.0, swirl=0.0, full=False):
    """Add a galaxy (additive) whose disc spans `size` px, tilted by inc (rad) and rotated by pa (rad)."""
    tex = A[name] if (full and abs(swirl) < 1e-6) else gtex(name, rot, swirl)
    if full and abs(swirl) < 1e-6 and abs(rot) > 1e-6:
        tex = gtex(name, rot, 0)
    n = tex.shape[0]
    s = size / n
    c, si = math.cos(pa), math.sin(pa); ci = math.cos(inc)
    M = np.array([[c * s, -si * s * ci], [si * s, c * s * ci]], f32)
    off = np.array([cx, cy], f32) - M @ np.array([n / 2, n / 2], f32)
    MM = np.hstack([M, off[:, None]]).astype(f32)
    img += cv2.warpAffine(tex, MM, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * gain


def dots(lay, arr, t, vx, col, scale=1.0):
    for a_, b_, c_ in arr.tolist():
        x = (a_ * W * 1.4 + vx * t * (0.6 + 0.8 * c_)) % (W * 1.4) - W * 0.2
        y = b_ * H
        r = (3 + 9 * c_ ** 3) * S * scale
        cv2.circle(lay, (int(x), int(y)), max(1, int(r)), tuple(float(v * (0.5 + c_)) for v in col), -1, cv2.LINE_AA)


def sc_hook(t, d, c, tg):
    img = sky(tg, 0.5, zoom=1 + 0.02 * t)
    size = lerp(1.25, 1.7, ease(t / 3.6)) * W
    draw_gal(img, "and", W * 0.5, H * 0.45, size, math.radians(74), math.radians(-38), 0.7, rot=0.02 * t, full=True)
    return img


def sc_speed(t, d, c, tg):
    if t < c[1] - 0.05:
        k = t / (c[1] - 0.05)
        img = sky(tg, 0.4, zoom=1 + 0.25 * k)
        lay = np.zeros_like(img)
        rng = np.random.default_rng(5)
        for i in range(160):
            a = rng.uniform(0, TAU); r0 = rng.uniform(0.05, 1.0)
            r1 = (r0 + (t * 0.5 + rng.random()) % 1.0) * W * 0.9
            r2 = r1 * 0.85
            cv2.line(lay, (int(W / 2 + math.cos(a) * r2), int(H * 0.45 + math.sin(a) * r2)), (int(W / 2 + math.cos(a) * r1), int(H * 0.45 + math.sin(a) * r1)), (0.6, 0.7, 1.0), max(2, int(3 * S)), cv2.LINE_AA)
        img += lay * 0.6
        draw_gal(img, "and", W * 0.5, H * 0.45, lerp(1.7, 2.6, ease(k)) * W, math.radians(74), math.radians(-38), 0.7, rot=0.03 * t, full=True)
        return img
    k = t - c[1] + 0.05
    img = sky(tg, 1.0)
    draw_gal(img, "and", W * 0.62, H * 0.32, 0.26 * W, math.radians(74), math.radians(-38), 0.9 * ease(k / 0.5))
    lay = np.zeros_like(img)
    cv2.circle(lay, (int(W * 0.62), int(H * 0.32)), int(150 * S), (0.5, 0.9, 1.0), max(3, int(5 * S)), cv2.LINE_AA)
    img += lay * ease((k - 0.4) / 0.4)
    hx = np.arange(W)
    hl = A["hill"][:W:1] if len(A["hill"]) >= W else np.interp(hx, np.arange(len(A["hill"])), A["hill"])
    hl = cv2.GaussianBlur(np.interp(hx, np.linspace(0, W, 4096), A["hill"]).astype(f32)[None, :], (0, 0), 40)[0]
    hl = (hl - hl.min()) / (hl.max() - hl.min() + 1e-6)
    top = H * 0.8 - hl * 260 * S
    m = (YY > top[None, :]).astype(f32)[..., None]
    img = img * (1 - m) + np.array([0.005, 0.006, 0.012], f32) * m
    return img + 1.5 * math.exp(-k / 0.1)


def sc_crash(t, d, c, tg):
    img = sky(tg, 0.45)
    k = ease(t / d) * 0.75 + 0.25 * t / d
    mx, my = lerp(W * 0.28, W * 0.43, k), lerp(H * 0.62, H * 0.5, k)
    ax, ay = lerp(W * 0.75, W * 0.58, k), lerp(H * 0.3, H * 0.42, k)
    sw = 0.4 * k ** 2
    draw_gal(img, "mw", mx, my, 1.05 * W, math.radians(55), math.radians(20), 0.65, rot=0.05 * t, swirl=sw)
    draw_gal(img, "and", ax, ay, 1.2 * W, math.radians(70), math.radians(-38), 0.65, rot=-0.05 * t, swirl=-sw)
    return img + 1.5 * math.exp(-t / 0.12)


def sc_stars(t, d, c, tg):
    img = sky(tg, 0.25)
    lay = np.zeros_like(img)
    dots(lay, A["st1"][:70], t, 160 * S, (0.55, 0.75, 1.2), 0.8)
    dots(lay, A["st2"][:70], t, -160 * S, (1.2, 0.85, 0.5), 0.8)
    img += lay + cv2.GaussianBlur(lay, (0, 0), 10 * S) * 1.5
    return img + 1.5 * math.exp(-t / 0.12)


def sc_end(t, d, c, tg):
    img = sky(tg, 0.4)
    k = ease(t / (d - 0.3))
    ang = 0.6 + 3.2 * k
    rr = W * 0.22 * (1 - k) + W * 0.02
    sw = 0.5 + 1.6 * k
    g = 0.62 - 0.22 * k
    draw_gal(img, "mw", W / 2 + math.cos(ang) * rr, H * 0.45 + math.sin(ang) * rr * 0.6, 1.1 * W, math.radians(55 - 20 * k), math.radians(20 + 40 * k), g, rot=0.4 * k, swirl=sw)
    draw_gal(img, "and", W / 2 - math.cos(ang) * rr, H * 0.45 - math.sin(ang) * rr * 0.6, 1.2 * W, math.radians(70 - 30 * k), math.radians(-38 + 60 * k), g, rot=-0.4 * k, swirl=sw)
    x0, x1, y0, y1 = box(W / 2, H * 0.45, W * 0.6, W * 0.6)
    dx = (XX[y0:y1, x0:x1] - W / 2) / (W * 0.3); dy = (YY[y0:y1, x0:x1] - H * 0.45) / (W * 0.2)
    ell = np.exp(-np.sqrt(dx * dx + dy * dy) * 1.6) * k
    img[y0:y1, x0:x1] += ell[..., None] * np.array([1.0, 0.85, 0.65], f32) * 1.4
    return img


RENDER = dict(hook=sc_hook, speed=sc_speed, crash=sc_crash, stars=sc_stars, end=sc_end)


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

HL = {"ANDROMEDA", "RACING", "TOWARD", "US", "HUNDRED", "TEN", "KILOMETERS", "SECOND", "SEE", "TELESCOPE", "FOUR", "FIVE",
      "BILLION", "COLLIDE", "MILKY", "WAY", "STARS", "FAR", "APART", "NONE", "HIT", "SWIRL", "GIANT", "GALAXY", "MILKDROMEDA"}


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
    hk, sp, cr, st, en = (SC[n] for n in ("hook", "speed", "crash", "stars", "end"))
    BLUE, GOLD, PINK, WHITE = (150, 200, 255), (255, 210, 120), (255, 150, 200), (255, 255, 255)
    if tg < sp["start"]:
        big("ANDROMEDA", 180, 120, BLUE, 11)
        if tg > hk["cl"][1]:
            big("HEADING OUR WAY", 290, 74, GOLD)
    elif tg < cr["start"]:
        if tg < sp["cl"][1] - 0.05:
            v = 110 * ease((tg - sp["start"] - 0.3) / 2.5)
            big(f"{v:.0f} KM/S", 190, 130, GOLD, 12)
            if tg > sp["start"] + 2.4:
                big("≈ 400,000 KM/H", 300, 64, WHITE)
        else:
            big("2.5 MILLION LIGHT-YEARS", 190, 66, BLUE, 8)
            big("VISIBLE TO THE NAKED EYE", 280, 56, WHITE, 6)
    elif tg < st["start"]:
        if tg < cr["cl"][1]:
            v = 4.5 * ease((tg - cr["start"] - 0.2) / 1.6)
            big(f"+{v:.1f} BILLION YEARS", 190, 84, GOLD, 9)
        else:
            big("GALACTIC COLLISION", 190, 90, PINK, 9)
    elif tg < en["start"]:
        big("STARS RARELY COLLIDE", 190, 80, GOLD, 9)
        if tg > st["cl"][1]:
            big("SPACE IS THAT EMPTY", 290, 64, WHITE)
    else:
        if tg > en["cl"][1] - 0.05:
            big("MILKDROMEDA", 210, 130, GOLD, 12)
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
    if i > 0 and tg - s["start"] < 0.2 and s["name"] in ("crash", "stars", "end"):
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
