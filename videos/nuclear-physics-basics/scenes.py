"""One function per chapter. Each gets (img, t, b, e, d): local time, sentence start/end times, duration."""
import math
import numpy as np
from neon import *

CX, CY = W / 2, H / 2
TAU = 2 * math.pi


def fr(t, b, e, k):
    return min(max((t - b[k]) / max(e[k] - b[k], 1e-3), 0), 1)


def ph(t, b, k0, k1=None, fade=0.4):
    """Alpha for a phase visible from beat k0 until beat k1."""
    a = A(t, b[k0] - 0.1) if k0 is not None else 1.0
    if k1 is not None and k1 < len(b):
        a *= F(t, b[k1] - 0.35, fade)
    return a


def atom(img, cx, cy, s, t, a, prog=1.0, Z=6, N=6, rn=9, electrons=True, orbit_col="cyan"):
    for k in range(3):
        ang = 60 * k
        ellipse(img, (cx, cy), (300 * s, 92 * s), ang, orbit_col, a * 0.8, 2, prog)
        if electrons and prog >= 1:
            u = t * (1.4 + 0.25 * k) + k * 2.1
            x, y = 300 * s * math.cos(u), 92 * s * math.sin(u)
            r = math.radians(ang)
            dot(img, (cx + x * math.cos(r) - y * math.sin(r), cy + x * math.sin(r) + y * math.cos(r)), 7 * max(s, 0.6), "grn", a)
    nucleus(img, cx, cy, Z, N, rn * s, a * min(1, prog * 2), t, jit=0.6 * s)


def title(img, s, a, y=95, size=54, c="wht"):
    text(img, s, (CX, y), size, c, a)


# ------------------------------------------------------------------ 1 intro
def intro(img, t, b, e, d):
    a1 = ph(t, b, 0, 3)
    atom(img, CX, 540, 1.3, t, a1, P(t, b[0], 2.0), rn=10)
    if t > b[1]:
        circle(img, (CX, 540), 70 + 10 * math.sin(t * 4), "yel", a1 * A(t, b[1]) * 0.6, 2)
    text(img, "THE NUCLEUS", (CX, 860), 64, "yel", a1 * A(t, b[2]))
    arrow(img, (CX, 815), (CX, 640), "yel", a1 * A(t, b[2]), 3, P(t, b[2], 0.5))
    a2 = A(t, b[3]) * F(t, d - 0.5)
    text(img, "NUCLEAR PHYSICS", (CX, 380), 140, "mag", a2, font="black")
    line(img, (460, 470), (1460, 470), "cyan", a2, 3, P(t, b[3], 0.8))
    text(img, "THE VERY BASICS", (CX, 530), 58, "cyan", a2, font="semi")
    icons = ["INSIDE", "FORCES", "DECAY", "ENERGY"]
    for i, lab in enumerate(icons):
        ti = b[4] + (e[4] - b[4]) * i / 4
        ai = A(t, ti) * F(t, d - 0.5)
        x, y = 360 + i * 400, 760
        if i == 0:
            nucleus(img, x, y, 4, 5, 13, ai, t, seed=1, jit=0.5)
        elif i == 1:
            circle(img, (x - 45, y), 24, "mag", ai, 3, fill=0.3); circle(img, (x + 45, y), 24, "cyan", ai, 3, fill=0.3)
            spring(img, (x - 21, y), (x + 21, y), "yel", ai, 2, 3, 7, t * 6)
        elif i == 2:
            nucleus(img, x - 30, y, 4, 5, 11, ai, t, seed=2)
            arrow(img, (x + 20, y - 10), (x + 90, y - 50), "grn", ai, 3)
        else:
            circle(img, (x - 38, y), 30, "org", ai, 3, fill=0.3); circle(img, (x + 38, y), 30, "org", ai, 3, fill=0.3)
            for k in range(8):
                r = k * TAU / 8
                line(img, (x + 75 * math.cos(r), y + 75 * math.sin(r)), (x + 100 * math.cos(r), y + 100 * math.sin(r)), "yel", ai, 2)
        text(img, lab, (x, y + 120), 36, "wht", ai)


# ------------------------------------------------------------------ 2 rutherford
_rng = np.random.default_rng(4)
RUTH = [(i / 14.0, _rng.uniform(-36, 36)) for i in range(2000)]


def rutherford(img, t, b, e, d):
    a = ph(t, b, 0, 5)
    text(img, "1911", (230, 170), 110, "yel", a, font="black")
    title(img, "RUTHERFORD'S GOLD FOIL EXPERIMENT", a * A(t, b[0] + 0.6), 95, 46)
    # apparatus
    rect(img, 140, 500, 310, 580, "org", a, 3, fill=0.15)
    text(img, "ALPHA SOURCE", (225, 625), 28, "org", a)
    fx = 1000
    line(img, (fx, 280), (fx, 800), "yel", a, 4, P(t, b[1], 0.8))
    for y in range(300, 800, 40):
        dot(img, (fx, y), 4, "yel", a * P(t, b[1], 0.8))
    text(img, "GOLD FOIL", (fx, 850), 32, "yel", a * A(t, b[1] + 0.5))
    circle(img, (fx, 540), 430, "gry", a * 0.35 * A(t, b[1] + 0.8), 2)
    text(img, "DETECTOR SCREEN", (fx, 92 + 30), 0 or 26, "gry", 0)
    if t > b[1]:
        v = 650.0
        for te, y0 in RUTH:
            tt = t - (b[1] + 0.5) - te
            if tt < 0 or tt > 3.5:
                continue
            yy = 540 + y0
            bb = (yy - 300) % 40 - 20
            th = 2 * math.atan(0.5 / max(abs(bb), 1e-3))
            dx_in = fx - 310
            s = v * tt
            if s < dx_in:
                pos = (310 + s, yy); dr = (1, 0)
            else:
                s2 = s - dx_in
                sg = -1 if bb < 0 else 1
                dr = (math.cos(th), sg * math.sin(th))
                pos = (fx + dr[0] * s2, yy + dr[1] * s2)
            if not (0 < pos[0] < W and 0 < pos[1] < H):
                continue
            c = "red" if th > math.pi / 2 and s > dx_in else "grn"
            line(img, (pos[0] - dr[0] * 26, pos[1] - dr[1] * 26), pos, c, a * 0.8, 2)
            dot(img, pos, 3.5, c, a)
    text(img, "MOST PASS STRAIGHT THROUGH", (1480, 470), 30, "grn", a * A(t, b[2]))
    text(img, "A FEW BOUNCE BACK!", (560, 330), 36, "red", a * A(t, b[3]))
    qa = a * A(t, b[4])
    text(img, '"As if you fired a 15-inch shell at a piece of tissue paper', (CX, 950), 38, "wht", qa, font="semi")
    text(img, 'and it came back and hit you."', (CX, 1000), 38, "wht", qa, font="semi")
    a2 = A(t, b[5]) * F(t, d - 0.5)
    circle(img, (CX, 540), 330, "cyan", a2 * 0.6, 2)
    for k in range(40):
        r = k * TAU / 40 + t * 0.2
        dot(img, (CX + 330 * math.cos(r), 540 + 330 * math.sin(r)), 2, "cyan", a2 * 0.5)
    dot(img, (CX, 540), 6, "mag", a2)
    circle(img, (CX, 540), 16 + 4 * math.sin(t * 5), "mag", a2, 2)
    text(img, "+", (CX + 30, 510), 40, "mag", a2)
    text(img, "ATOM: MOSTLY EMPTY SPACE", (CX, 150), 48, "cyan", a2)
    text(img, "THE NUCLEUS", (CX, 640), 52, "yel", a2 * A(t, b[6]))
    text(img, "tiny · dense · positive", (CX, 700), 34, "wht", a2 * A(t, b[6] + 0.5), font="semi")


# ------------------------------------------------------------------ 3 scale
_cl = np.random.default_rng(6)
CLOUD = np.stack([_cl.normal(0, 1, 400), _cl.normal(0, 1, 400), _cl.random(400) * TAU], 1)


def scale(img, t, b, e, d):
    a0 = ph(t, b, 0, 1)
    text(img, "HOW SMALL?", (CX, 470), 130, "yel", a0, font="black")
    dot(img, (CX, 640), 3, "mag", a0)
    circle(img, (CX, 640), 14 + 6 * math.sin(t * 5), "mag", a0, 2)
    a = ph(t, b, 1, 3)
    c0 = (620, 560)
    circle(img, c0, 300, "cyan", a * 0.8, 2, P(t, b[1], 1.0))
    for x, y, p in CLOUD[:200]:
        r = 300 * min(0.97, abs(x) * 0.5 + 0.2)
        ang = p + t * 0.5
        dot(img, (c0[0] + r * math.cos(ang), c0[1] + r * math.sin(ang)), 2, "grn", a * 0.45)
    text(img, "ATOM  ≈ 0.1 nm", (620, 200), 48, "cyan", a * A(t, b[1] + 0.4))
    text(img, "0.000 000 000 1 m", (620, 255), 30, "wht", a * A(t, b[1] + 0.8), font="semi")
    a2 = a * A(t, b[2])
    dot(img, c0, 2.5, "mag", a2)
    line(img, (c0[0] + 6, c0[1] - 4), (1360, 450), "wht", a2 * 0.5, 1)
    line(img, (c0[0] + 6, c0[1] + 4), (1360, 670), "wht", a2 * 0.5, 1)
    circle(img, (1480, 560), 130, "wht", a2 * 0.6, 2)
    nucleus(img, 1480, 560, 6, 6, 15, a2, t, jit=0.8)
    text(img, "NUCLEUS", (1480, 380), 44, "mag", a2)
    text(img, "~100,000× SMALLER", (1480, 760), 40, "yel", a2 * A(t, b[2] + 0.6))
    # stadium
    a3 = A(t, b[3]) * F(t, d - 0.5)
    sc = (CX, 600)
    ellipse(img, sc, (760, 330), 0, "pur", a3, 3, P(t, b[3], 1.0))
    ellipse(img, sc, (610, 250), 0, "pur", a3 * 0.7, 2, P(t, b[3], 1.2))
    pitch = [(-380, -150), (380, -150), (430, 150), (-430, 150)]
    poly(img, [(sc[0] + x, sc[1] + y) for x, y in pitch], "grn", a3 * 0.8, 2, P(t, b[3] + 0.4, 1.0), closed=True)
    line(img, (sc[0], sc[1] - 150), (sc[0], sc[1] + 150), "grn", a3 * 0.6, 2, P(t, b[3] + 0.8, 0.6))
    ellipse(img, sc, (70, 32), 0, "grn", a3 * 0.6, 2, P(t, b[3] + 0.9, 0.6))
    dot(img, sc, 5, "mag", a3)
    circle(img, sc, 12 + 6 * (0.5 + 0.5 * math.sin(t * 4)), "mag", a3 * 0.8, 2)
    text(img, "ATOM = STADIUM", (430, 170), 44, "pur", a3 * A(t, b[3] + 0.6))
    text(img, "NUCLEUS = MARBLE", (1490, 170), 44, "mag", a3 * A(t, b[3] + 1.4))
    arrow(img, (1440, 210), (sc[0] + 20, sc[1] - 20), "mag", a3 * A(t, b[3] + 1.4), 2, P(t, b[3] + 1.4, 0.7))
    a4 = a3 * A(t, b[4])
    for x, y, p in CLOUD:
        q = p + t * 1.7
        px = sc[0] + 700 * math.tanh(x * 0.6) * 0.9 + 18 * math.cos(q)
        py = sc[1] + 300 * math.tanh(y * 0.6) * 0.9 + 18 * math.sin(q)
        dot(img, (px, py), 2.2, "grn", a4 * 0.5)
    text(img, "ELECTRON CLOUD", (CX, 990), 38, "grn", a4)
    text(img, "99.9% OF THE MASS", (CX, 470), 60, "yel", a3 * A(t, b[5]), font="black")
    text(img, "YOU ARE MOSTLY EMPTY SPACE", (CX, 90 + 0), 52, "cyan", a3 * A(t, b[6]))


# ------------------------------------------------------------------ 4 nucleons
ELEMS = [("H", 1, 0, 26), ("He", 2, 2, 22), ("C", 6, 6, 15), ("O", 8, 8, 13), ("Fe", 26, 30, 7), ("Au", 79, 118, 4.6)]


def nucleons(img, t, b, e, d):
    a0 = ph(t, b, 0, 1)
    nucleus(img, CX, 520, 6, 6, 18 + 14 * P(t, 0, 3), a0, t, jit=1.0)
    text(img, "INSIDE THE NUCLEUS", (CX, 900), 64, "wht", a0, font="black")
    a = ph(t, b, 1, 5)
    for i, (x, c, lab) in enumerate([(640, "mag", "PROTON"), (1280, "cyan", "NEUTRON")]):
        ai = a * A(t, b[1] + i * 0.5)
        circle(img, (x, 430), 120, c, ai, 4, fill=0.25)
        if i == 0:
            line(img, (x - 40, 430), (x + 40, 430), "wht", ai, 6); line(img, (x, 390), (x, 470), "wht", ai, 6)
        text(img, lab, (x, 610), 56, c, ai)
    text(img, "NUCLEONS", (CX, 120), 64, "yel", a * A(t, b[1] + 1.5))
    text(img, "CHARGE  +1", (640, 690), 40, "wht", a * A(t, b[2]), font="semi")
    text(img, "CHARGE  0", (1280, 690), 40, "wht", a * A(t, b[3]), font="semi")
    ae = a * A(t, b[4])
    dot(img, (CX, 430), 6, "grn", ae)
    text(img, "ELECTRON", (CX, 480), 28, "grn", ae)
    text(img, "EACH ≈ 1,836 × HEAVIER THAN AN ELECTRON", (CX, 830), 44, "yel", a * A(t, b[4] + 1.0))
    a2 = ph(t, b, 5, 8)
    text(img, "ATOMIC NUMBER  Z  =  NUMBER OF PROTONS", (CX, 150), 50, "mag", a2)
    text(img, "Z decides the element", (CX, 215), 36, "wht", a2 * A(t, b[5] + 2.0), font="semi")
    for i, (sym, z, n, rn) in enumerate(ELEMS):
        ti = b[6] + (e[6] - b[6]) * i / 6.0 - 0.1
        ai = a2 * A(t, ti)
        x = 200 + i * 304
        nucleus(img, x, 560, z, n, rn, ai, t, seed=i, jit=0.4)
        text(img, sym, (x, 790), 80, "wht", ai, font="black")
        text(img, f"Z = {z}", (x, 860), 34, "mag", ai, font="semi")
    text(img, "+1 PROTON  →  A NEW ELEMENT", (CX, 960), 46, "yel", a2 * A(t, b[7]))
    a3 = A(t, b[8]) * F(t, d - 0.5)
    text(img, "MASS NUMBER  A  =  PROTONS + NEUTRONS", (CX, 150), 50, "cyan", a3)
    a4 = a3 * A(t, b[9])
    nucleus(img, 700, 580, 6, 6, 30, a4, t, jit=1.0)
    text(img, "6 protons + 6 neutrons", (700, 850), 38, "wht", a4, font="semi")
    text(img, "C", (1330, 600), 260, "wht", a4, font="black")
    text(img, "12", (1180, 470), 90, "cyan", a4 * A(t, b[9] + 1.0), font="black")
    text(img, "6", (1195, 730), 90, "mag", a4 * A(t, b[9] + 1.6), font="black")
    text(img, "A", (1060, 470), 44, "cyan", a4 * A(t, b[9] + 1.0))
    text(img, "Z", (1080, 730), 44, "mag", a4 * A(t, b[9] + 1.6))


# ------------------------------------------------------------------ 5 isotopes
def isotopes(img, t, b, e, d):
    a0 = ph(t, b, 0, 1)
    nucleus(img, CX - 250, 540, 3, 3, 26, a0, t, seed=4)
    nucleus(img, CX + 250, 540, 3, 4 + int(t * 2) % 3, 26, a0, t, seed=4)
    text(img, "NEUTRON COUNT CAN VARY", (CX, 860), 60, "cyan", a0, font="black")
    text(img, "ISOTOPES", (CX, 110), 72, "yel", A(t, b[1]) * F(t, d - 0.5), font="black")
    text(img, "same protons  ·  different neutrons", (CX, 180), 38, "wht", A(t, b[1] + 0.8) * F(t, d - 0.5), font="semi")
    a = ph(t, b, 2, 8)
    names = [("HYDROGEN", "¹H", 0), ("DEUTERIUM", "²H", 1), ("TRITIUM", "³H", 2)]
    for i, (nm, sym, n) in enumerate(names):
        ai = a * A(t, b[2 + i])
        x = 400 + i * 560
        hot = 1.0 + 0.6 * A(t, b[5]) * F(t, b[6])
        circle(img, (x, 540), 190, "cyan", ai * 0.6 * hot, 2)
        u = t * 1.6 + i
        dot(img, (x + 190 * math.cos(u), 540 + 190 * math.sin(u)), 8, "grn", ai)
        jit = 2.5 if (i == 2 and t > b[7]) else 0.4
        nucleus(img, x, 540, 1, n, 26, ai, t, seed=3, jit=jit)
        text(img, nm, (x, 790), 46, "wht", ai)
        text(img, sym, (x, 300), 60, "cyan", ai, font="black")
    text(img, "SAME CHEMISTRY  (electrons only see protons)", (CX, 900), 40, "grn", a * A(t, b[5]))
    text(img, "STABLE", (960, 860), 40, "grn", a * A(t, b[7]))
    if t > b[7]:
        text(img, "RADIOACTIVE", (1520, 860), 40, "red", a * A(t, b[7] + 0.8) * (0.7 + 0.3 * math.sin(t * 12)))
    a2 = A(t, b[8]) * F(t, d - 0.5)
    for i, (n, st) in enumerate([(6, True), (7, True), (8, False)]):
        ai = a2 * A(t, b[8] + i * 0.8)
        x = 400 + i * 560
        nucleus(img, x, 520, 6, n, 17, ai, t, seed=5, jit=2.0 if not st else 0.4)
        text(img, f"CARBON-{6 + n}", (x, 760), 46, "wht", ai)
        text(img, "STABLE" if st else "UNSTABLE", (x, 830), 40, "grn" if st else "red", ai)
    text(img, "WHY?", (CX, 960), 70, "yel", a2 * A(t, b[9]), font="black")


# ------------------------------------------------------------------ 6 strong force
_nb = {}


def neighbours(xy, rn, k=2.3):
    key = (len(xy), round(rn, 1))
    if key not in _nb:
        dd = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        _nb[key] = [(i, j) for i in range(len(xy)) for j in range(i + 1, len(xy)) if dd[i, j] < rn * 1.85 * k * 0.75]
    return _nb[key]


def strong(img, t, b, e, d):
    text(img, "?", (CX, 540), 300, "yel", A(t, b[0]) * F(t, b[1] - 0.3), font="black")
    a = ph(t, b, 1, 3)
    sep = 420 - 230 * P(t, b[2], 1.5)
    for s in (-1, 1):
        x = CX + s * sep / 2
        circle(img, (x, 520), 90, "mag", a, 4, fill=0.25)
        line(img, (x - 30, 520), (x + 30, 520), "wht", a, 5); line(img, (x, 490), (x, 550), "wht", a, 5)
        L = 90 + 140 * P(t, b[2], 1.5) + 10 * math.sin(t * 10)
        arrow(img, (x + s * 110, 520), (x + s * (110 + L), 520), "red", a, 5, head=26)
    text(img, "LIKE CHARGES REPEL", (CX, 760), 56, "red", a * A(t, b[1] + 0.5))
    a2 = ph(t, b, 3, 8)
    xy0, _ = None, None
    blow = P(t, b[3] + 0.6, 1.2) * (1 - P(t, b[4], 1.2))
    pts, order = pack(18, 7)
    offs = pts * 26 * 1.85 * blow * 5
    xy, isp = nucleus(img, CX, 540, 8, 10, 26, a2, t, seed=7, jit=0.8 + 6 * blow, offsets=offs)
    text(img, "IT SHOULD BLOW APART!", (CX, 930), 52, "red", a2 * A(t, b[3] + 1.0) * F(t, b[4]))
    sa = a2 * A(t, b[4] + 1.0)
    if sa > 0:
        for i, j in neighbours(xy - offs, 26):
            spring(img, xy[i], xy[j], "yel", sa * 0.85, 2, 3, 5, t * 8 + i)
    text(img, "THE STRONG NUCLEAR FORCE", (CX, 110), 70, "yel", a2 * A(t, b[5]), font="black")
    text(img, "≈ 100 × STRONGER THAN THE ELECTRIC PUSH (at nuclear distances)", (CX, 930), 40, "wht", a2 * A(t, b[6]), font="semi")
    for k, (c1, c2) in enumerate([("mag", "mag"), ("mag", "cyan"), ("cyan", "cyan")]):
        ak = a2 * A(t, b[7] + k * 0.9)
        x = 420 + k * 540
        circle(img, (x - 50, 1010), 22, c1, ak, 3, fill=0.3)
        circle(img, (x + 50, 1010), 22, c2, ak, 3, fill=0.3)
        spring(img, (x - 28, 1010), (x + 28, 1010), "yel", ak, 2, 3, 5, t * 8)
    a3 = ph(t, b, 8, 11)
    ox, oy = 320, 860
    sx = 1350 / 6.0
    line(img, (ox, oy), (ox + 1400, oy), "wht", a3, 2, P(t, b[8], 0.6))
    line(img, (ox, oy), (ox, 200), "wht", a3, 2, P(t, b[8], 0.6))
    text(img, "DISTANCE BETWEEN NUCLEONS", (ox + 700, oy + 55), 34, "wht", a3)
    text(img, "FORCE STRENGTH", (ox - 50, 530), 34, "wht", a3, rot=1)
    for f_ in range(1, 7):
        text(img, f"{f_} fm", (ox + f_ * sx, oy + 18), 24, "gry", a3, anchor="mt", font="semi")
    rs = np.linspace(0.75, 6, 200)
    ys = 620 * np.exp(-(rs - 0.75) / 0.42)
    poly(img, np.stack([ox + rs * sx, oy - np.minimum(ys, 640)], 1), "yel", a3, 4, P(t, b[8] + 0.6, 2.0))
    text(img, "STRONG: huge, but short range", (ox + 560, 300), 40, "yel", a3 * A(t, b[9]))
    ye = 120 / rs ** 1.0
    poly(img, np.stack([ox + rs * sx, oy - ye], 1), "mag", a3, 4, P(t, b[10], 2.0))
    text(img, "ELECTRIC: weaker, but reaches far", (ox + 900, 700), 40, "mag", a3 * A(t, b[10] + 1.0))
    dashed(img, (ox + 2.5 * sx, oy), (ox + 2.5 * sx, 220), "gry", a3 * A(t, b[9] + 0.5), 2)
    a4 = A(t, b[11]) * F(t, d - 0.5)
    xy, isp = nucleus(img, CX, 560, 20, 26, 20, a4, t, seed=11, jit=0.6)
    if a4 > 0:
        for i, j in neighbours(xy, 20):
            spring(img, xy[i], xy[j], "yel", a4 * 0.6, 1, 2, 3, t * 8 + i)
        P_ = np.nonzero(isp)[0]
        rr = np.random.default_rng(1)
        for _ in range(28):
            i, j = rr.choice(P_, 2, replace=False)
            dashed(img, xy[i], xy[j], "mag", a4 * 0.35 * A(t, b[11] + 1.5), 1, 8, 8, t * 30)
    text(img, "TUG OF WAR", (CX, 110), 70, "wht", a4, font="black")
    text(img, "strong grip: neighbors only", (480, 230), 34, "yel", a4 * A(t, b[11] + 0.8), font="semi")
    text(img, "electric push: everyone", (1440, 230), 34, "mag", a4 * A(t, b[11] + 2.2), font="semi")
    text(img, "NEUTRONS = GLUE", (CX, 920), 56, "cyan", a4 * A(t, b[12]))
    text(img, "heavy nuclei need extra neutrons", (CX, 990), 38, "wht", a4 * A(t, b[13]), font="semi")


# ------------------------------------------------------------------ 7 quarks
def hadron(img, cx, cy, R, flav, t, a, qa=1.0, c="mag"):
    circle(img, (cx, cy), R, c, a, 3, fill=0.12)
    cols = ["red", "grn", "blu"]
    pts = []
    for k in range(3):
        u = t * 0.9 + k * TAU / 3
        rr = R * (0.45 + 0.06 * math.sin(t * 3 + k))
        pts.append((cx + rr * math.cos(u), cy + rr * math.sin(u)))
    for k in range(3):
        spring(img, pts[k], pts[(k + 1) % 3], "yel", a * qa * 0.8, 2, 6, R * 0.04, t * 12 + k)
    for k in range(3):
        circle(img, pts[k], R * 0.16, cols[k], a * qa, 3, fill=0.35)
        text(img, flav[k], pts[k], int(R * 0.2), "wht", a * qa)


def quarks(img, t, b, e, d):
    a = F(t, d - 0.5)
    grow = P(t, b[0], 2.0)
    shift = P(t, b[3], 1.0)
    shrink = P(t, b[6], 1.2)
    R = (80 + 170 * grow) * (1 - 0.15 * shift) * (1 - 0.55 * shrink)
    xp = CX - 420 * shift
    hadron(img, xp, 520, R, "uud", t, a, A(t, b[1]) * (1 - shrink))
    text(img, "PROTON = up · up · down", (xp, 520 + R + 70), 44, "mag", a * A(t, b[2]))
    text(img, "QUARKS", (CX, 110), 72, "yel", a * A(t, b[1]), font="black")
    an = a * A(t, b[3])
    hadron(img, CX + 420, 520, R, "udd", t + 1, an, 1 - shrink, c="cyan")
    text(img, "NEUTRON = up · down · down", (CX + 420, 520 + R + 70), 44, "cyan", an)
    text(img, "GLUONS  (carry the strong force)", (CX, 960), 44, "yel", a * A(t, b[4]))
    ar = a * A(t, b[5])
    if ar > 0:
        for k in range(5):
            y = 520 - R * 0.5 + k * R * 0.25
            spring(img, (xp + R, y), (CX + 420 - R, y), "yel", ar * 0.5, 1, 8, 4, t * 6 + k)
        text(img, "RESIDUAL STRONG FORCE", (CX, 200), 40, "wht", ar, font="semi")
    text(img, "p", (xp, 520), 90, "wht", a * shrink, font="black")
    text(img, "n", (CX + 420, 520), 90, "wht", a * shrink, font="black")


# ------------------------------------------------------------------ 8 binding energy
def binding(img, t, b, e, d):
    a = ph(t, b, 0, 4)
    tilt = math.radians(-7) * P(t, b[1] + 3.0, 1.5)
    pv = (CX, 300)
    L = 560
    pl = (pv[0] - L * math.cos(tilt), pv[1] - L * math.sin(tilt))
    pr = (pv[0] + L * math.cos(tilt), pv[1] + L * math.sin(tilt))
    line(img, (CX, 300), (CX, 860), "wht", a, 4); line(img, (CX - 160, 860), (CX + 160, 860), "wht", a, 4)
    poly(img, [(CX - 30, 300), (CX, 260), (CX + 30, 300)], "wht", a, 3)
    line(img, pl, pr, "wht", a, 4)
    for p in (pl, pr):
        line(img, p, (p[0] - 140, p[1] + 260), "gry", a, 2); line(img, p, (p[0] + 140, p[1] + 260), "gry", a, 2)
        poly(img, [(p[0] - 170, p[1] + 260), (p[0] - 120, p[1] + 300), (p[0] + 120, p[1] + 300), (p[0] + 170, p[1] + 260)], "wht", a, 3)
    al = a * A(t, b[1])
    nucleus(img, pl[0], pl[1] + 200, 2, 2, 26, al, t, seed=2, jit=0.5)
    text(img, "HELIUM-4 NUCLEUS", (pl[0], pl[1] + 360), 38, "wht", al)
    for k, c in enumerate(["mag", "mag", "cyan", "cyan"]):
        ar = a * A(t, b[1] + 1.5 + k * 0.3)
        circle(img, (pr[0] - 105 + k * 70, pr[1] + 225), 26, c, ar, 3, fill=0.28)
    text(img, "2 PROTONS + 2 NEUTRONS", (pr[0], pr[1] + 360), 38, "wht", a * A(t, b[1] + 2.5))
    text(img, "0.8% LIGHTER", (pl[0], pl[1] - 60), 56, "yel", a * A(t, b[2]), font="black")
    text(img, "WHERE DID THE MASS GO?", (CX, 110), 56, "wht", a * A(t, b[3]))
    a2 = ph(t, b, 4, 6)
    sz = int(200 + 20 * P(t, b[4], 3))
    text(img, "E = mc²", (CX, 470), sz, "yel", a2, font="black")
    text(img, "mass is energy", (CX, 650), 50, "wht", a2 * A(t, b[4] + 2.0), font="semi")
    text(img, "c² = 90,000,000,000,000,000 m²/s²", (CX, 780), 48, "cyan", a2 * A(t, b[5] + 1.5))
    text(img, "a tiny bit of mass = a colossal amount of energy", (CX, 860), 38, "wht", a2 * A(t, b[5] + 3.0), font="semi")
    a3 = A(t, b[6]) * F(t, d - 0.5)
    pull = P(t, b[7], 2.0) * (1 - P(t, b[8], 1.0))
    pts, _ = pack(4, 2)
    xy, _ = nucleus(img, CX, 540, 2, 2, 40, a3, t, seed=2, jit=0.5, offsets=pts * 160 * pull)
    for k in range(14):
        r = k * TAU / 14 + t * 0.3
        L1, L2 = 170 + 30 * math.sin(t * 5 + k), 240 + 30 * math.sin(t * 5 + k)
        line(img, (CX + L1 * math.cos(r), 540 + L1 * math.sin(r)), (CX + L2 * math.cos(r), 540 + L2 * math.sin(r)), "yel", a3 * (1 - pull) * 0.8, 3)
    text(img, "MASS DEFECT  →  BINDING ENERGY", (CX, 120), 58, "yel", a3, font="black")
    text(img, "energy needed to pull it apart", (CX, 900), 44, "wht", a3 * A(t, b[7]), font="semi")
    text(img, "MORE BINDING ENERGY PER NUCLEON = MORE STABLE", (CX, 980), 44, "grn", a3 * A(t, b[8]))


# ------------------------------------------------------------------ 9 curve
def be_curve():
    pts = [(1, 0.0), (2, 1.11), (3, 2.57), (4, 7.07), (6, 5.33), (7, 5.61), (9, 6.46), (11, 6.93), (12, 7.68), (14, 7.48), (16, 7.98), (20, 8.03)]
    for A_ in range(24, 241, 2):
        Z = A_ / (1.98 + 0.0155 * A_ ** (2 / 3))
        B = 15.75 * A_ - 17.8 * A_ ** (2 / 3) - 0.711 * Z * (Z - 1) / A_ ** (1 / 3) - 23.7 * (A_ - 2 * Z) ** 2 / A_
        pts.append((A_, B / A_ + 0.05))
    return np.array(pts)


BEC = be_curve()
GX0, GY0, GX1, GY1 = 300, 900, 1720, 200


def gpt(A_, be):
    return (GX0 + A_ / 240 * (GX1 - GX0), GY0 - be / 9.5 * (GY0 - GY1))


def curve_axes(img, a, t, t0):
    line(img, (GX0, GY0), (GX1 + 30, GY0), "wht", a, 2, P(t, t0, 0.6))
    line(img, (GX0, GY0), (GX0, GY1 - 30), "wht", a, 2, P(t, t0, 0.6))
    for A_ in range(0, 241, 40):
        text(img, str(A_), (gpt(A_, 0)[0], GY0 + 16), 26, "gry", a, anchor="mt", font="semi")
    for be in range(0, 10, 2):
        text(img, str(be), (GX0 - 18, gpt(0, be)[1]), 26, "gry", a, anchor="rm", font="semi")
    text(img, "MASS NUMBER (A)", ((GX0 + GX1) / 2, GY0 + 70), 34, "wht", a)
    text(img, "BINDING ENERGY PER NUCLEON (MeV)", (GX0 - 90, (GY0 + GY1) / 2), 30, "wht", a, rot=1)


def curve(img, t, b, e, d):
    a = F(t, d - 0.5)
    curve_axes(img, a * A(t, b[0]), t, b[0])
    pts = np.array([gpt(x, y) for x, y in BEC])
    poly(img, pts, "yel", a, 4, P(t, b[0] + 1.0, (e[1] - b[0] - 1.0)))
    for nm, A_, be, dy in [("H-2", 2, 1.11, 30), ("He-4", 4, 7.07, -36), ("C-12", 12, 7.68, 40), ("O-16", 16, 7.98, -40),
                           ("Fe-56", 56, 8.79, -46), ("U-238", 238, 7.57, -40)]:
        x, y = gpt(A_, be)
        when = b[0] + 1.0 + (e[1] - b[0] - 1.0) * (A_ / 240) ** 0.7
        ai = a * A(t, when)
        dot(img, (x, y), 7, "wht", ai)
        text(img, nm, (x + (30 if A_ < 200 else -10), y + dy), 30, "wht", ai, anchor="lm" if A_ < 200 else "rm")
    fx, fy = gpt(56, 8.79)
    af = a * A(t, b[2])
    circle(img, (fx, fy), 26 + 6 * math.sin(t * 4), "red", af, 3)
    text(img, "IRON: MOST TIGHTLY BOUND", (fx + 50, fy + 90), 40, "red", af, anchor="lm")
    a5 = a * A(t, b[4])
    arrow(img, gpt(14, 4.0), gpt(46, 7.2), "grn", a5, 4, P(t, b[5], 1.0), 22)
    text(img, "FUSION", gpt(40, 4.2), 64, "grn", a * A(t, b[5]), font="black")
    text(img, "join light nuclei", gpt(40, 3.3), 32, "grn", a * A(t, b[5] + 0.6), font="semi")
    arrow(img, gpt(215, 5.6), gpt(90, 7.6), "org", a5, 4, P(t, b[6], 1.0), 22)
    text(img, "FISSION", gpt(170, 4.6), 64, "org", a * A(t, b[6]), font="black")
    text(img, "split heavy nuclei", gpt(170, 3.7), 32, "org", a * A(t, b[6] + 0.6), font="semi")
    text(img, "TOWARD IRON = ENERGY RELEASED", (CX, 110), 50, "wht", a * A(t, b[4]))


# ------------------------------------------------------------------ 10 stability
SX0, SY0 = 330, 960
SXs, SYs = 1350 / 150, 820 / 100
_r = np.random.default_rng(12)
STABLE, UNSTABLE = [], []
for A_ in range(1, 210):
    Z = A_ / (1.98 + 0.0155 * A_ ** (2 / 3))
    STABLE.append((A_ - round(Z), round(Z), A_))
for Z in range(1, 101):
    A0 = [a_ for a_ in range(1, 300) if round(a_ / (1.98 + 0.0155 * a_ ** (2 / 3))) == Z]
    n0 = (A0[0] - Z) if A0 else int(Z * 1.55)
    w = 4 + 0.22 * Z
    for n in range(int(n0 - w), int(n0 + w * 1.2)):
        if 0 <= n <= 150 and _r.random() < 0.85:
            UNSTABLE.append((n, Z, _r.random()))


def spt(n, z):
    return (SX0 + n * SXs, SY0 - z * SYs)


def stability(img, t, b, e, d):
    a = F(t, d - 0.5)
    a0 = ph(t, b, 0, 1)
    text(img, "WHY DO SOME NUCLEI", (CX, 440), 90, "wht", a0, font="black")
    text(img, "FALL APART?", (CX, 560), 90, "red", a0, font="black")
    aa = a * A(t, b[1])
    line(img, (SX0, SY0), (SX0 + 1400, SY0), "wht", aa, 2); line(img, (SX0, SY0), (SX0, SY0 - 860), "wht", aa, 2)
    text(img, "NEUTRONS (N)  →", (SX0 + 700, SY0 + 50), 36, "cyan", aa)
    text(img, "PROTONS (Z)  →", (SX0 - 50, SY0 - 430), 36, "mag", aa, rot=1)
    au = a * A(t, b[5])
    for n, z, ph_ in UNSTABLE:
        x, y = spt(n, z)
        fl = 0.35 + 0.25 * math.sin(t * 6 + ph_ * 40)
        dot(img, (x, y), 2.5, "mag", au * fl)
    pr = P(t, b[1] + 0.8, 3.0)
    for n, z, A_ in STABLE:
        if A_ / 209 <= pr:
            x, y = spt(n, z)
            rect(img, x - 3, y - 3, x + 3, y + 3, "cyan", a, 1, fill=0.9)
    text(img, "VALLEY OF STABILITY", spt(120, 40), 50, "cyan", a * A(t, b[1] + 3.0), font="black")
    ae = a * A(t, b[2])
    dashed(img, spt(0, 0), spt(100, 100), "wht", ae * 0.8, 2)
    text(img, "N = Z", spt(38, 52), 38, "wht", ae)
    ah = a * A(t, b[3])
    arrow(img, spt(85, 72), spt(118, 77), "cyan", ah, 3, P(t, b[3], 0.8))
    text(img, "extra neutrons", spt(125, 85), 34, "cyan", ah, font="semi")
    text(img, "≈ 250 STABLE NUCLEI", (430, 270), 46, "yel", a * A(t, b[4]), anchor="lm")
    text(img, "THOUSANDS UNSTABLE", (430, 330), 40, "mag", a * A(t, b[5]), anchor="lm")
    text(img, "→ RADIOACTIVITY", (430, 405), 52, "red", a * A(t, b[6]), anchor="lm", font="black")


# ------------------------------------------------------------------ 11 decay
def decay(img, t, b, e, d):
    a = ph(t, b, 0, 1)
    rect(img, 560, 300, 1360, 760, "gry", a, 3)
    rng = np.random.default_rng(8)
    for k in range(60):
        x, y = rng.uniform(640, 1280), rng.uniform(360, 700)
        circle(img, (x, y), rng.uniform(10, 50), "pur", a * 0.35 * P(t, b[0] + 2, 3), 2)
    text(img, "1896 · HENRI BECQUEREL", (CX, 180), 56, "yel", a)
    text(img, "uranium fogged a wrapped photographic plate", (CX, 850), 38, "wht", a * A(t, b[0] + 2), font="semi")
    a1 = ph(t, b, 1, 2)
    for i, (s, c) in enumerate([("α", "red"), ("β", "grn"), ("γ", "pur")]):
        text(img, s, (560 + i * 400, 520), 260, c, a1 * A(t, b[1] + 0.4 * i), font="black")
    # alpha
    aa = ph(t, b, 2, 4)
    text(img, "α  ALPHA DECAY", (CX, 110), 64, "red", aa, font="black")
    nucleus(img, 760, 540, 22, 28, 15, aa, t, seed=21, jit=1.0)
    fly = P(t, b[2] + 2.5, 2.5)
    ex = 980 + 650 * fly
    nucleus(img, ex, 540, 2, 2, 15, aa * A(t, b[2] + 2.0), t, seed=2)
    text(img, "helium-4 nucleus  (2p + 2n)", (ex, 640), 34, "red", aa * A(t, b[2] + 3.0), font="semi")
    text(img, "U-238  →  Th-234  +  α", (CX, 880), 56, "wht", aa * A(t, b[3]))
    text(img, "92 protons → 90 protons", (CX, 950), 38, "mag", aa * A(t, b[3] + 1.0), font="semi")
    # beta
    ab = ph(t, b, 4, 8)
    text(img, "β  BETA DECAY", (CX, 110), 64, "grn", ab, font="black")
    xy, isp = nucleus(img, 700, 560, 6, 8, 26, ab, t, seed=14, jit=0.5)
    k = int(np.argmax(xy[:, 0] - 1000 * isp))
    hx, hy = xy[k]
    flip = A(t, b[5])
    if flip > 0:
        circle(img, (hx, hy), 26, "mag", ab * flip, 4, fill=0.4)
        line(img, (hx - 10, hy), (hx + 10, hy), "wht", ab * flip, 3); line(img, (hx, hy - 10), (hx, hy + 10), "wht", ab * flip, 3)
    circle(img, (hx, hy), 40 + 4 * math.sin(t * 8), "yel", ab * A(t, b[4] + 1.5), 2)
    text(img, "n → p", (hx + 10, hy - 90), 44, "yel", ab * A(t, b[4] + 2.0))
    se = P(t, b[5] + 0.3, 2.0)
    ep = (hx + 60 + 800 * se, hy - 30 - 260 * se)
    dot(img, ep, 9, "grn", ab * flip); text(img, "electron  e⁻", (ep[0], ep[1] - 40), 34, "grn", ab * flip, font="semi")
    vp = (hx + 60 + 900 * se, hy + 30 + 200 * se)
    dashed(img, (hx + 40, hy + 20), vp, "wht", ab * flip * 0.6, 2, 10, 10, t * 60)
    text(img, "antineutrino", (vp[0], vp[1] + 40), 30, "wht", ab * flip * 0.8, font="semi")
    text(img, "C-14  →  N-14", (CX, 900), 56, "wht", ab * A(t, b[6]))
    text(img, "mirror version (β⁺):  p → n + positron", (CX, 970), 38, "cyan", ab * A(t, b[7]), font="semi")
    # gamma
    ag = ph(t, b, 8, 10)
    text(img, "γ  GAMMA DECAY", (CX, 110), 64, "pur", ag, font="black")
    R = nuc_radius(30, 14)
    nucleus(img, 600, 540, 14, 16, 14, ag, t, seed=30, jit=3.0 * (1 - P(t, b[8] + 3, 1)))
    circle(img, (600, 540), R + 20 + 8 * math.sin(t * 20), "yel", ag * (1 - P(t, b[8] + 3, 1)), 2)
    if t > b[8] + 2.8:
        x0 = 600 + R + 30
        x1 = min(x0 + 900 * (t - b[8] - 2.8), 1850)
        xs = np.linspace(x0, x1, 200)
        poly(img, np.stack([xs, 540 + 30 * np.sin((xs - x0) / 18 - t * 12)], 1), "pur", ag, 3)
    text(img, "high-energy light", (1300, 640), 38, "pur", ag * A(t, b[8] + 4), font="semi")
    text(img, "SAME ELEMENT · LESS ENERGY", (CX, 900), 52, "wht", ag * A(t, b[9]))
    # penetration
    ap = A(t, b[10]) * F(t, d - 0.5)
    text(img, "PENETRATING POWER", (CX, 100), 60, "wht", ap, font="black")
    bars = [(720, 6, "PAPER", "wht"), (1060, 34, "ALUMINUM", "gry"), (1440, 90, "LEAD", "blu")]
    for x, w, lab, c in bars:
        rect(img, x, 220, x + w, 900, c, ap, 2, fill=0.25)
        text(img, lab, (x + w / 2, 950), 34, c, ap)
    for i, (sym, c, stop, kb) in enumerate([("α", "red", 720, 11), ("β", "grn", 1070, 12), ("γ", "pur", 1900, 13)]):
        y = 340 + i * 220
        ai = ap * A(t, b[kb] - 0.2)
        text(img, sym, (200, y), 90, c, ap, font="black")
        if ai > 0:
            reach = 260 + (stop - 260) * min(1, (t - b[kb] + 0.2) / 1.2)
            xs = np.linspace(260, reach, 260)
            amp = 0 if sym != "γ" else 18
            ys = y + amp * np.sin(xs / 14 - t * 10)
            fade = np.where(xs > 1440, 0.35, 1.0) if sym == "γ" else 1
            poly(img, np.stack([xs, ys], 1), c, ai, 3)
            if sym == "γ" and reach > 1530:
                xs2 = np.linspace(1530, reach, 80)
                poly(img, np.stack([xs2, y + amp * np.sin(xs2 / 14 - t * 10)], 1), (0.15, 0.1, 0.25), ai, 4)
            dot(img, (reach, y), 8, c, ai)


# ------------------------------------------------------------------ 12 half-life
_gr = np.random.default_rng(21)
GRID = [(330 + (i % 24) * 30, 270 + (i // 24) * 38, -math.log2(_gr.random())) for i in range(24 * 12)]


def tree(img, x, y, ang, L, depth, c, a):
    """Recursive fractal tree (module-level: a nested recursive closure would keep each frame alive)."""
    if depth == 0:
        return
    x2, y2 = x + L * math.cos(ang), y - L * math.sin(ang)
    line(img, (x, y), (x2, y2), c, a, max(1, depth))
    tree(img, x2, y2, ang + 0.42, L * 0.72, depth - 1, c, a)
    tree(img, x2, y2, ang - 0.38, L * 0.7, depth - 1, c, a)


def halflife(img, t, b, e, d):
    a = ph(t, b, 0, 2)
    nucleus(img, CX, 500, 10, 12, 24, a, t, seed=44, jit=1.5)
    text(img, "WHEN?", (CX, 150), 70, "yel", a, font="black")
    text(img, "?", (CX + 260, 420), 160, "yel", a * A(t, b[1]) * (0.6 + 0.4 * math.sin(t * 6)), font="black")
    text(img, "for one nucleus: completely random", (CX, 850), 46, "wht", a * A(t, b[1] + 0.8), font="semi")
    a2 = ph(t, b, 2, 5)
    HL = 2.4
    t0 = b[2] + 1.5
    el = max(0.0, t - t0)
    alive = 0
    for x, y, tau in GRID:
        dead = el > tau * HL
        alive += not dead
        if dead:
            dot(img, (x, y), 4, "mag", a2 * 0.25)
        else:
            dot(img, (x, y), 7, "cyan", a2)
    text(img, f"REMAINING: {alive}", (690, 790), 44, "cyan", a2)
    text(img, "BILLIONS → PREDICTABLE", (690, 150), 46, "yel", a2 * A(t, b[2] + 0.5))
    gx0, gy0, gx1, gy1 = 1130, 760, 1780, 260
    ag = a2 * A(t, b[3])
    line(img, (gx0, gy0), (gx1, gy0), "wht", ag, 2); line(img, (gx0, gy0), (gx0, gy1), "wht", ag, 2)
    text(img, "TIME", ((gx0 + gx1) / 2, gy0 + 40), 30, "wht", ag)
    span = 4.5 * HL
    if el > 0:
        ts = np.linspace(0, min(el, span), 120)
        poly(img, np.stack([gx0 + ts / span * (gx1 - gx0), gy0 - 0.5 ** (ts / HL) * (gy0 - gy1)], 1), "yel", a2, 4)
    for k, lab in enumerate(["1/2", "1/4", "1/8"], start=1):
        x = gx0 + k * HL / span * (gx1 - gx0); y = gy0 - 0.5 ** k * (gy0 - gy1)
        ak = a2 * A(t, b[4] + (e[4] - b[4]) * (k - 1) / 3)
        dashed(img, (x, gy0), (x, y), "gry", ak, 2)
        dot(img, (x, y), 7, "yel", ak)
        text(img, lab, (x + 14, y - 30), 36, "yel", ak, anchor="lm")
    text(img, "HALF-LIFE", (1450, 170), 60, "yel", a2 * A(t, b[3]), font="black")
    a3 = ph(t, b, 5, 8)
    lx0, lx1, ly = 160, 1760, 560
    def lx(sec): return lx0 + math.log10(sec) / 18.0 * (lx1 - lx0)
    line(img, (lx0, ly), (lx1, ly), "wht", a3, 3, P(t, b[5], 1.0))
    for sec, lab in [(1, "1 second"), (3600, "1 hour"), (3.15e7, "1 year"), (3.15e10, "1,000 years"), (3.15e13, "1 million yrs"), (3.15e16, "1 billion yrs")]:
        x = lx(sec)
        line(img, (x, ly - 12), (x, ly + 12), "wht", a3, 2)
        text(img, lab, (x, ly + 40), 26, "gry", a3, font="semi")
    text(img, "HALF-LIVES SPAN AN INCREDIBLE RANGE", (CX, 130), 52, "wht", a3 * A(t, b[5]))
    items = [(612, "FREE NEUTRON", "≈ 10 minutes", "cyan", b[6], -1), (1.42e17, "URANIUM-238", "4.5 billion years", "grn", b[6] + (e[6] - b[6]) * 0.45, -1),
             (1.81e11, "CARBON-14", "≈ 5,730 years", "yel", b[7], 1)]
    for sec, nm, v, c, ti, s in items:
        ai = a3 * A(t, ti)
        x = lx(sec)
        line(img, (x, ly), (x, ly + s * 150), c, ai, 3, P(t, ti, 0.5))
        dot(img, (x, ly), 10, c, ai)
        text(img, nm, (x, ly + s * 200), 40, c, ai)
        text(img, v, (x, ly + s * 250), 34, "wht", ai, font="semi")
    a4 = A(t, b[8]) * F(t, d - 0.5)
    alive_t = 1 - P(t, b[8] + (e[8] - b[8]) * 0.45, 1.0)
    tc = "grn" if alive_t > 0.5 else "gry"

    tree(img, 520, 920, math.pi / 2, 170, 7, tc, a4 * (0.5 + 0.5 * alive_t))
    if alive_t > 0:
        for k in range(10):
            u = ((t * 0.5 + k / 10) % 1)
            dot(img, (180 + u * 320, 300 + u * 220), 6, "yel", a4 * alive_t)
        text(img, "¹⁴C in", (200, 260), 36, "yel", a4 * alive_t)
    text(img, "ALIVE: takes in C-14" if alive_t > 0.5 else "DIES: the clock starts", (520, 120), 44, tc if alive_t > 0.5 else "red", a4)
    yrs = 50000 * P(t, b[9], e[9] - b[9])
    ad = a4 * A(t, b[9])
    rest = 0.5 ** (yrs / 5730)
    rect(img, 1180, 250, 1300, 850, "wht", ad, 2)
    rect(img, 1186, 850 - 594 * rest, 1294, 844, "yel", ad, 0, fill=0.8)
    text(img, f"C-14 LEFT: {rest * 100:4.1f}%", (1500, 450), 44, "yel", ad, anchor="lm" if False else "mm")
    text(img, f"{int(yrs):,} YEARS", (1500, 540), 52, "wht", ad, font="black")
    text(img, "RADIOCARBON DATING", (1500, 680), 46, "cyan", ad * A(t, b[9] + 4))


# ------------------------------------------------------------------ 13 fission
def chain_tree(img, t, t0, a, gens=5, x0=200, dx=330, controlled=False, seed=3, col_="org", runaway=False):
    rng = np.random.default_rng(seed)
    nodes = [[(x0, 560)]]
    edges = []
    for g in range(1, gens):
        prev = nodes[-1]; cur = []
        for p in prev:
            k = 1 if controlled else (3 if g == 1 else int(rng.integers(2, 4)))
            for j in range(k if not runaway else 3):
                if controlled:
                    y = 560
                else:
                    n_prev = len(prev)
                    span = 900 / max(1, n_prev)
                    y = p[1] + (j - (k - 1) / 2) * span / max(k, 1) * 1.0
                q = (x0 + g * dx, y)
                cur.append(q); edges.append((p, q, g))
        nodes.append(cur)
    gt = (t - t0) / 0.8
    for p, q, g in edges:
        pr = min(max(gt - (g - 1), 0), 1)
        arrow(img, (p[0] + 18, p[1]), (q[0] - 18, q[1]), "cyan", a * 0.8, 2, pr, 10)
    for g, layer in enumerate(nodes):
        ag = a * A(t, t0 + g * 0.8)
        for q in layer:
            circle(img, q, 16, col_, ag, 3, fill=0.3)
            if ag > 0 and gt > g:
                circle(img, q, 16 + 30 * min(1, (gt - g)), "yel", ag * max(0, 1 - (gt - g)), 2)
    return nodes


def fission(img, t, b, e, d):
    a0 = ph(t, b, 0, 1)
    text(img, "HEAVY NUCLEI", (CX, 470), 90, "org", a0, font="black")
    text(img, "the right side of the curve", (CX, 580), 44, "wht", a0, font="semi")
    a = ph(t, b, 1, 4)
    text(img, "1938", (220, 150), 90, "yel", a, font="black")
    text(img, "NUCLEAR FISSION", (CX, 110), 70, "org", a * A(t, b[2]), font="black")
    ncx, ncy = 1050, 560
    tn = P(t, b[1] + 1.5, 2.5)
    absorbed = t > b[1] + 4.0
    if not absorbed:
        nx = 120 + (ncx - 100 - 120) * tn
        circle(img, (nx, ncy), 16, "cyan", a * A(t, b[1] + 1.2), 3, fill=0.3)
        text(img, "slow neutron", (nx, ncy - 50), 30, "cyan", a * A(t, b[1] + 1.2), font="semi")
    s = P(t, b[3], (e[3] - b[3]) * 0.45)
    sp = P(t, b[3] + (e[3] - b[3]) * 0.45, 2.0)
    pts, order = pack(235, 9)
    rn = 6.2
    base = pts * rn * 1.85
    sx = 1 + 0.55 * s
    pinch = 1 - 0.45 * s * np.exp(-(base[:, 0] / 60) ** 2)
    pos = np.stack([base[:, 0] * sx, base[:, 1] * pinch], 1)
    side = np.where(base[:, 0] < 0, -1, 1)
    pos[:, 0] += side * 360 * sp
    pos[:, 1] += side * -60 * sp
    offs = pos - base
    nucleus(img, ncx, ncy, 92, 143, rn, a, t, seed=9, jit=0.8 + 2.5 * s * (1 - sp), offsets=offs, plus=False)
    text(img, "U-235", (ncx, ncy + 150), 40, "wht", a * (1 - sp))
    if sp > 0:
        fl = max(0, 1 - sp * 3)
        circle(img, (ncx, ncy), 120 + 500 * sp, "yel", a * fl, 6)
        text(img, "BARIUM-141", (ncx - 360 * sp - 40, ncy + 130), 36, "wht", a * sp)
        text(img, "KRYPTON-92", (ncx + 360 * sp + 40, ncy - 190), 36, "wht", a * sp)
        for k, ang in enumerate([-1.2, 0.4, 2.2]):
            L = 120 + 600 * sp
            q = (ncx + L * math.cos(ang), ncy + L * math.sin(ang))
            circle(img, q, 12, "cyan", a * sp, 3, fill=0.3)
        text(img, "+ 2-3 neutrons", (ncx + 250, ncy + 330), 34, "cyan", a * A(t, b[3] + (e[3] - b[3]) * 0.6), font="semi")
    a2 = ph(t, b, 4, 6)
    text(img, "≈ 200 MeV", (CX, 330), 150, "yel", a2, font="black")
    text(img, "per split  ·  missing mass → energy", (CX, 460), 42, "wht", a2 * A(t, b[4] + 1.0), font="semi")
    ab = a2 * A(t, b[5])
    rect(img, 300, 640, 306, 700, "grn", ab, 2, fill=0.8)
    text(img, "CHEMICAL REACTION  (a few eV)", (330, 670), 34, "grn", ab, anchor="lm")
    rect(img, 300, 760, 300 + 1350 * P(t, b[5] + 0.5, 1.5), 820, "org", ab, 2, fill=0.8)
    text(img, "ONE FISSION  (200,000,000 eV)", (330, 870), 34, "org", ab, anchor="lm")
    text(img, "TENS OF MILLIONS × MORE", (CX, 980), 50, "yel", ab * A(t, b[5] + 2.0))
    a3 = ph(t, b, 6, 8)
    chain_tree(img, t, b[6] + 0.5, a3)
    text(img, "CHAIN REACTION", (CX, 100), 70, "org", a3 * A(t, b[7]), font="black")
    a4 = ph(t, b, 8, 9)
    text(img, "NUCLEAR REACTOR: CONTROLLED", (CX, 100), 56, "grn", a4, font="black")
    for k in range(5):
        x = 360 + k * 330
        rect(img, x - 12, 200, x + 12, 470, "gry", a4 * A(t, b[8] + 1.5), 2, fill=0.4)
    text(img, "control rods absorb extra neutrons", (CX, 180 + 0), 0 or 34, "gry", 0)
    chain_tree(img, t, b[8] + 0.6, a4, gens=5, x0=200, dx=380, controlled=True, col_="grn")
    for k in range(4):
        x = 200 + k * 380
        if t > b[8] + 0.6 + k * 0.8:
            arrow(img, (x + 20, 545), (x + 170, 470), "cyan", a4 * 0.6, 2, 1, 10)
    text(img, "each fission → exactly one more", (CX, 780), 44, "wht", a4 * A(t, b[8] + 2.5), font="semi")
    text(img, "control rods absorb the extras", (CX, 850), 38, "gry", a4 * A(t, b[8] + 3.5), font="semi")
    a5 = ph(t, b, 9, 11)
    tc = (760, 560)
    circle(img, tc, 170, "cyan", a5, 3)
    for k in range(6):
        r = k * TAU / 6 + t * 3
        line(img, tc, (tc[0] + 160 * math.cos(r), tc[1] + 160 * math.sin(r)), "cyan", a5, 3)
    for k in range(4):
        xs = np.linspace(300, 560, 50)
        poly(img, np.stack([xs, 470 + k * 60 + 12 * np.sin(xs / 20 - t * 6 + k)], 1), "wht", a5 * 0.6, 2)
    text(img, "STEAM", (420, 400), 36, "wht", a5)
    bolt = [(1150, 380), (1260, 380), (1210, 520), (1300, 520), (1120, 760), (1180, 580), (1100, 580)]
    poly(img, bolt, "yel", a5 * A(t, b[9] + 2.0), 4, closed=True)
    text(img, "ELECTRICITY", (1450, 570), 56, "yel", a5 * A(t, b[9] + 2.0))
    text(img, "HEAT → STEAM → TURBINE", (CX, 110), 56, "wht", a5)
    a6 = ph(t, b, 10, 11)
    rect(img, 1310, 800, 1350, 860, "grn", a6, 3, fill=0.5)
    text(img, "1 PELLET  =  ~1 TONNE OF COAL", (CX, 960), 50, "yel", a6)
    for k in range(40):
        row = int((math.sqrt(8 * k + 1) - 1) / 2); i = k - row * (row + 1) // 2
        dot(img, (1560 - row * 14 + i * 28, 760 + row * 20), 10, "gry", a6 * 0.9)
    a7 = A(t, b[11]) * F(t, d - 0.5)
    chain_tree(img, t, b[11] + 0.2, a7 * (1 - 0.0), gens=5, x0=250, dx=330, col_="red", seed=5, runaway=True)
    gl = P(t, b[11] + 3.5, 0.6) * F(t, b[12], 1.0)
    circle(img, (CX + 300, 560), 600 * gl, "red", a7 * gl, 10)
    text(img, "UNCONTROLLED", (CX, 100), 70, "red", a7, font="black")
    text(img, "SAME PHYSICS · DIFFERENT PURPOSE", (CX, 990), 52, "wht", a7 * A(t, b[12]))


# ------------------------------------------------------------------ 14 fusion
_pl = np.random.default_rng(31)
PLASMA = _pl.random((160, 5))


def fusion(img, t, b, e, d):
    a = ph(t, b, 0, 3)
    text(img, "NUCLEAR FUSION", (CX, 110), 74, "grn", a, font="black")
    mv = P(t, b[2], (e[2] - b[2]) * 0.45)
    hit = t > b[2] + (e[2] - b[2]) * 0.45
    if not hit:
        nucleus(img, 300 + (CX - 60 - 300) * mv, 540, 1, 1, 26, a * A(t, b[1]), t, seed=1)
        nucleus(img, 1620 - (1620 - CX - 70) * mv, 540, 1, 2, 26, a * A(t, b[1]), t, seed=3)
        text(img, "DEUTERIUM", (300 + (CX - 60 - 300) * mv, 680), 34, "wht", a * A(t, b[1]))
        text(img, "TRITIUM", (1620 - (1620 - CX - 70) * mv, 680), 34, "wht", a * A(t, b[1]))
    else:
        dt = t - (b[2] + (e[2] - b[2]) * 0.45)
        circle(img, (CX, 540), 80 + 700 * dt, "yel", a * max(0, 1 - dt * 1.2), 6)
        nucleus(img, CX - 120 * min(dt, 1), 540, 2, 2, 26, a, t, seed=2, jit=0.6)
        text(img, "HELIUM-4", (CX - 120 * min(dt, 1), 680), 36, "wht", a)
        q = (CX + 80 + 700 * min(dt, 1.2), 540 - 300 * min(dt, 1.2))
        circle(img, q, 26, "cyan", a, 3, fill=0.3)
        text(img, "neutron", (q[0], q[1] + 55), 30, "cyan", a, font="semi")
        text(img, "+ 17.6 MeV", (CX, 860), 74, "yel", a * A(t, b[2] + (e[2] - b[2]) * 0.6), font="black")
    a2 = ph(t, b, 3, 4)
    text(img, "ENERGY PER KILOGRAM OF FUEL", (CX, 300), 52, "wht", a2)
    rect(img, 300, 450, 300 + 330 * P(t, b[3] + 0.3, 1), 520, "org", a2, 2, fill=0.8)
    text(img, "FISSION", (290, 485), 40, "org", a2, anchor="rm")
    rect(img, 300, 600, 300 + 1300 * P(t, b[3] + 0.8, 1.5), 670, "grn", a2, 2, fill=0.8)
    text(img, "FUSION", (290, 635), 40, "grn", a2, anchor="rm")
    text(img, "≈ 4×", (1680, 635), 50, "grn", a2 * A(t, b[3] + 2.0), font="black")
    a3 = ph(t, b, 4, 6)
    u = (t - b[4]) % 2.5 / 2.5
    gap = 120 + 500 * abs(1 - 2 * u)
    for s in (-1, 1):
        x = CX + s * gap / 2
        circle(img, (x, 450), 60, "mag", a3, 4, fill=0.25)
        line(img, (x - 22, 450), (x + 22, 450), "wht", a3, 4); line(img, (x, 428), (x, 472), "wht", a3, 4)
    if gap < 300:
        for s in (-1, 1):
            arrow(img, (CX + s * (gap / 2 + 70), 450), (CX + s * (gap / 2 + 170), 450), "red", a3, 4)
    text(img, "BOTH POSITIVE → THEY REPEL", (CX, 640), 50, "red", a3)
    at = a3 * A(t, b[5])
    rect(img, 1700, 250, 1760, 750, "wht", at, 3)
    circle(img, (1730, 800), 55, "wht", at, 3, fill=0.0)
    dot(img, (1730, 800), 44, "red", at * 0.9)
    lvl = P(t, b[5] + 0.5, 2.5)
    rect(img, 1712, 750 - 490 * lvl, 1748, 750, "red", at, 0, fill=0.9)
    text(img, "MILLIONS OF °C", (1500, 780 + 0), 44, "red", at * A(t, b[5] + 2), anchor="rm")
    text(img, "need huge speed to get close", (CX, 960), 40, "wht", at, font="semi")
    a4 = ph(t, b, 6, 7)
    text(img, "PLASMA", (CX, 110), 80, "mag", a4, font="black")
    for i, (x0, y0, vx, vy, k) in enumerate(PLASMA):
        x = 260 + ((x0 * 1400 + (vx - 0.5) * 900 * t) % 1400)
        y = 220 + ((y0 * 700 + (vy - 0.5) * 900 * t) % 700)
        if k < 0.5:
            circle(img, (x, y), 10, "mag", a4, 2, fill=0.4)
        else:
            dot(img, (x, y), 4, "grn", a4)
    text(img, "nuclei + free electrons", (CX, 1000), 40, "wht", a4, font="semi")
    a5 = ph(t, b, 7, 10)
    sc = (CX, 560)
    for k in range(48):
        r = k * TAU / 48
        L = 320 + 50 * (0.5 + 0.5 * math.sin(t * 3 + k * 1.7)) + 30 * math.sin(t * 7 + k)
        line(img, (sc[0] + 300 * math.cos(r), sc[1] + 300 * math.sin(r)), (sc[0] + L * math.cos(r), sc[1] + L * math.sin(r)), "org", a5 * 0.8, 3)
    circle(img, sc, 300, "org", a5, 5, fill=0.15)
    circle(img, sc, 110, "yel", a5 * A(t, b[8]), 4, fill=0.35)
    text(img, "THE SUN", (CX, 110), 74, "org", a5, font="black")
    text(img, "CORE ≈ 15,000,000 °C", (CX, 560), 40, "wht", a5 * A(t, b[8]))
    text(img, "600 million tonnes of hydrogen → helium, every second", (CX, 950), 40, "yel", a5 * A(t, b[8] + 2.5), font="semi")
    text(img, "4 million tonnes of mass → light, every second", (CX, 1010), 40, "org", a5 * A(t, b[9]), font="semi")
    a6 = ph(t, b, 10, 11)
    text(img, "QUANTUM TUNNELING", (CX, 110), 70, "pur", a6, font="black")
    xs = np.linspace(200, 1720, 400)
    bar = 800 - 420 * np.exp(-((xs - CX) / 120) ** 2)
    poly(img, np.stack([xs, bar], 1), "red", a6, 4)
    text(img, "electric barrier", (CX, 330), 36, "red", a6, font="semi")
    ph_ = ((t - b[10]) % 4.0) / 4.0
    px = 260 + 1400 * ph_
    env = np.exp(-((xs - px) / 70) ** 2)
    amp = np.where(xs > CX + 120, 0.35, 1.0)
    poly(img, np.stack([xs, 700 - 50 * env * amp * np.sin(xs / 12 - t * 10)], 1), "cyan", a6, 3)
    text(img, "nuclei sometimes slip through", (CX, 900), 44, "cyan", a6, font="semi")
    a7 = A(t, b[11]) * F(t, d - 0.5)
    text(img, "FUSION REACTORS", (CX, 110), 70, "grn", a7, font="black")
    tk = (CX, 540)
    ellipse(img, tk, (560, 230), 0, "wht", a7, 3)
    ellipse(img, tk, (270, 95), 0, "wht", a7, 3)
    pl = 0.7 + 0.3 * math.sin(t * 9)
    ellipse(img, tk, (415, 160), 0, "mag", a7 * pl, 6)
    ellipse(img, tk, (415, 160), 0, "yel", a7 * pl * 0.5, 2)
    for k in range(14):
        r = k * TAU / 14
        cx_, cy_ = tk[0] + 415 * math.cos(r), tk[1] + 160 * math.sin(r)
        ellipse(img, (cx_, cy_), (22, 95 * (0.6 + 0.4 * abs(math.sin(r)))), 0, "cyan", a7 * 0.7, 3)
    text(img, "magnetic fields hold plasma hotter than the Sun's core", (CX, 880), 40, "wht", a7 * A(t, b[11] + 1.5), font="semi")
    aw = a7 * A(t, b[12])
    drop = [(1580 + 60 * math.sin(s) * (1 - math.cos(s)) * 0.9, 760 - 80 * math.cos(s) - 10) for s in np.linspace(0, TAU, 60)]
    poly(img, drop, "cyan", aw, 4)
    text(img, "fuel from water", (1580, 920), 40, "cyan", aw, font="semi")


# ------------------------------------------------------------------ 15 stardust
_sd = np.random.default_rng(51)
DEBRIS = _sd.random((260, 3))


def stardust(img, t, b, e, d):
    a = ph(t, b, 0, 4)
    layers = [(400, "H", "yel"), (320, "He", "org"), (245, "C", "red"), (180, "O / Ne", "mag"), (115, "Si", "pur"), (55, "Fe", "gry")]
    col_ = P(t, b[3] + 0.5, 1.0)
    sc = (820, 560)
    for k, (r, lab, c) in enumerate(layers):
        ti = b[0] + 0.3 if k < 2 else b[1] + (e[1] - b[1]) * (k - 2) / 4
        ak = a * A(t, ti)
        rr = r * (1 - 0.8 * col_)
        circle(img, sc, rr, c, ak, 4, fill=0.12)
        text(img, lab, (sc[0] + rr + 40 if k < 1 else sc[0] + 480, sc[1] - 400 + k * 80 if k else sc[1] - 420), 40, c, ak * (1 - col_), anchor="lm")
        if k:
            line(img, (sc[0] + rr * 0.7, sc[1] - rr * 0.7), (sc[0] + 470, sc[1] - 400 + k * 80), c, ak * 0.4 * (1 - col_), 1)
    if t > b[2]:
        circle(img, sc, 55 + 10 * math.sin(t * 10), "red", a * A(t, b[2]) * (1 - col_), 4)
        text(img, "IRON: NO MORE ENERGY FROM FUSION", (CX, 100), 52, "red", a * A(t, b[2]) * (1 - col_))
    a2 = A(t, b[3]) * F(t, b[5], 0.8)
    ex = max(0.0, t - (b[3] + 1.6))
    if ex > 0:
        circle(img, (CX, 540), 40 + 900 * ex, "wht", a2 * max(0, 1 - ex * 0.8), 8)
        for k, (u, v, w) in enumerate(DEBRIS):
            r = u * TAU
            L = (200 + 900 * v) * min(ex, 3) * 0.6
            c = ["yel", "org", "mag", "cyan", "pur"][k % 5]
            dot(img, (CX + L * math.cos(r), 540 + L * math.sin(r)), 3 + 3 * w, c, a2 * 0.9)
        text(img, "SUPERNOVA", (CX, 110), 80, "wht", a2, font="black")
    a3 = A(t, b[4]) * F(t, b[5], 0.8)
    for k, sym in enumerate(["Au", "Ag", "U", "Pt", "Au", "U"]):
        r = k * TAU / 6 + 0.3
        L = 250 + 150 * P(t, b[4], 4)
        text(img, sym, (CX + L * math.cos(r), 540 + L * math.sin(r)), 60, "yel", a3, font="black")
    text(img, "+ neutron star collisions", (1600, 950), 36, "cyan", a3 * A(t, b[4] + 2.5), font="semi")
    q = 1 - P(t, b[4] + 2.5, 4.0)
    for s in (0, math.pi):
        u = t * (2 + 6 * (1 - q)) + s
        dot(img, (1600 + 80 * q * math.cos(u), 880 + 30 * q * math.sin(u)), 10, "cyan", a3 * A(t, b[4] + 2.5))
    a4 = A(t, b[5]) * F(t, b[6], 0.8)
    circle(img, (CX, 540), 70, "yel", a4, 4, fill=0.4)
    ellipse(img, (CX, 540), (380, 130), -10, "wht", a4 * 0.5, 2)
    u = t * 0.8
    dot(img, (CX + 380 * math.cos(u) * math.cos(-0.17) - 130 * math.sin(u) * math.sin(-0.17),
              540 + 380 * math.cos(u) * math.sin(-0.17) + 130 * math.sin(u) * math.cos(-0.17)), 16, "cyan", a4)
    text(img, "NEW STARS · NEW PLANETS · US", (CX, 960), 50, "wht", a4)
    a5 = A(t, b[6]) * F(t, d - 0.5)
    hx, hy = CX, 470
    circle(img, (hx, hy - 210), 60, "cyan", a5, 4)
    poly(img, [(hx, hy - 150), (hx, hy + 120)], "cyan", a5, 4)
    poly(img, [(hx - 150, hy - 20), (hx, hy - 90), (hx + 150, hy - 20)], "cyan", a5, 4)
    poly(img, [(hx - 100, hy + 330), (hx, hy + 120), (hx + 100, hy + 330)], "cyan", a5, 4)
    for k, (sym, c) in enumerate([("C", "wht"), ("O", "cyan"), ("Fe", "red"), ("C", "wht"), ("O", "cyan"), ("N", "grn")]):
        r = k * TAU / 6 + t * 0.25
        L = 330 - 60 * P(t, b[6], 6)
        text(img, sym, (hx + L * math.cos(r), hy + 40 + L * 0.8 * math.sin(r)), 56, c, a5 * A(t, b[6] + k * 0.5), font="black")
    text(img, "YOU ARE MADE OF STARDUST", (CX, 1000), 56, "yel", a5 * A(t, b[6] + 3.0), font="black")


# ------------------------------------------------------------------ 16 recap
RECAP = [("Tiny, dense nucleus: protons + neutrons", "mag"),
         ("Protons → element · neutrons → isotope", "cyan"),
         ("Strong force vs. electric repulsion", "yel"),
         ("Binding energy: iron & nickel at the top", "org"),
         ("Decay: alpha, beta, gamma · half-lives", "grn"),
         ("Fission splits heavy · fusion joins light", "red")]


def recap(img, t, b, e, d):
    a = F(t, b[8] - 0.3) if len(b) > 8 else 1.0
    text(img, "RECAP", (180, 110), 70, "yel", a * A(t, b[0]), anchor="lm", font="black")
    for k, (s, c) in enumerate(RECAP):
        ak = a * A(t, b[k + 1])
        y = 240 + k * 105
        circle(img, (205, y), 16, c, ak, 3, fill=0.4)
        text(img, s, (250, y), 44, "wht", ak, anchor="lm", font="semi")
    ac = a * A(t, b[7])
    if ac > 0:
        x0, y0, x1, y1 = 1230, 900, 1820, 470
        line(img, (x0, y0), (x1, y0), "wht", ac, 2); line(img, (x0, y0), (x0, y1), "wht", ac, 2)
        pts = np.array([(x0 + A_ / 240 * (x1 - x0), y0 - be / 9.5 * (y0 - y1)) for A_, be in BEC])
        poly(img, pts, "yel", ac, 4, P(t, b[7], 2.0))
        text(img, "one curve explains it all", ((x0 + x1) / 2, y1 - 40), 34, "yel", ac, font="semi")
    a2 = A(t, b[8]) * F(t, d - 0.6)
    nucleus(img, CX, 380, 6, 6, 22, a2, t, jit=0.8)
    for k in range(3):
        ellipse(img, (CX, 380), (260, 80), 60 * k, "cyan", a2 * 0.7, 2)
    text(img, "THANKS FOR WATCHING", (CX, 640), 70, "wht", a2, font="black")
    fl = 0.85 + 0.15 * math.sin(t * 13) * (math.sin(t * 2.1) > 0.6)
    rect(img, CX - 230, 730, CX + 230, 840, "red", a2 * fl, 5, fill=0.25)
    text(img, "SUBSCRIBE", (CX, 785), 64, "red", a2 * fl, font="black")


SCENES = dict(intro=intro, rutherford=rutherford, scale=scale, nucleons=nucleons, isotopes=isotopes, strong=strong,
              quarks=quarks, binding=binding, curve=curve, stability=stability, decay=decay, halflife=halflife,
              fission=fission, fusion=fusion, stardust=stardust, recap=recap)
