"""Procedural textures and the black-hole ray tracer (results cached to .npz)."""
import os, time
import numpy as np
import cv2

f32 = np.float32


def fbm(h, w, bx=4, by=4, octaves=6, persistence=0.55, seed=0, wrap_x=False):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), f32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gx, gy = max(2, int(bx * 2 ** o)), max(2, int(by * 2 ** o))
        if gx > w or gy > h:
            break
        g = rng.random((gy, gx)).astype(f32)
        if wrap_x:
            big = cv2.resize(np.tile(g, (1, 3)), (3 * w, h), interpolation=cv2.INTER_CUBIC)
            layer = big[:, w:2 * w]
        else:
            layer = cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        out += amp * layer
        tot += amp
        amp *= persistence
    out /= tot
    out -= out.min(); out /= out.max()
    return out


def kelvin_rgb(k):
    """Approximate blackbody colour (vectorised), normalised so max channel = 1."""
    t = np.clip(k, 1000, 40000) / 100.0
    r = np.where(t <= 66, 255.0, 329.698727446 * np.power(np.maximum(t - 60, 1e-3), -0.1332047592))
    g = np.where(t <= 66, 99.4708025861 * np.log(t) - 161.1195681661,
                 288.1221695283 * np.power(np.maximum(t - 60, 1e-3), -0.0755148492))
    b = np.where(t >= 66, 255.0, np.where(t <= 19, 0.0, 138.5177312231 * np.log(np.maximum(t - 10, 1e-3)) - 305.0447927307))
    c = np.clip(np.stack([r, g, b], -1), 0, 255) / 255.0
    return (c / c.max(-1, keepdims=True)).astype(f32)


# ---------------------------------------------------------------- star sky
def make_starmap(w=4096, h=2048, seed=3):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), f32)
    n = 30000
    lon = rng.random(n) * w
    lat = (0.5 - np.arcsin(rng.uniform(-1, 1, n)) / np.pi) * h
    b = rng.pareto(2.2, n).astype(f32) * 0.12 + 0.02
    col = kelvin_rgb(rng.choice([3200, 4500, 5800, 7000, 9500, 15000], n))
    xi, yi = np.clip(lon.astype(int), 0, w - 1), np.clip(lat.astype(int), 0, h - 1)
    np.add.at(img, (yi, xi), col * np.minimum(b, 6)[:, None])
    img = cv2.GaussianBlur(img, (0, 0), 0.7) * 2.2
    # milky way band along a tilted great circle
    yy, xx = np.mgrid[0:h, 0:w].astype(f32)
    lo = xx / w * 2 * np.pi; la = (0.5 - yy / h) * np.pi
    d = np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], -1)
    nrm = np.array([0.35, 0.86, 0.37], f32); nrm /= np.linalg.norm(nrm)
    gl = d @ nrm
    neb = fbm(h, w, 6, 3, 8, 0.6, seed=11, wrap_x=True)
    dust = fbm(h, w, 12, 6, 7, 0.6, seed=12, wrap_x=True)
    band = np.exp(-(gl / 0.16) ** 2) * (0.4 + neb) * np.clip(1.4 - 1.6 * dust, 0, 1)
    img += band[..., None] * np.array([0.10, 0.075, 0.09], f32)
    return img


def make_flatsky(w, h, seed=5, nebula=True):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), f32)
    n = int(w * h / 260)
    x, y = rng.random(n) * w, rng.random(n) * h
    b = rng.pareto(2.0, n).astype(f32) * 0.10 + 0.015
    col = kelvin_rgb(rng.choice([3300, 4800, 6000, 8000, 12000], n))
    np.add.at(img, (y.astype(int), x.astype(int)), col * np.minimum(b, 8)[:, None])
    img = cv2.GaussianBlur(img, (0, 0), 0.8) * 2.5
    if nebula:
        a = fbm(h, w, 3, 5, 8, 0.58, seed=seed + 1)
        c = fbm(h, w, 2, 3, 7, 0.6, seed=seed + 2)
        dust = fbm(h, w, 5, 9, 7, 0.6, seed=seed + 3)
        dens = np.clip(a - 0.42, 0, 1) ** 1.6 * 2.2 * np.clip(1.3 - dust * 1.2, 0, 1)
        purple = np.array([0.30, 0.08, 0.42], f32); teal = np.array([0.03, 0.22, 0.38], f32)
        pink = np.array([0.45, 0.10, 0.20], f32)
        col = purple * (1 - c[..., None]) + teal * c[..., None]
        col = col * 0.7 + pink * (np.clip(a - 0.7, 0, 1) * 2)[..., None]
        img += dens[..., None] * col * 0.55
    return img


# ---------------------------------------------------------------- planets
def make_earth(w=2048, h=1024):
    elev = fbm(h, w, 3, 2, 8, 0.55, seed=21, wrap_x=True)
    moist = fbm(h, w, 4, 2, 6, 0.6, seed=22, wrap_x=True)
    sea = np.quantile(elev, 0.67)
    land = elev > sea
    lat = (0.5 - (np.arange(h) + 0.5) / h)[:, None] * 180 + np.zeros((1, w))
    deep, shallow = np.array([0.004, 0.018, 0.06], f32), np.array([0.02, 0.09, 0.17], f32)
    k = np.clip((elev - (sea - 0.12)) / 0.12, 0, 1)[..., None]
    col = deep * (1 - k) + shallow * k
    green, desert, mount = np.array([0.05, 0.11, 0.03], f32), np.array([0.30, 0.22, 0.11], f32), np.array([0.22, 0.2, 0.17], f32)
    dry = np.clip((moist - 0.5) * 2.5 + 0.45 * np.exp(-((np.abs(lat) - 24) / 11) ** 2), 0, 1)[..., None]
    lc = green * (1 - dry) + desert * dry
    hi = np.clip((elev - sea - 0.15) * 5, 0, 1)[..., None]
    lc = lc * (1 - hi) + mount * hi
    col = np.where(land[..., None], lc, col)
    ice = (np.abs(lat) + (moist - 0.5) * 20) > 68
    col = np.where(ice[..., None], np.array([0.75, 0.8, 0.86], f32), col)
    clouds = fbm(h, w, 6, 3, 8, 0.58, seed=23, wrap_x=True)
    swirl = fbm(h, w, 12, 6, 5, 0.6, seed=24, wrap_x=True)
    clouds = np.clip((clouds * 0.75 + swirl * 0.25 - 0.48) * 3.2, 0, 1) ** 1.3
    cityn = fbm(h, w, 40, 20, 4, 0.7, seed=25, wrap_x=True)
    rng = np.random.default_rng(26)
    lights = land & ~ice & (cityn > 0.58) & (rng.random((h, w)) > 0.55)
    lights = cv2.GaussianBlur(lights.astype(f32), (0, 0), 0.8)
    return col.astype(f32), clouds.astype(f32), lights.astype(f32), land.astype(f32)


def make_saturn(w=1024, h=512):
    rng = np.random.default_rng(31)
    prof = cv2.resize(rng.random((1, 60)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    prof2 = cv2.resize(rng.random((1, 200)).astype(f32), (h, 1), interpolation=cv2.INTER_CUBIC)[0]
    wob = fbm(h, w, 8, 3, 5, 0.5, seed=32, wrap_x=True)
    yy = (np.arange(h)[:, None] + (wob - 0.5) * 10).astype(int).clip(0, h - 1)
    p = (prof[yy] * 0.7 + prof2[yy] * 0.3)[..., None]
    a, b, c = np.array([0.80, 0.66, 0.44], f32), np.array([0.52, 0.40, 0.26], f32), np.array([0.88, 0.80, 0.62], f32)
    col = a * (1 - p) + b * p
    lat = np.abs(0.5 - (np.arange(h) + 0.5) / h)[:, None, None] * 2
    col = col * (1 - np.clip(lat - 0.75, 0, 1) * 2) + np.array([0.35, 0.40, 0.45], f32) * np.clip(lat - 0.75, 0, 1) * 2
    col = col * 0.85 + c * 0.15 * (prof2[yy][..., None] > 0.6)
    # ring radial profile 1.24R..2.30R
    n = 2048
    r = np.linspace(1.24, 2.30, n)
    fine = cv2.resize(rng.random((1, 400)).astype(f32), (n, 1), interpolation=cv2.INTER_LINEAR)[0]
    op = np.where(r < 1.53, 0.12, np.where(r < 1.95, 0.85, np.where(r < 2.03, 0.04, 0.6)))
    op = op * (0.55 + 0.45 * fine)
    op[(r > 2.205) & (r < 2.215)] = 0.02
    op *= np.clip((2.30 - r) / 0.03, 0, 1)
    rc = np.where((r < 1.53)[:, None], [0.45, 0.40, 0.36], np.where((r < 1.95)[:, None], [0.92, 0.82, 0.64], [0.75, 0.68, 0.56]))
    return col.astype(f32), op.astype(f32), rc.astype(f32)


def make_disk_tex(w=2048, h=512):
    a = fbm(h, w, 5, 18, 7, 0.6, seed=41, wrap_x=True)
    b = fbm(h, w, 14, 60, 5, 0.6, seed=42, wrap_x=True)
    rng = np.random.default_rng(43)
    stri = cv2.resize(rng.random((240, 1)).astype(f32), (1, h), interpolation=cv2.INTER_CUBIC)[:, 0]
    t = 0.55 * a + 0.25 * b + 0.2 * stri[:, None]
    t = np.clip((t - t.mean()) * 2.4 + 0.5, 0, 1)
    return t.astype(f32)


# ---------------------------------------------------------------- black hole
def trace_bh(D, elev_deg, hfov_deg, w, h, rin=3.0, rout=14.0, max_steps=900):
    """Schwarzschild geodesics (rs = 1) via the h^2 acceleration trick. Returns hit maps."""
    t0 = time.time()
    e = np.radians(elev_deg)
    cam = np.array([0.0, D * np.sin(e), -D * np.cos(e)])
    f = -cam / np.linalg.norm(cam)
    right = np.cross([0.0, 1.0, 0.0], f); right /= np.linalg.norm(right)
    up = np.cross(f, right)
    th = np.tan(np.radians(hfov_deg) / 2); tv = th * h / w
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    u = ((jj + 0.5) / w * 2 - 1).ravel() * th
    v = (1 - (ii + 0.5) / h * 2).ravel() * tv
    d = f[None] + u[:, None] * right[None] + v[:, None] * up[None]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    N = w * h
    hr = np.zeros((3, N), f32); hp = np.zeros((3, N), f32); hg = np.zeros((3, N), f32)
    nh = np.zeros(N, np.int8)
    esc = np.zeros((N, 3), f32); cap = np.zeros(N, bool)
    idx = np.arange(N)
    p = np.repeat(cam[None], N, 0); vv = d.copy()
    h2 = np.sum(np.cross(p, vv) ** 2, 1)

    def acc(p, h2):
        r2 = np.einsum("ij,ij->i", p, p)
        return (-1.5 * h2 / r2 ** 2.5)[:, None] * p

    a = acc(p, h2)
    for step in range(max_steps):
        r = np.sqrt(np.einsum("ij,ij->i", p, p))
        dt = np.clip(0.04 * r * np.clip((r - 1.0) / 1.0, 0.25, 1.0), 0.004, 2.5)[:, None]
        pn = p + vv * dt + 0.5 * a * dt * dt
        an = acc(pn, h2)
        vv = vv + 0.5 * (a + an) * dt
        c = np.nonzero(p[:, 1] * pn[:, 1] < 0)[0]
        if len(c):
            fr = (p[c, 1] / (p[c, 1] - pn[c, 1]))[:, None]
            P = p[c] + (pn[c] - p[c]) * fr
            rc = np.linalg.norm(P, axis=1)
            gi = idx[c]
            ok = (rc >= rin) & (rc <= rout) & (nh[gi] < 3)
            if ok.any():
                gi, P, rc, vh = gi[ok], P[ok], rc[ok], vv[c][ok]
                vh = vh / np.linalg.norm(vh, axis=1, keepdims=True)
                k = nh[gi]
                tang = np.stack([P[:, 2], np.zeros(len(P)), -P[:, 0]], 1) / np.hypot(P[:, 0], P[:, 2])[:, None]
                beta = np.minimum(np.sqrt(0.5 / (rc - 1.0)), 0.75)
                cos_t = np.einsum("ij,ij->i", tang, -vh)
                g = np.sqrt(1 - beta ** 2) / (1 - beta * cos_t) * np.sqrt(1 - 1 / rc)
                hr[k, gi] = rc; hp[k, gi] = np.arctan2(P[:, 2], P[:, 0]); hg[k, gi] = g
                nh[gi] += 1
        p, a = pn, an
        rn = np.sqrt(np.einsum("ij,ij->i", p, p))
        is_cap = rn < 1.01
        is_esc = (rn > 70) & (np.einsum("ij,ij->i", p, vv) > 0)
        done = is_cap | is_esc
        if done.any():
            cap[idx[is_cap]] = True
            ve = vv[is_esc]; esc[idx[is_esc]] = ve / np.linalg.norm(ve, axis=1, keepdims=True)
            keep = ~done
            idx, p, vv, a, h2 = idx[keep], p[keep], vv[keep], a[keep], h2[keep]
        if len(idx) == 0:
            break
    if len(idx):
        esc[idx] = vv / np.linalg.norm(vv, axis=1, keepdims=True)
    print(f"  traced D={D} in {time.time() - t0:.1f}s, {step} steps, {len(idx)} unfinished")
    return dict(hr=hr.reshape(3, h, w), hp=hp.reshape(3, h, w), hg=hg.reshape(3, h, w),
                cap=cap.reshape(h, w), esc=esc.reshape(h, w, 3))


def lensed_bg(m, starmap):
    e = m["esc"]
    lon = (np.arctan2(e[..., 0], e[..., 2]) / (2 * np.pi)) % 1.0 * starmap.shape[1]
    lat = (0.5 - np.arcsin(np.clip(e[..., 1], -1, 1)) / np.pi) * starmap.shape[0]
    bg = cv2.remap(starmap, lon.astype(f32), lat.astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    bg[m["cap"]] = 0
    return bg


BH_CONFIGS = {  # name: (distance, elevation deg, horizontal fov deg)
    "far": (26.0, 5.5, 46.0),
    "near": (12.0, 8.0, 62.0),
    "dive": (6.5, 11.0, 80.0),
}


def build_all(cache_dir, W, H):
    os.makedirs(cache_dir, exist_ok=True)
    path = f"{cache_dir}/assets.npz"
    if os.path.exists(path):
        return dict(np.load(path))
    A = {}
    print("textures..."); t0 = time.time()
    starmap = make_starmap()
    A["sky"] = make_flatsky(int(W * 1.35), int(H * 1.35))
    A["earth_col"], A["earth_cloud"], A["earth_lights"], A["earth_land"] = make_earth()
    A["sat_col"], A["ring_op"], A["ring_col"] = make_saturn()
    A["disk"] = make_disk_tex()
    print(f"  {time.time() - t0:.1f}s")
    for name, (D, el, fov) in BH_CONFIGS.items():
        m = trace_bh(D, el, fov, W, H)
        for k in ("hr", "hp", "hg"):
            A[f"{name}_{k}"] = m[k]
        A[f"{name}_bg"] = lensed_bg(m, starmap)
    np.savez(path, **A)
    return A
