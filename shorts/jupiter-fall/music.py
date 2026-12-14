"""Score + sound design for 'What if you fell into Jupiter?', ducked under the voice -> mix.wav"""
import sys, os, json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from script import FLASH
B = sys.argv[1]; SR = 48000
TL = json.load(open(f"{B}/timeline.json")); DUR = TL["duration"]
S, ST = {}, {}
for c in TL["clauses"]:
    if c["scene"] not in S:
        ST[c["scene"]] = 0.0 if not S else c["start"] - 0.12
    S.setdefault(c["scene"], []).append(c["start"])
N = int(DUR * SR); t = np.arange(N) / SR; rng = np.random.default_rng(5)
mix = np.zeros((N, 2))
def lp(x, f): return sosfilt(butter(2, f, "low", fs=SR, output="sos"), x, axis=0)
def hp(x, f): return sosfilt(butter(2, f, "high", fs=SR, output="sos"), x, axis=0)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)
def env(a, b, ai=1.0, ro=1.0): return np.clip((t - a) / ai, 0, 1) * np.clip((b - t) / ro, 0, 1)
def hz(n): return 440 * 2 ** ((n - 69) / 12)
def pad(notes, a, b, amp, bright=1.0, ai=0.8, ro=1.0):
    e = env(a, b, ai, ro); m = e > 0; out = np.zeros((N, 2))
    for f in map(hz, notes):
        for ch, det in ((0, -0.002), (1, 0.0023)):
            ph = rng.random() * 6.28
            out[m, ch] += sum(np.sin(2 * np.pi * f * h * (1 + det) * t[m] + ph * h) / h ** (1.7 / bright) for h in range(1, 6))
    return out * (e * amp)[:, None]
def seg(t0, dur):
    m = (t >= t0) & (t < t0 + dur); return m, t[m] - t0
def boom(t0, amp=0.9, f0=55, dec=1.6):
    m, tt = seg(t0, dec * 6)
    f = f0 * (1 + 3 * np.exp(-tt * 9)); s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec)
    nz = lp(rng.normal(0, 1, m.sum()), 1200) * np.exp(-tt / 0.3) * 0.7
    mix[m] += ((s + nz) * amp)[:, None]
def thunder(t0, amp=0.8, muffle=1.0):
    m, tt = seg(t0, 4.0); n = rng.normal(0, 1, (m.sum(), 2))
    crack = hp(n, 1800 * muffle) * np.exp(-tt / 0.05)[:, None] * 1.4
    rum = lp(n, 220 * muffle + 60) * (np.exp(-tt / 1.1) * (0.6 + 0.4 * np.abs(np.sin(tt * 7))))[:, None] * 2.2
    mix[m] += (crack * muffle + rum) * amp
def zap(t0, amp=0.5):
    m, tt = seg(t0, 0.35)
    buzz = np.sign(np.sin(2 * np.pi * 110 * tt)) * 0.4 + hp(rng.normal(0, 1, m.sum()), 2500)
    mix[m] += (buzz * np.exp(-tt / 0.07) * amp)[:, None]
noise = rng.normal(0, 1, (N, 2))
en, cl, dk, mt, bt, ou = (ST[k] for k in ("entry", "clouds", "dark", "metal", "bottom", "outro"))
# hook: ominous gas-giant drone + title hit
mix += lp(noise, 110) * (0.5 * env(0, en + 0.3, 0.6, 0.3))[:, None]
mix += pad([33, 40, 45, 48], 0, en + 0.4, 0.05, 0.9, 0.3)
boom(0.3, 0.7, 45, 2.0); boom(S["hook"][2], 0.35, 60, 0.6)
m = (t > en - 1.5) & (t < en); r = (t[m] - en + 1.5) / 1.5
mix[m] += hp(noise[m], 1500) * (r ** 3 * 0.3)[:, None]
# entry: accelerating whoosh, rising tone, fire roar
k = np.clip((t - en) / (cl - en), 0, 1)
fc = 200 + 4000 * k ** 2
mix += bp(noise, 300, 3000) * (0.25 * k ** 1.5 * env(en, cl, 0.2, 0.02))[:, None]
mix += hp(noise, 2500) * (0.15 * k ** 3 * env(en, cl, 0.2, 0.02))[:, None]
tone = np.sin(2 * np.pi * np.cumsum(60 + 260 * k ** 2) / SR) * 0.15 * env(en, cl, 0.5, 0.02)
mix += tone[:, None]
fire_on = S["entry"][2] - 0.3
roar = lp(noise, 900) * (1.1 * env(fire_on, cl, 0.8, 0.02))[:, None]
crk = (rng.random((N, 2)) > 0.9993) * rng.normal(0, 3, (N, 2)); crk = hp(crk, 3000) * env(fire_on, cl, 0.5, 0.02)[:, None]
mix += roar + crk * 0.6
for b in np.arange(en, cl - 0.1, 0.5):
    boom(b, 0.22 + 0.3 * float(np.clip((b - en) / (cl - en), 0, 1)), 70, 0.15)
boom(cl, 1.1, 40, 2.4)
# clouds: wind howl + thunder synced to the lightning
howl = bp(noise, 250, 2200) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) * np.sin(2 * np.pi * 0.23 * t))[:, None]
w = 0.25 + 0.35 * np.clip((t - S["clouds"][2]) / 0.6, 0, 1)
mix += howl * (w * env(cl, dk + 0.6, 0.3, 0.8))[:, None]
mix += pad([38, 45, 50, 53, 57], cl, dk + 0.4, 0.04, 1.0)
for f in FLASH["clouds"]:
    thunder(cl + f, 0.55)
# dark: pressure groans, creaks, heartbeat, muffled thunder
gl = np.sin(2 * np.pi * np.cumsum(38 + 6 * np.sin(2 * np.pi * 0.21 * t)) / SR)
mix += (gl * 0.35 * env(dk, mt + 0.3, 0.6, 0.3))[:, None]
mix += bp(noise, 260, 420) * ((np.sin(2 * np.pi * 0.9 * t) > 0.92) * 0.6 * env(dk + 1.0, mt, 0.5, 0.3))[:, None]
for b in np.arange(dk + 0.6, mt - 0.2, 0.85):
    boom(b, 0.4, 50, 0.12); boom(b + 0.22, 0.28, 50, 0.12)
for f in FLASH["dark"]:
    thunder(dk + f, 0.5, 0.35)
mix += pad([34, 41, 46, 49], dk, mt + 0.5, 0.05, 0.6)
# metal: electric hum + zaps, molten pad
hum = (np.sin(2 * np.pi * 55 * t) + 0.5 * np.sin(2 * np.pi * 110 * t) + 0.3 * np.sign(np.sin(2 * np.pi * 165 * t))) * (0.7 + 0.3 * np.sin(2 * np.pi * 6 * t))
mix += (hum * 0.06 * env(mt, bt, 0.4, 0.2))[:, None]
for a in np.arange(0.3, 6.0, 0.62):
    if mt + a < bt:
        zap(mt + a, 0.45); thunder(mt + a + 0.02, 0.25, 0.6)
boom(mt, 0.8, 45, 1.8)
mix += pad([41, 48, 53, 56, 60], mt, bt + 0.4, 0.05, 1.3)
# bottom: reveal, tension, big hit on "isn't one"
boom(bt, 0.8, 50, 1.5)
mix += pad([40, 47, 52, 54, 59], bt, S["bottom"][1], 0.05, 1.0, 0.3, 0.2)
boom(S["bottom"][1] + 0.35, 1.2, 36, 3.0)
mix += pad([36, 43, 48, 52, 55, 60], S["bottom"][1] + 0.35, DUR, 0.055, 1.2, 0.1, 1.5)
boom(ou, 0.5, 55, 2.0)
mix *= env(0, DUR, 0.005, 1.2)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)  # glue/compress so beds hit harder
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.42
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
