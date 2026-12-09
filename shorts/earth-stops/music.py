"""Score + sound design for 'What if Earth stopped spinning?', ducked under the voice -> mix.wav"""
import sys, json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
B = sys.argv[1]; SR = 48000
TL = json.load(open(f"{B}/timeline.json")); DUR = TL["duration"]
S = {}
for c in TL["clauses"]:
    S.setdefault(c["scene"], []).append(c["start"])
N = int(DUR * SR); t = np.arange(N) / SR; rng = np.random.default_rng(5)
mix = np.zeros((N, 2))
def lp(x, f): return sosfilt(butter(2, f, "low", fs=SR, output="sos"), x, axis=0)
def hp(x, f): return sosfilt(butter(2, f, "high", fs=SR, output="sos"), x, axis=0)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x, axis=0)
def env(a, b, ai=1.0, ro=1.0): return np.clip((t - a) / ai, 0, 1) * np.clip((b - t) / ro, 0, 1)
def hz(n): return 440 * 2 ** ((n - 69) / 12)
def pad(notes, a, b, amp, bright=1.0):
    e = env(a, b, 0.8, 1.0); m = e > 0; out = np.zeros((N, 2))
    for f in map(hz, notes):
        for ch, det in ((0, -0.002), (1, 0.0023)):
            ph = rng.random() * 6.28
            out[m, ch] += sum(np.sin(2 * np.pi * f * h * (1 + det) * t[m] + ph * h) / h ** (1.7 / bright) for h in range(1, 6))
    return out * (e * amp)[:, None]
def boom(t0, amp=0.9, f0=55, dec=1.6):
    m = t >= t0; tt = t[m] - t0
    f = f0 * (1 + 3 * np.exp(-tt * 9)); s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec)
    nz = lp(rng.normal(0, 1, m.sum()), 1200) * np.exp(-tt / 0.3) * 0.7
    mix[m] += ((s + nz) * amp)[:, None]
noise = rng.normal(0, 1, (N, 2))
stop = S["stop"][0] + 0.55
# spinning: rising whoosh drone + pulse beat
whir = bp(noise, 300, 1400) * (0.5 + 0.5 * np.sin(2 * np.pi * (1.5 + 2.5 * np.clip(t / stop, 0, 1)) * t))[:, None]
mix += whir * (0.12 * env(0, stop, 0.4, 0.02))[:, None]
mix += pad([40, 47, 52, 55, 59], 0, stop, 0.04, 1.3)
for b in np.arange(0.0, stop - 0.2, 0.47):
    boom(b, 0.28, 70, 0.18)
m = (t > stop - 1.6) & (t < stop); r = ((t[m] - stop + 1.6) / 1.6)
mix[m] += hp(noise[m], 1500) * (r ** 3 * 0.35)[:, None]
# THE STOP: huge impact, crunch, silence gap then debris roar
boom(stop, 1.2, 38, 3.0); boom(stop + 0.05, 0.6, 90, 0.6)
crunch = bp(noise, 80, 900) * np.exp(-np.clip(t - stop, 0, None) / 0.5)[:, None] * (t > stop)[:, None]
mix += crunch * 0.8
roar = lp(noise, 700) * env(stop + 0.4, S["wind"][0] + 0.2, 0.6, 0.4)[:, None] * 0.5
mix += roar
mix += pad([38, 45, 50, 53], stop + 0.6, S["ocean"][0] + 0.5, 0.045, 0.8)
# wind howl
w0 = S["wind"][0]
howl = bp(noise, 250, 2200) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) * np.sin(2 * np.pi * 0.23 * t))[:, None]
mix += howl * (0.45 * env(w0 - 0.3, S["ocean"][0] + 0.8, 0.5, 0.8))[:, None]
boom(w0, 0.5, 60, 1.0)
# ocean surge: rushing water
o0 = S["ocean"][0]
water = lp(hp(noise, 120), 1800) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * t))[:, None]
mix += water * (0.4 * env(o0 - 0.2, S["day"][0] + 0.3, 0.4, 0.8) * (1 - 0.6 * env(S["ocean"][1], DUR, 2, 0.1)))[:, None]
boom(o0, 0.6, 50, 1.5)
mix += pad([43, 50, 55, 59, 62], o0 + 0.2, S["day"][0] + 0.6, 0.04, 1.0)
# day = year: blazing chord then icy chord
d = S["day"]
mix += pad([48, 55, 60, 64, 67, 72], d[2] - 0.3, d[3] + 0.3, 0.05, 1.6)
mix += pad([45, 52, 57, 60, 64, 76], d[3] - 0.2, S["relax"][0] + 0.3, 0.045, 0.7)
boom(d[1], 0.6, 45, 2.0)
# relax: warm resolution
mix += pad([41, 48, 53, 57, 60, 64], S["relax"][0], DUR, 0.05, 1.2)
boom(S["outro"][0] - 0.1, 0.5, 55, 2.0)
mix *= env(0, DUR, 0.005, 1.2)[:, None]
mix /= np.abs(mix).max()
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.5
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
