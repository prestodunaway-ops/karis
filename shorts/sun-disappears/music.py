"""Score + sound design for 'What if the Sun disappeared?', ducked under the voice -> mix.wav"""
import sys, json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
B = sys.argv[1]; SR = 48000
TL = json.load(open(f"{B}/timeline.json")); DUR = TL["duration"]
S = {}
for c in TL["clauses"]:
    S.setdefault(c["scene"], []).append(c["start"])
N = int(DUR * SR); t = np.arange(N) / SR; rng = np.random.default_rng(3)
mix = np.zeros((N, 2))
def lp(x, f): return sosfilt(butter(2, f, "low", fs=SR, output="sos"), x, axis=0)
def hp(x, f): return sosfilt(butter(2, f, "high", fs=SR, output="sos"), x, axis=0)
def env(a, b, ai=1.0, ro=1.0): return np.clip((t - a) / ai, 0, 1) * np.clip((b - t) / ro, 0, 1)
def hz(n): return 440 * 2 ** ((n - 69) / 12)
def pad(notes, a, b, amp, bright=1.0):
    e = env(a, b, 1.0, 1.2); m = e > 0; out = np.zeros((N, 2))
    for f in map(hz, notes):
        for ch, det in ((0, -0.002), (1, 0.0023)):
            ph = rng.random() * 6.28
            out[m, ch] += sum(np.sin(2 * np.pi * f * h * (1 + det) * t[m] + ph * h) / h ** (1.7 / bright) for h in range(1, 6))
    return out * (e * amp)[:, None]
def boom(t0, amp=0.9, f0=60, dec=1.5):
    m = t >= t0; tt = t[m] - t0
    f = f0 * (1 + 2.5 * np.exp(-tt * 9)); s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / dec)
    nz = lp(rng.normal(0, 1, m.sum()), 800) * np.exp(-tt / 0.2) * 0.5
    mix[m] += ((s + nz) * amp)[:, None]
def tick(t0, amp=0.3, f=2400):
    m = (t >= t0) & (t < t0 + 0.04); tt = t[m] - t0
    mix[m] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 140) * amp)[:, None]
sun0 = S["sun"]; vanish = sun0[1] - 0.25
light_out = S["flyoff"][0] - 0.12
# opening: big warm chord then cut
mix += pad([45, 52, 57, 61, 64], 0, vanish + 0.15, 0.05, 1.4)
boom(vanish, 1.0, 45, 2.5)
m = (t > vanish - 0.6) & (t < vanish); tt = (t[m] - vanish + 0.6) / 0.6
mix[m] += hp(rng.normal(0, 1, (m.sum(), 2)), 3000) * (tt ** 3 * 0.25)[:, None]
# tension under the countdown, ticking that speeds up
mix += pad([38, 45, 50, 53], vanish + 0.4, light_out + 0.3, 0.045, 0.8)
tk = sun0[2] - 0.1; step = 0.5
while tk < light_out:
    tick(tk, 0.25 if step > 0.3 else 0.32); tk += step; step = max(0.18, step * 0.97)
mix += (np.sin(2 * np.pi * 41 * t) * 0.12 * env(vanish, light_out, 2, 0.05))[:, None]
# lights out: a hard drop, then cold
boom(light_out, 0.9, 38, 3.0)
mix += pad([33, 40, 45], light_out + 0.8, S["vents"][0] + 0.5, 0.04, 0.5)
fz = S["freeze"][0]
wind = lp(hp(rng.normal(0, 1, (N, 2)), 400), 2500) * (0.06 + 0.04 * np.sin(2 * np.pi * 0.3 * t))[:, None]
mix += wind * env(S["dark"][0], S["vents"][0] + 0.6, 2, 0.8)[:, None]
for k, ts in enumerate(S["freeze"][1::2]):
    boom(ts, 0.4, 70, 0.8)
# deep ocean: rumble + hope
v0 = S["vents"][0]
mix += lp(rng.normal(0, 1, (N, 2)), 180) * 0.5 * env(v0 - 0.2, S["outro"][0] + 1, 1.0, 1.5)[:, None]
mix += pad([41, 48, 53, 57, 60], v0 + 0.3, S["outro"][0] + 0.5, 0.035, 0.9)
mix += pad([48, 55, 60, 64, 67, 72], S["vents"][3] - 0.2, DUR, 0.05, 1.3)
for k in range(40):
    tb = v0 + rng.random() * (S["outro"][0] - v0)
    m = (t >= tb) & (t < tb + 0.08); tt = t[m] - tb
    mix[m] += (np.sin(2 * np.pi * (500 + 900 * rng.random()) * tt * (1 + tt * 8)) * np.exp(-tt * 50) * 0.08)[:, None]
boom(S["outro"][0] - 0.1, 0.5, 55, 2)
mix *= env(0, DUR, 0.01, 1.2)[:, None]
mix /= np.abs(mix).max()
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.45
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
