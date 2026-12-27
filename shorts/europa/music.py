"""Score + sound design for 'Europa', ducked under the voice -> mix.wav"""
import sys, json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
B = sys.argv[1]; SR = 48000
TL = json.load(open(f"{B}/timeline.json")); DUR = TL["duration"]
S, ST = {}, {}
for c in TL["clauses"]:
    if c["scene"] not in S:
        ST[c["scene"]] = 0.0 if not S else c["start"] - 0.12
    S.setdefault(c["scene"], []).append(c["start"])
N = int(DUR * SR); t = np.arange(N) / SR; rng = np.random.default_rng(8)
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
def pluck(t0, note, amp=0.12, dec=0.9, pan=0.0):
    m, tt = seg(t0, dec * 5); f = hz(note)
    s = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt / dec) * np.clip(tt / 0.004, 0, 1)
    mix[m, 0] += s * amp * (1 - pan) ; mix[m, 1] += s * amp * (1 + pan)
noise = rng.normal(0, 1, (N, 2))
def riser(t1, dur=1.0, amp=0.4):
    m = (t > t1 - dur) & (t < t1); r = (t[m] - t1 + dur) / dur
    mix[m] += hp(noise[m], 1200) * (r ** 3 * amp)[:, None]
names = ["hook", "water", "heat", "plume", "end"]
roots = {"hook": 38, "water": 41, "heat": 36, "plume": 43, "end": 40}
for i, nm in enumerate(names):
    a = ST[nm]; b = ST[names[i + 1]] if i + 1 < len(names) else DUR; r0 = roots[nm]
    mix += pad([r0, r0 + 7, r0 + 12, r0 + 15, r0 + 19], a, b + 0.3, 0.05 + 0.006 * i, 0.9 + 0.1 * i, 0.2, 0.4)
    mix += lp(noise, 70 + 10 * i) * (0.22 + 0.04 * i) * env(a, b + 0.2, 0.3, 0.3)[:, None]
    if i >= 1:
        riser(a + 0.1, 0.8, 0.22 + 0.03 * i)
        boom(a + 0.1, 0.5 + 0.06 * i, 42 - 1.2 * i, 1.2 + 0.2 * i)
    step = 0.3 if nm in ("plume",) else 0.42
    if nm != "end":
        for j, tt0 in enumerate(np.arange(a + 0.3, b, step)):
            pluck(tt0, [r0 + 36, r0 + 39, r0 + 43, r0 + 46][j % 4], 0.035 + 0.004 * i, 0.5, np.sin(j) * 0.5)
boom(0.3, 0.7, 40, 2.0)
# cutaway reveal: shimmer
m, tt = seg(S["hook"][1] - 0.4, 1.2); mix[m] += hp(noise[m], 5000) * (np.sin(np.clip(tt / 1.2, 0, 1) * np.pi) * 0.12)[:, None]
# heat: deep pulsing squeeze, synced to the 1.3 s visual cycle
a, b = ST["heat"], ST["plume"]
m, tt = seg(a, b - a)
mix[m] += (np.sin(2 * np.pi * 48 * tt) * (0.5 + 0.5 * np.sin(2 * np.pi * tt / 1.3)) * 0.12 * np.clip(tt / 0.4, 0, 1))[:, None]
# plume: hiss
a, b = ST["plume"], ST["end"]
mix += bp(noise, 2000, 9000) * (0.14 * env(a + 0.2, b, 0.4, 0.3))[:, None]
# end: clipper plucks, then the dive under the ice (lowpassed, muffled, eerie)
a = ST["end"]; tu = S["end"][1] - 0.05
for j, tt0 in enumerate(np.arange(a + 0.3, tu, 0.3)):
    pluck(tt0, [76, 79, 83, 86][j % 4], 0.05, 0.5, np.sin(j) * 0.5)
boom(tu, 0.55, 32, 2.0)
m, tt = seg(tu, DUR - tu)
mix[m] += lp(noise[m], 300) * 0.18
mix[m] += (np.sin(2 * np.pi * 55 * tt) * 0.08 + np.sin(2 * np.pi * 82.4 * tt) * 0.05)[:, None]
for j, tt0 in enumerate(np.arange(tu + 0.4, DUR - 1.0, 0.7)):
    pluck(tt0, [64, 71, 67, 74][j % 4], 0.03, 1.4, np.sin(j) * 0.7)
mix *= env(0, DUR, 0.005, 0.5)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.6 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.16
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
