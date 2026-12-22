"""Score + sound design for 'The Moon is leaving', ducked under the voice -> mix.wav"""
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
names = ["hook", "tides", "dino", "past", "eclipse", "end"]
roots = {"hook": 40, "tides": 40, "dino": 43, "past": 45, "eclipse": 38, "end": 40}
for i, nm in enumerate(names):
    a = ST[nm]; b = ST[names[i + 1]] if i + 1 < len(names) else DUR; r0 = roots[nm]
    mix += pad([r0, r0 + 7, r0 + 12, r0 + 16, r0 + 19], a, b + 0.3, 0.05 + 0.006 * i, 0.9 + 0.1 * i, 0.2, 0.4)
    mix += lp(noise, 70 + 10 * i) * (0.22 + 0.04 * i) * env(a, b + 0.2, 0.3, 0.3)[:, None]
    if i >= 1 and nm != "end":
        riser(a + 0.1, 0.8, 0.22 + 0.03 * i)
        boom(a + 0.1, 0.5 + 0.06 * i, 42 - 1.2 * i, 1.2 + 0.2 * i)
    if nm not in ("eclipse", "end"):
        for j, tt0 in enumerate(np.arange(a + 0.3, b, 0.42)):
            pluck(tt0, [r0 + 36, r0 + 40, r0 + 43, r0 + 47][j % 4], 0.035 + 0.004 * i, 0.5, np.sin(j) * 0.5)
boom(0.3, 0.7, 40, 2.0)
# tides: ocean swells
a, b = ST["tides"], ST["dino"]
mix += bp(noise, 200, 1800) * (0.16 * env(a, b + 0.2, 0.5, 0.4) * (0.4 + 0.6 * np.sin((t - a) * 1.6) ** 2))[:, None]
# dino: clock ticks
for tk in np.arange(ST["dino"] + 0.2, ST["past"], 0.25):
    m, tt = seg(tk, 0.05); mix[m] += (hp(noise[m], 2500) * np.exp(-tt / 0.008)[:, None]) * 0.45
# past: swell as the giant Moon rises
mix += pad([57, 64, 69, 73, 76], ST["past"] + 1.0, ST["eclipse"] + 0.2, 0.04, 1.3, 1.6)
# eclipse: low tension drone
a, b = ST["eclipse"], ST["end"]
m, tt = seg(a, b - a); mix[m] += (np.sin(2 * np.pi * (36 + 2 * tt / (b - a)) * tt) * np.clip(tt / 0.8, 0, 1) * 0.3)[:, None]
# end: diamond-ring sting and a final chord, hard end
boom(ST["end"] + 0.05, 0.8, 40, 2.2)
pluck(ST["end"] + 0.06, 88, 0.2, 1.2); pluck(ST["end"] + 0.06, 95, 0.12, 1.2)
mix += pad([52, 59, 64, 68, 71], ST["end"], DUR, 0.05, 1.3, 0.3)
mix *= env(0, DUR, 0.005, 0.5)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.6 * np.clip(e / 0.05, 0, 1)
g = 1 - 0.45 * np.clip((t - ST["end"] - 0.4) / 0.4, 0, 1) + 0.3 * np.clip((ST["dino"] - t) / 1.0, 0, 1) * np.clip((t - ST["tides"]) / 1.0, 0, 1)
out = voice[:, None] + mix * (duck * g)[:, None] * 0.3
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
