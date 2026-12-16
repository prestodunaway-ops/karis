"""Score + sound design for 'What if Betelgeuse exploded?', ducked under the voice -> mix.wav"""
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
gi, co, bo, sk, sa, af, ou = (ST[k] for k in ("giant", "collapse", "boom", "sky", "safe", "after", "outro"))
# hook: night air + mysterious pad + twinkles, hit on "explode"
mix += lp(hp(noise, 300), 1200) * (0.06 * env(0, gi + 0.3, 1.0, 0.3))[:, None]
mix += pad([45, 52, 57, 59, 64], 0, gi + 0.5, 0.075, 1.1, 0.3)
boom(0.3, 0.8, 45, 2.0)
for b in np.arange(0.3, gi, 0.92):
    boom(b, 0.3, 55, 0.35)
for i, tt0 in enumerate(np.arange(0.4, gi, 0.38)):
    pluck(tt0, [81, 88, 86, 84, 83, 88, 91, 86][i % 8], 0.09, 0.6, np.sin(i * 1.3) * 0.6)
boom(S["hook"][2], 0.6, 45, 1.6)
# giant: swelling growth + rumble, hit on "swallow Mars"
g0 = S["giant"][1] + 0.3
sw = np.clip((t - g0) / 1.6, 0, 1)
mix += lp(noise, 160) * (0.9 * sw * env(gi, co + 0.3, 0.3, 0.3))[:, None]
mix += pad([38, 45, 50, 53, 57], gi, co + 0.5, 0.05, 0.8, 0.6) * (0.4 + 0.8 * sw)[:, None]
boom(S["giant"][2] + 0.2, 0.9, 40, 2.0)
# collapse: groaning star, reverse suck into the collapse, tension tone
tc = co + (S["collapse"][1] - co) + 0.45
gr = np.sin(2 * np.pi * np.cumsum(42 + 5 * np.sin(2 * np.pi * 0.3 * t)) / SR)
mix += (gr * 0.3 * env(co, tc + 0.3, 0.5, 0.2))[:, None]
mix += lp(noise, 300) * (0.5 * env(co, tc + 0.2, 0.5, 0.1))[:, None]
m = (t > tc - 1.0) & (t < tc + 0.55); r = np.clip((t[m] - tc + 1.0) / 1.55, 0, 1)
mix[m] += bp(noise[m], 400, 6000) * (r ** 4 * 0.9)[:, None]
boom(tc + 0.55, 0.6, 90, 0.25)
ten = np.sin(2 * np.pi * hz(88) * t) * 0.6 + np.sin(2 * np.pi * hz(89) * t) * 0.4
mix += (ten * 0.05 * env(tc + 0.6, bo, 0.3, 0.02))[:, None]
m = (t > bo - 1.2) & (t < bo); r = (t[m] - bo + 1.2) / 1.2
mix[m] += hp(noise[m], 1200) * (r ** 3 * 0.5)[:, None]
# boom: the supernova
boom(bo, 1.4, 34, 3.5); boom(bo + 0.03, 0.8, 80, 0.8)
blast = lp(noise, 2500) * np.exp(-np.clip(t - bo, 0, None) / 1.4)[:, None] * (t > bo)[:, None]
mix += blast * 0.9
crk = (rng.random((N, 2)) > 0.9994) * rng.normal(0, 3, (N, 2)); mix += hp(crk, 2500) * env(bo + 0.2, sk, 0.2, 0.5)[:, None] * 0.5
mix += pad([36, 43, 48, 52, 55, 60, 64], bo + 0.1, sk + 0.6, 0.06, 1.5, 0.2)
boom(S["boom"][1], 0.5, 50, 1.0)
# sky: awe, shimmering arpeggio
mix += pad([41, 48, 53, 57, 60, 65], sk, sa + 0.5, 0.085, 1.3, 0.6)
for i, tt0 in enumerate(np.arange(sk + 0.2, sa, 0.19)):
    pluck(tt0, [77, 81, 84, 88, 84, 81][i % 6], 0.1, 0.5, np.sin(i * 0.9) * 0.7)
boom(S["sky"][3] + 0.2, 0.4, 60, 1.2)
# safe: relief chord + ding on SAFE
mix += pad([43, 50, 55, 59, 62], sa, af + 0.5, 0.085, 1.1)
for b in np.arange(sa + 0.2, af, 0.92):
    boom(b, 0.25, 55, 0.35)
pluck(S["safe"][2], 84, 0.25, 1.5); pluck(S["safe"][2] + 0.09, 91, 0.2, 1.5)
# after: melancholic fade
mix += pad([40, 47, 52, 55, 59], af, ou + 0.5, 0.085, 0.9)
for i, tt0 in enumerate(np.arange(af + 0.3, ou, 0.55)):
    pluck(tt0, [76, 74, 71, 67][i % 4], 0.1, 1.0)
# outro
boom(ou, 0.6, 50, 2.0)
mix += pad([36, 43, 48, 52, 55, 60], ou, DUR, 0.055, 1.2, 0.3, 1.5)
mix *= env(0, DUR, 0.005, 1.2)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.42
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
