"""Score + sound design for 'What if you touched a neutron star?', ducked under the voice -> mix.wav"""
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
sp, dp, sn, fl, mg, ou = (ST[k] for k in ("spoon", "drop", "spin", "flat", "magnet", "outro"))
def clang(t0, amp=0.4):
    m, tt = seg(t0, 3.0)
    s = sum(np.sin(2 * np.pi * f * tt) * np.exp(-tt / d) for f, d in ((523, 1.2), (1187, 0.8), (1873, 0.5), (2731, 0.3)))
    mix[m] += (s * amp * 0.3)[:, None]
def clicks(a, b, f0, f1, amp):
    m = (t >= a) & (t < b); tt = t[m] - a; D = b - a
    f = f0 * (f1 / f0) ** (tt / D); ph = np.cumsum(f) / SR
    c = np.exp(-((ph % 1.0) * (1.0 / f)) / 0.0015) * np.sin(2 * np.pi * 3000 * tt)
    mix[m] += (c * amp * np.clip(tt / 0.3, 0, 1))[:, None]
# hook: rush-in, deep hum, slow pulsar ticks
m, tt = seg(0, 0.9); mix[m] += hp(noise[m], 800) * ((tt / 0.9) ** 2 * 0.5)[:, None]
boom(0.85, 0.9, 40, 2.0)
hum = np.sin(2 * np.pi * 41 * t) + 0.4 * np.sin(2 * np.pi * 82 * t) + 0.15 * np.sin(2 * np.pi * 123 * t)
mix += (hum * 0.18 * env(0.6, sp + 0.4, 0.5, 0.3))[:, None]
mix += pad([38, 45, 50, 53, 57], 0.6, dp + 0.4, 0.06, 1.0, 0.5)
clicks(0.9, sp, 2.5, 3.0, 0.35)
# spoon: reveal shimmer, the heavy THUD
pluck(S["spoon"][1], 88, 0.12, 1.2); pluck(S["spoon"][1] + 0.08, 95, 0.1, 1.2)
td = sp + (S["spoon"][2] - sp) + 0.55
m = (t > td - 0.6) & (t < td); r = (t[m] - td + 0.6) / 0.6
mix[m] += bp(noise[m], 300, 3000) * (r ** 3 * 0.5)[:, None]
boom(td, 1.4, 32, 2.6); clang(td, 0.6)
# drop: falling whistle, then the atomic blast
t0, t1 = S["drop"][1] + 0.2, S["drop"][3] + 0.05
k = np.clip((t - t0) / (t1 - t0), 0, 1)
wh = np.sin(2 * np.pi * np.cumsum(300 + 2600 * k ** 2) / SR) * 0.12 * env(t0, t1, 0.3, 0.01)
mix += wh[:, None] + bp(noise, 500, 5000) * (0.35 * k ** 3 * env(t0, t1, 0.2, 0.01))[:, None]
boom(t1, 1.6, 28, 4.0); boom(t1 + 0.02, 0.9, 70, 0.9)
blast = lp(noise, 1800) * (np.exp(-np.clip(t - t1, 0, None) / 1.6) * (t > t1))[:, None]
mix += blast * 1.0
mix += pad([36, 43, 48, 51, 55], dp, sn + 0.4, 0.05, 0.8)
# spin: click train accelerating into a 716 Hz buzz
clicks(sn + 0.2, fl, 6, 716, 0.22)
mix += pad([41, 48, 53, 56, 60], sn, fl + 0.3, 0.06, 1.2)
boom(sn, 0.6, 50, 1.2)
# flat: deadpan beat then a "ding"
pluck(S["flat"][1] + 0.1, 84, 0.3, 1.6); pluck(S["flat"][1] + 0.18, 96, 0.22, 1.6)
mix += pad([45, 52, 57, 60], fl, mg + 0.3, 0.05, 1.0)
# magnet: electric hum + the card wipe glitch
hm = (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sign(np.sin(2 * np.pi * 120 * t)) * 0.3) * (0.7 + 0.3 * np.sin(2 * np.pi * 7 * t))
mix += (hm * 0.2 * env(mg, ou, 0.4, 0.3))[:, None]
mix += pad([37, 44, 49, 52, 56], mg, ou + 0.4, 0.06, 0.9)
tw = S["magnet"][1] + 0.3
m, tt = seg(tw, 0.9)
g = np.sign(np.sin(2 * np.pi * np.where((tt * 30).astype(int) % 2 == 0, 880, 1320) * tt)) * (rng.random(m.sum()) > 0.3)
mix[m] += (g * 0.4 * np.exp(-tt / 0.5))[:, None] + hp(noise[m], 4000) * (0.5 * np.exp(-tt / 0.3))[:, None]
boom(tw, 0.6, 60, 0.4)
# outro
boom(ou, 0.7, 45, 2.0)
mix += pad([36, 43, 48, 52, 55, 60], ou, DUR, 0.06, 1.2, 0.3, 1.5)
clicks(ou + 0.2, DUR - 0.5, 3, 3, 0.25)
mix *= env(0, DUR, 0.005, 1.2)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.42
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
