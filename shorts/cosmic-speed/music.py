"""Score + sound design for 'How fast are you moving?', ducked under the voice -> mix.wav"""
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
def hat(t0, amp=0.12):
    m, tt = seg(t0, 0.08); mix[m] += hp(noise[m], 7000) * (np.exp(-tt / 0.02) * amp)[:, None]
def snare(t0, amp=0.3):
    m, tt = seg(t0, 0.3); mix[m] += bp(noise[m], 900, 5000) * (np.exp(-tt / 0.07) * amp)[:, None]; boom(t0, amp * 0.5, 180, 0.06)
def riser(t1, dur=1.2, amp=0.4):
    m = (t > t1 - dur) & (t < t1); r = (t[m] - t1 + dur) / dur
    mix[m] += hp(noise[m], 1500) * (r ** 3 * amp)[:, None]
names = ["hook", "spin", "orbit", "galaxy", "cosmic", "warp", "outro"]
bpm = {"hook": 92, "spin": 100, "orbit": 108, "galaxy": 116, "cosmic": 126, "warp": 140}
chords = {"hook": [40, 47, 52, 55, 59], "spin": [41, 48, 53, 57, 60], "orbit": [43, 50, 55, 58, 62], "galaxy": [44, 51, 56, 60, 63],
          "cosmic": [46, 53, 58, 62, 65], "warp": [47, 54, 59, 63, 66], "outro": [40, 47, 52, 56, 59, 64]}
for i, nm in enumerate(names):
    a = ST[nm]; b = ST[names[i + 1]] if i + 1 < len(names) else DUR
    mix += pad(chords[nm], a, b + 0.3, 0.055 + 0.006 * i, 0.9 + 0.12 * i, 0.15, 0.3)
    if nm in bpm:
        beat = 60 / bpm[nm]
        start = a + (0.9 if nm == "hook" else 0.0)
        for j, bt in enumerate(np.arange(start, b - 0.05, beat)):
            boom(bt, 0.32 + 0.03 * i, 55, 0.14)
            hat(bt + beat / 2, 0.08 + 0.02 * i)
            if j % 2 == 1 and i >= 2:
                snare(bt, 0.22 + 0.03 * i)
        if i >= 1:
            boom(a, 0.8, 42, 1.4)
        if i + 1 < len(names):
            riser(b, 1.0, 0.3 + 0.05 * i)
# hook: "million miles" reveal hit
boom(S["hook"][1] + 0.6, 0.7, 40, 1.6)
m, tt = seg(0, 0.8); mix[m] += lp(noise[m], 500) * (0.2 * tt / 0.8)[:, None]
# spin whirr, orbit whoosh, galaxy shimmer
wp = ST["warp"]
whir = bp(noise, 300, 1400) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))[:, None]
mix += whir * (0.1 * env(ST["spin"], ST["orbit"], 0.3, 0.3))[:, None]
for i, tt0 in enumerate(np.arange(ST["galaxy"] + 0.2, ST["cosmic"], 0.26)):
    pluck(tt0, [76, 79, 83, 86, 88, 86, 83, 79][i % 8], 0.07, 0.5, np.sin(i) * 0.6)
# warp: the big roar
boom(wp, 0.75, 32, 2.0)
mix += bp(noise, 200, 4000) * (0.22 * env(wp, ST["outro"] + 0.4, 0.4, 0.6))[:, None]
tone = np.sin(2 * np.pi * np.cumsum(220 + 600 * np.clip((t - wp) / (ST["outro"] - wp), 0, 1)) / SR)
mix += (tone * 0.08 * env(wp, ST["outro"], 0.4, 0.2))[:, None]
boom(ST["outro"], 0.8, 45, 2.2)
mix *= env(0, DUR, 0.005, 1.2)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.24
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
