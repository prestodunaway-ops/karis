"""Score + sound design for 'Venus, the planet from hell', ducked under the voice -> mix.wav"""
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
import importlib.util, os
_sp = importlib.util.spec_from_file_location("vscript", os.path.join(os.path.dirname(os.path.abspath(__file__)), "script.py"))
_sc = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_sc)
names = ["hook", "spin", "clouds", "heat", "crush", "probe", "twin"]
roots = {"hook": 38, "spin": 38, "clouds": 39, "heat": 41, "crush": 36, "probe": 37}
for i, nm in enumerate(names[:-1]):
    a = ST[nm]; b = ST[names[i + 1]]; r0 = roots[nm]
    mix += pad([r0, r0 + 7, r0 + 12, r0 + 15, r0 + 18], a, b + 0.3, 0.05 + 0.006 * i, 0.8 + 0.1 * i, 0.15, 0.3)
    mix += lp(noise, 80 + 12 * i) * (0.3 + 0.05 * i) * env(a, b + 0.2, 0.3, 0.3)[:, None]
    if i >= 1:
        riser(a + 0.1, 0.8, 0.22 + 0.03 * i)
        boom(a + 0.1, 0.55 + 0.07 * i, 42 - 1.5 * i, 1.2 + 0.2 * i)
    step = 0.42 if nm != "probe" else 0.5
    for j, tt0 in enumerate(np.arange(a + 0.3, b, step)):
        pluck(tt0, [r0 + 36, r0 + 39, r0 + 43, r0 + 42][j % 4], 0.035 + 0.005 * i, 0.45, np.sin(j) * 0.5)
boom(0.3, 0.95, 40, 2.0)
m, tt = seg(0, 0.35); mix[m] += hp(noise[m], 1500) * ((tt / 0.35) ** 2 * 0.4)[:, None]
# thunder inside the acid clouds
for k, f in enumerate(_sc.FLASH["clouds"]):
    t0 = ST["clouds"] + f
    m, tt = seg(t0, 2.5)
    cr = hp(noise[m], 900) * np.exp(-tt / 0.05)[:, None] * 0.6 + lp(noise[m], 160) * (np.exp(-tt / 0.7) * np.clip(tt / 0.08, 0, 1))[:, None] * 2.2
    mix[m] += cr * (0.6 + 0.1 * (k % 2))
# heat: sizzling hiss under the counter
a, b = ST["heat"], ST["crush"]
mix += bp(noise, 3000, 9000) * (0.05 * env(a, b, 1.5, 0.3))[:, None]
# crush: sub drone that tightens
a, b = ST["crush"], ST["probe"]
m, tt = seg(a, b - a); s = np.sin(2 * np.pi * (30 + 4 * tt / (b - a)) * tt) * np.clip(tt / 1.0, 0, 1)
mix[m] += (s * 0.3)[:, None]
# probe: clock ticks, then signal-lost static and silence
a = ST["probe"]; lost = S["probe"][1] + 0.75
for tk in np.arange(a + 0.2, lost, 0.25):
    m, tt = seg(tk, 0.05); mix[m] += (hp(noise[m], 2500) * np.exp(-tt / 0.008)[:, None]) * 0.5
m, tt = seg(lost, ST["twin"] - lost); mix[m] = bp(noise[m], 400, 6000) * 0.2
# twin: empty space, one low hit and a lonely note, hard end
boom(ST["twin"] + 0.05, 0.8, 38, 2.0)
mix += pad([50, 57, 62], ST["twin"], DUR, 0.035, 0.6, 0.4)
pluck(S["twin"][1] + 0.1, 74, 0.2, 2.0)
mix *= env(0, DUR, 0.005, 0.5)[:, None]
mix /= np.abs(mix).max()
mix = np.tanh(mix * 3.0) / np.tanh(3.0)
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.6 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.24
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
