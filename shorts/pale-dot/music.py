"""Score + sound design for 'Pale Blue Dot' (built for emotional tension: heartbeat, held silence, swell, release), ducked under the voice -> mix.wav"""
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
CUT = 27.3
def piano(t0, note, amp=0.1, dec=2.2, pan=0.0):
    m, tt = seg(t0, dec * 4); f = hz(note)
    s = sum(np.sin(2 * np.pi * f * h * tt + h) * np.exp(-tt * h ** 0.7 / dec) / h ** 1.6 for h in range(1, 7))
    s *= np.clip(tt / 0.006, 0, 1)
    mix[m, 0] += s * amp * (1 - pan); mix[m, 1] += s * amp * (1 + pan)
def thump(t0, amp):
    m, tt = seg(t0, 0.5)
    f = 48 * (1 + 1.5 * np.exp(-tt * 30))
    mix[m] += (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / 0.09) * amp)[:, None]
hk, fa, ph, dt, en = (ST[n] for n in ("hook", "far", "photo", "dot", "end"))
# heartbeat: same timing as the picture pulse; speeds a little as the cameras die
tb = 0.5
while tb < dt - 0.3:
    a = 0.55 if tb < fa else 0.7
    thump(tb, a); thump(tb + 0.26, a * 0.6)
    tb += 1.1
# cold drone under hook/far, minor with a rub
mix += pad([33, 40, 45], 0, ph + 0.4, 0.05, 0.6, 1.5, 0.6)
mix += pad([57, 58], fa, ph + 0.2, 0.012, 1.2, 2.5, 0.3)
mix += lp(noise, 120) * (0.25 * env(0, ph + 0.3, 1.0, 0.5))[:, None]
# sparse piano: A minor, falling
for tt0, n in ((0.4, 69), (1.95, 67), (3.9, 64), (5.3, 60), (7.2, 62), (9.4, 60), (11.75, 57)):
    piano(tt0, n, 0.09, 2.6, np.sin(n) * 0.3)
piano(S["hook"][2], 52, 0.07, 3.0)
mix += pad([45, 52, 57, 60, 64], S["hook"][2] - 0.2, fa + 1.0, 0.03, 1.0, 1.2, 1.2)
# "For good." -> shutter click then the floor drops out
sh = S["far"][2] + 0.15
m, tt = seg(sh, 0.05); mix[m] += (hp(noise[m], 2500) * np.exp(-tt / 0.006)[:, None]) * 0.6
m, tt = seg(sh + 0.07, 0.05); mix[m] += (hp(noise[m], 2500) * np.exp(-tt / 0.006)[:, None]) * 0.4
duck0 = 1 - 0.9 * np.clip((t - sh - 0.05) / 0.08, 0, 1) * np.clip((ph + 0.5 - t) / 0.5, 0, 1)
mix *= duck0[:, None]
# photo: thin high tone of tension, swelling into the held silence
m, tt = seg(ph, dt - ph)
tone = (np.sin(2 * np.pi * hz(88) * tt) + 0.5 * np.sin(2 * np.pi * hz(83) * tt)) * np.clip(tt / 1.5, 0, 1) * 0.018
mix[m] += tone[:, None]
mix += pad([53, 57, 60, 64], ph + 0.3, dt + 0.2, 0.018, 0.8, 1.5, 0.3)
riser(dt, 1.6, 0.05)
# dot: the release - warm major swell and a rising piano line
mix += pad([41, 48, 53, 57, 60, 65], dt - 0.05, en + 0.6, 0.06, 1.2, 1.6, 0.8)
mix += pad([60, 64, 67, 72], S["dot"][2] - 0.3, en + 0.6, 0.035, 1.6, 1.0, 0.8)
boom(dt - 0.02, 0.35, 36, 2.5)
for i, (tt0, n) in enumerate(((dt, 65), (dt + 0.6, 69), (dt + 1.2, 72), (S["dot"][1], 74), (S["dot"][1] + 0.6, 72), (S["dot"][1] + 1.2, 69),
                              (S["dot"][2], 77), (S["dot"][3], 76))):
    piano(tt0, n, 0.08 + 0.01 * (i > 5), 2.5, np.sin(i) * 0.4)
# end: everything falls away to one low note and the final heartbeat
mix *= (1 - 0.8 * np.clip((t - en) / 0.6, 0, 1))[:, None]
mix += pad([45, 52], en, CUT + 0.5, 0.04, 0.7, 0.4, 1.4)
piano(S["end"][1] + 0.1, 57, 0.08, 3.5)
thump(S["end"][1] + 0.6, 0.5)
fade = 1 - np.clip((t - (CUT - 1.3)) / 1.3, 0, 1)
mix *= fade[:, None]
mix /= np.abs(mix).max()
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.6
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
