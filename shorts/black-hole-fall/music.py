"""Synthesise an ambient cinematic score + sound design, duck it under the voice, and mix."""
import sys, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
from common import load_timeline, scene_at, pulsar_flash

B = sys.argv[1]
SR = 48000
DUR, CL, SC = load_timeline(B)
N = int(DUR * SR) + SR
t = np.arange(N) / SR
rng = np.random.default_rng(1)
mix = np.zeros((N, 2))


def lp(x, f, o=2):
    return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x, axis=0)


def hp(x, f, o=2):
    return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x, axis=0)


def env(t0, t1, a=1.5, r=1.5):
    return np.clip((t - t0) / a, 0, 1) * np.clip((t1 - t) / r, 0, 1)


def pad(freqs, t0, t1, amp, bright=1.0):
    out = np.zeros((N, 2))
    e = env(t0, t1, 1.2, 1.5)
    m = e > 0
    for f in freqs:
        for ch, det in ((0, -0.18), (1, 0.21)):
            for h in range(1, 6):
                ph = rng.random() * 6.28
                out[m, ch] += np.sin(2 * np.pi * f * h * (1 + det / 100) * t[m] + ph) / h ** (1.6 / bright)
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * 0.13 * t)
    return out * (e * lfo * amp)[:, None]


def note(n):  # midi -> Hz
    return 440 * 2 ** ((n - 69) / 12)


S = {s["name"]: s for s in SC}
# chord plan (A minor-ish, epic): i - VI - III - VII ... then darkness
plan = [("bh_hook", [45, 52, 57, 60, 64]), ("warp", [41, 48, 57, 60, 65]), ("earth", [48, 55, 60, 64, 67]),
        ("saturn", [43, 50, 59, 62, 67]), ("pulsar", [40, 47, 55, 59, 64]), ("bh_near", [45, 52, 57, 60, 64]),
        ("bh_close", [41, 48, 53, 57, 60, 64]), ("dive", [38, 45, 50, 53, 57]), ("center", [33, 40]),
        ("outro", [45, 52, 57, 60, 64, 71])]
for name, notes in plan:
    s = S[name]
    mix += pad([note(n) for n in notes], s["start"] - 0.4, s["end"] + 1.2, 0.035, 1.3 if name != "center" else 0.6)

# sub drone throughout
mix += (np.sin(2 * np.pi * 55 * t) * 0.10 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t)) * env(0, DUR, 0.5, 2))[:, None]


def boom(t0, amp=0.9, f0=70, dec=1.6):
    m = t >= t0
    tt = t[m] - t0
    f = f0 * (1 + 2.5 * np.exp(-tt * 9))
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-tt / dec) * amp
    nz = lp(rng.normal(0, 1, m.sum()), 900) * np.exp(-tt / 0.25) * amp * 0.5
    mix[m] += (s + nz)[:, None]


def whoosh(t0, dur, amp=0.35, rise=True):
    m = (t >= t0) & (t < t0 + dur)
    tt = (t[m] - t0) / dur
    nz = rng.normal(0, 1, (m.sum(), 2))
    shape = tt ** 2 if rise else np.sin(np.pi * tt) ** 2
    # sweep via mixing a low and high band
    lo, hi = lp(nz, 600), hp(nz, 2500)
    mix[m] += (lo * (1 - tt[:, None]) + hi * tt[:, None]) * (shape * amp)[:, None]


boom(0.0, 0.8)
whoosh(S["warp"]["start"] - 0.6, 0.7, 0.4); boom(S["warp"]["start"], 0.6, 55)
whoosh(S["warp"]["start"], S["warp"]["end"] - S["warp"]["start"], 0.25, rise=False)
for n in ("earth", "saturn", "pulsar"):
    whoosh(S[n]["start"] - 0.35, 0.7, 0.22, rise=False)
# pulsar thumps synced to the beam sweeping the camera
ps = S["pulsar"]
tt = np.arange(ps["start"], ps["end"], 1 / 200)
fl = np.array([pulsar_flash(x - ps["start"]) for x in tt])
peaks = [tt[i] for i in range(1, len(fl) - 1) if fl[i] > fl[i - 1] and fl[i] >= fl[i + 1] and fl[i] > 0.3]
for p in peaks:
    boom(p, 0.35, 90, 0.25)
boom(S["bh_near"]["start"] + 0.1, 1.0, 45, 2.5)
# riser into the dive, impact, then silence of the center
dv = S["dive"]
whoosh(S["bh_close"]["start"] + 1.0, dv["start"] - S["bh_close"]["start"] - 1.0, 0.45)
boom(dv["start"], 1.0, 40, 3.0)
m = (t > dv["start"]) & (t < dv["end"])
mix[m] += (lp(rng.normal(0, 1, (m.sum(), 2)), 300) * 0.25 * ((t[m] - dv["start"]) / (dv["end"] - dv["start"]))[:, None])
mix[t >= S["center"]["start"]] *= np.clip((t[t >= S["center"]["start"]] - S["center"]["start"]) / 2.5, 0.25, 1)[:, None]
boom(S["outro"]["start"], 0.5, 60, 2.0)
mix *= env(0, DUR, 0.01, 1.5)[:, None]
mix = mix / np.abs(mix).max() * 0.9

v, vsr = sf.read(f"{B}/voice.wav")
v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:len(v)] = v[:N]
e = lp(np.abs(voice), 6)
duck = 1 - 0.55 * np.clip(e / 0.05, 0, 1)
out = mix * duck[:, None] * 0.42 + voice[:, None] * 1.0
out = out[:int(DUR * SR)]
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out, SR)
print("mixed", out.shape[0] / SR, "s;", len(peaks), "pulsar thumps")
