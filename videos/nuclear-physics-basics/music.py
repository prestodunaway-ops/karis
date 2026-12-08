"""Soft synthwave bed (32 s loop, tiled) ducked under the narration -> mix.wav"""
import sys, json, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
B = sys.argv[1]; SR = 44100
dur = json.load(open(f"{B}/timeline.json"))["duration"]
rng = np.random.default_rng(2)
def hz(n): return 440 * 2 ** ((n - 69) / 12)
LOOP = 32.0; n = int(LOOP * SR); t = np.arange(n) / SR
loop = np.zeros((n, 2))
chords = [[45, 52, 57, 60, 64], [41, 48, 53, 57, 60], [48, 55, 60, 64, 67], [43, 50, 55, 59, 62]]
for ci, ch in enumerate(chords):
    t0 = ci * 8.0
    env = np.clip((t - t0) / 1.5, 0, 1) * np.clip((t0 + 9.5 - t) / 1.5, 0, 1)
    env = np.maximum(env, np.clip((t + LOOP - t0) / 1.5, 0, 1) * np.clip((t0 + 9.5 - t - LOOP) / 1.5, 0, 1))
    for f in [hz(x) for x in ch]:
        for c, det in ((0, -0.0015), (1, 0.0017)):
            ph = rng.random() * 6.28
            loop[:, c] += env * sum(np.sin(2 * np.pi * f * h * (1 + det) * t + ph * h) / h ** 1.7 for h in range(1, 5))
    # gentle arpeggio
    for k in range(16):
        ta = t0 + k * 0.5
        f = hz(ch[[2, 3, 4, 3][k % 4]] + 12)
        m = (t >= ta) & (t < ta + 0.5)
        tt = t[m] - ta
        loop[m] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 6) * 0.35)[:, None] * [0.8, 1.0][k % 2]
loop += (np.sin(2 * np.pi * hz(33) * t) * 0.6)[:, None]
loop = sosfilt(butter(2, 2500, "low", fs=SR, output="sos"), loop, axis=0)
N = int(dur * SR)
mus = np.tile(loop, (int(np.ceil(N / n)) + 1, 1))[:N]
mus /= np.abs(mus).max()
tt = np.arange(N) / SR
mus *= (np.clip(tt / 3, 0, 1) * np.clip((dur - tt) / 4, 0, 1))[:, None]
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
env = sosfilt(butter(1, 3, "low", fs=SR, output="sos"), np.abs(voice))
duck = 1 - 0.5 * np.clip(env / 0.04, 0, 1)
out = voice[:, None] + mus * duck[:, None] * 0.11
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR)
print("mix", round(N / SR, 1))
