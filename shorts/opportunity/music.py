"""Score + sound design for 'Opportunity' (built for emotional tension: heartbeat, held silence, swell, release), ducked under the voice -> mix.wav"""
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
CUT = 25.6
def piano(t0, note, amp=0.1, dec=2.2, pan=0.0):
    m, tt = seg(t0, dec * 4); f = hz(note)
    s = sum(np.sin(2 * np.pi * f * h * tt + h) * np.exp(-tt * h ** 0.7 / dec) / h ** 1.6 for h in range(1, 7))
    s *= np.clip(tt / 0.006, 0, 1)
    mix[m, 0] += s * amp * (1 - pan); mix[m, 1] += s * amp * (1 + pan)
def beep(t0, amp, f=1320, dur=0.09):
    m, tt = seg(t0, dur * 3)
    mix[m] += (np.sin(2 * np.pi * f * tt) * np.exp(-tt / dur) * np.clip(tt / 0.003, 0, 1) * amp)[:, None]
hk, st, la, wa, en = (ST[n] for n in ("hook", "storm", "last", "wait", "end"))
# hook: tender, nostalgic piano over a warm pad (C major / A minor)
mix += pad([48, 55, 60, 64], 0, st + 0.8, 0.045, 0.9, 1.5, 1.0)
for tt0, n in ((0.4, 64), (1.3, 67), (2.2, 72), (2.95, 71), (4.3, 69), (5.0, 67)):
    piano(tt0, n, 0.085, 2.6, np.sin(n) * 0.3)
piano(S["hook"][2], 45, 0.07, 3.2)
# storm: wind rises, drone with a dissonant rub, the warmth drains away
m, tt = seg(st - 0.5, la - st + 1.0)
w = bp(noise[m], 150, 1400) * ((np.clip(tt / 3.0, 0, 1) ** 1.5) * (0.18 + 0.05 * np.sin(tt * 1.7)))[:, None]
mix[m] += w
mix += pad([40, 41, 47], st, wa, 0.025, 0.6, 2.0, 0.8)
boom(S["storm"][1], 0.12, 34, 2.5)
# last: telemetry beeps in step with the pulse line, fading; then a flat tone and silence
L = S["last"]
tb = la + 0.3; i = 0
while tb < L[3]:
    beep(tb, 0.09 * (1 - 0.6 * (tb - la) / (L[3] - la)))
    tb += 0.91; i += 1
m, tt = seg(L[3] + 0.2, wa - L[3] - 0.2)
mix[m] += (np.sin(2 * np.pi * 1320 * tt) * 0.04 * np.clip(tt / 0.05, 0, 1) * np.clip((wa - L[3] - 0.2 - tt) / 0.15, 0, 1))[:, None]
# wait: pings into the dark, nobody answers; a cold pad
mix += pad([45, 52, 57, 59], wa - 0.2, en + 0.5, 0.03, 0.8, 1.2, 0.8)
for k in range(8):
    tp = wa + k * 0.46 * (k < 6) + (k >= 6) * (wa + 2.29 - wa + (k - 6) * 0.46)
    tp = wa + k * 0.55
    if tp > en - 0.3:
        break
    m, tt = seg(tp, 1.5)
    png = np.sin(2 * np.pi * 880 * tt) * np.exp(-tt / 0.35) * 0.05
    mix[m, 0] += png; mix[m, 1] += np.roll(png, 900)
# end: the love song - a gentle music-box melody, warm and quiet
mix *= (1 - 0.6 * np.clip((t - en) / 0.5, 0, 1))[:, None]
mix += pad([53, 60, 65, 69], en, CUT + 0.5, 0.04, 1.1, 1.0, 1.2)
mel = [(0, 77), (0.45, 76), (0.9, 74), (1.35, 72), (2.1, 74), (2.55, 72), (3.0, 69), (3.75, 72), (4.3, 65)]
for dt_, n in mel:
    piano(S["end"][1] - 0.2 + dt_, n, 0.05, 1.6, 0.3 * np.sin(n))
fade = 1 - np.clip((t - (CUT - 1.3)) / 1.3, 0, 1)
mix *= fade[:, None]
mix /= np.abs(mix).max()
v, vsr = sf.read(f"{B}/voice.wav"); v = resample_poly(v, SR, vsr)
voice = np.zeros(N); voice[:min(N, len(v))] = v[:N]
e = lp(np.abs(voice), 6); duck = 1 - 0.5 * np.clip(e / 0.05, 0, 1)
out = voice[:, None] + mix * duck[:, None] * 0.42
out = out / np.abs(out).max() * 0.95
sf.write(f"{B}/mix.wav", out.astype(np.float32), SR); print("mixed", DUR)
