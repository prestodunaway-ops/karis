"""Kokoro TTS narration -> voice.wav, timeline.json (sentence beats), captions.srt, chapters.txt"""
import json, sys, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from script import SECTIONS
model_dir, out = sys.argv[1], sys.argv[2]
VOICE, SPEED = "af_heart", float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
k = Kokoro(f"{model_dir}/kokoro.onnx", f"{model_dir}/voices.bin")
SR = 24000
chunks, t, secs = [np.zeros(int(1.2 * SR), np.float32)], 1.2, []
def add(x):
    global t
    chunks.append(x.astype(np.float32)); t += len(x) / SR
for si, (sid, title, sents) in enumerate(SECTIONS):
    sec = {"id": sid, "title": title, "start": t - (0.6 if si else 1.2), "beats": []}
    for s in sents:
        a, _ = k.create(s, voice=VOICE, speed=SPEED, lang="en-us")
        nz = np.where(np.abs(a) > 0.01)[0]; a = a[max(nz[0] - 600, 0): nz[-1] + 1500]
        sec["beats"].append({"text": s, "start": t, "end": t + len(a) / SR})
        add(a); add(np.zeros(int(0.45 * SR), np.float32))
    add(np.zeros(int(1.3 * SR), np.float32))
    secs.append(sec)
add(np.zeros(int(1.5 * SR), np.float32))
for i, s in enumerate(secs):
    s["end"] = secs[i + 1]["start"] if i + 1 < len(secs) else t
a = np.concatenate(chunks); a = a / np.abs(a).max() * 0.89
sf.write(f"{out}/voice.wav", a, SR)
json.dump({"duration": t, "sections": secs}, open(f"{out}/timeline.json", "w"), indent=1)
def ts(x): return f"{int(x//3600):02d}:{int(x%3600//60):02d}:{int(x%60):02d},{int(x%1*1000):03d}"
n = 0; srt = []
for s in secs:
    for b in s["beats"]:
        n += 1; srt.append(f"{n}\n{ts(b['start'])} --> {ts(b['end'])}\n{b['text']}\n")
open(f"{out}/captions.srt", "w").write("\n".join(srt))
open(f"{out}/chapters.txt", "w").write("\n".join(
    f"{int(max(0,s['start'])//60)}:{int(max(0,s['start'])%60):02d} {s['title']}" if i else f"0:00 {s['title']}" for i, s in enumerate(secs)))
print("duration", round(t, 1), "s =", round(t / 60, 2), "min")
