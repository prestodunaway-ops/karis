"""Generate the AI voice-over with Kokoro TTS and a timing file for captions/scenes."""
import json, sys, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
from script import LINES
try:
    from script import PAUSE
except ImportError:
    PAUSE = {}

model_dir, out_dir = sys.argv[1], sys.argv[2]
VOICE, SPEED = sys.argv[3] if len(sys.argv) > 3 else "af_heart", float(sys.argv[4]) if len(sys.argv) > 4 else 1.08
k = Kokoro(f"{model_dir}/kokoro.onnx", f"{model_dir}/voices.bin")
SR = 24000
audio, t, timeline = [], 0.35, []
audio.append(np.zeros(int(0.35 * SR), np.float32))
for li, (scene, text) in enumerate(LINES):
    clauses = [c.strip() for c in text.split("|")]
    if scene in PAUSE and li > 0 and LINES[li - 1][0] != scene:
        audio.append(np.zeros(int(PAUSE[scene] * SR), np.float32)); t += PAUSE[scene]
    line_start = t
    for ci, c in enumerate(clauses):
        s, sr = k.create(c, voice=VOICE, speed=SPEED, lang="en-us")
        # trim leading/trailing near-silence
        idx = np.where(np.abs(s) > 0.01)[0]
        s = s[max(idx[0] - 600, 0): idx[-1] + 1200]
        dur = len(s) / SR
        timeline.append({"line": li, "scene": scene, "text": c, "start": t, "end": t + dur})
        audio.append(s.astype(np.float32)); t += dur
        gap = 0.10 if ci < len(clauses) - 1 and not c.endswith((".", "?")) else 0.28
        if c.endswith("..."): gap = 0.55
        audio.append(np.zeros(int(gap * SR), np.float32)); t += gap
    t += 0.12; audio.append(np.zeros(int(0.12 * SR), np.float32))
tail = 1.6
audio.append(np.zeros(int(tail * SR), np.float32)); t += tail
a = np.concatenate(audio)
a = a / np.abs(a).max() * 0.89
sf.write(f"{out_dir}/voice.wav", a, SR)
json.dump({"duration": t, "clauses": timeline}, open(f"{out_dir}/timeline.json", "w"), indent=1)
print("duration", round(t, 2))
