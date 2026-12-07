# YouTube Short: "What If You Fell Into a Black Hole?"

`black-hole-short.mp4`: 1080×1920, 30 fps, 55.9 s, AI voice-over, burned-in captions, original score.

Everything is generated from code: there's no stock footage and no licensed music.
- **Voice:** Kokoro-82M neural TTS (Apache-2.0), voice `af_heart`
- **Visuals:** a ray-traced Schwarzschild black hole with gravitational lensing, Doppler beaming, a photon ring and a spinning accretion disk; a warp jump; procedural Earth, Saturn and pulsar
- **Audio:** a synthesized ambient score with sound design (booms, risers, pulsar thumps synced to the beam), ducked under the voice

## Upload kit
**Title:** What If You Fell Into a Black Hole? 🕳️ #shorts

**Description:**
You have under a minute before you fall into a black hole. Past Earth, past Saturn, past a neutron star, and then over the edge. 🌌
Would you go in? 👇
#space #blackhole #astronomy #science #universe #shorts

**Pinned comment idea:** "Would you jump in if you knew you'd find out what's at the center? 🕳️"

**Tips:** Post between 2 and 5 pm in your viewers' time zone. The ending fades to black, and the opening starts on the black hole, so it loops cleanly, which boosts rewatch rate.

## Rebuild
```bash
pip install kokoro-onnx soundfile opencv-python-headless scipy
# model files: kokoro-v1.0.onnx + voices-v1.0.bin from github.com/thewh1teagle/kokoro-onnx releases
B=/tmp/build; mkdir -p $B
python3 voice.py <model_dir> $B        # voice.wav + timeline.json  (edit lines in script.py)
python3 render.py $B --stills 1,20,40  # preview frames
python3 music.py $B                    # score + mix
python3 render.py $B                   # full video (~6 min on 4 cores)
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 25 -c:a aac -b:a 192k -shortest black-hole-short.mp4
```
