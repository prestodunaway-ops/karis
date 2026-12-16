# YouTube Short: "How Fast Are You Really Moving?"

`cosmic-speed-short.mp4`: 1080×1920 at 60 fps, about 37 s, with an AI voice-over (Kokoro `af_heart` at 1.04×), burned-in captions, live speed counters and a score that speeds up with each level (92 → 140 BPM, with the key rising each step). It ends on a live odometer of how far you've travelled since the video started.

**The science:** Earth's rotation carries the equator at about 1,037 mph. Earth orbits the Sun at about 67,000 mph (29.8 km/s). The Sun circles the Milky Way at about 220–230 km/s (roughly 500,000 mph), and one lap (a "galactic year") takes about 230 million years. Relative to the cosmic microwave background, the Milky Way moves at about 600 km/s (about 1.3 million mph, or 361 miles per second), so in about 30 s you cover roughly 11,000 miles. That's the odometer at the end.

## Upload kit
**Title:** How Fast Are You REALLY Moving? 🌍💨 #shorts #space #science

**Description:** You think you're sitting still... you're actually moving at over a million miles an hour. 🌌 Where do you think we're going? 👇
#space #universe #milkyway #galaxy #earth #science #astronomy #physics #spacefacts #mindblown

**Pinned comment:** "You traveled 10,000+ miles watching this. Where should we go next? 👀"

## Rebuild
```bash
B=/tmp/speed; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1,15,29       # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -c:a aac -b:a 192k -shortest cosmic-speed-short.mp4
```
