# YouTube Short: "What If You Fell Into Jupiter?"

`jupiter-fall-short.mp4`: 1080×1920 at 60 fps, about 37 s, with an AI voice-over (Kokoro `af_heart`), burned-in captions and a synthesized score with sound design (fire roar, thunder synced to every lightning flash, pressure groans, electric arcs).

**The science:** Jupiter has no solid surface. An object falling from far away hits the atmosphere near Jupiter's escape velocity, about 60 km/s (134,000 mph). The upper clouds are ammonia ice, jet-stream winds reach about 400 mph, and Juno has seen "superbolts" far more powerful than typical lightning on Earth. Sunlight fades within a few hundred kilometres. Pressure climbs past that of Earth's deepest ocean (about 1,000 bar). Thousands of kilometres down, hydrogen becomes an electrically conducting liquid metal, with temperatures estimated at up to about 20,000 °C toward the centre. The Sun's surface is about 5,500 °C.

## Upload kit
**Title:** What If You Fell Into Jupiter? 🪐😱 #shorts #space #science

**Description:** There's no ground on Jupiter... so what happens if you jump in? 🪐🔥⚡ Would you jump? 👇
#space #jupiter #science #whatif #astronomy #planets #nasa #spacefacts #universe #physics

**Pinned comment:** "At what point would YOU give up: the fireball, the superbolts, or the crushing dark? 👀"

## Rebuild
```bash
B=/tmp/jup; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.1
python3 render.py $B --stills 1,12,30       # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -c:a aac -b:a 192k -shortest jupiter-fall-short.mp4
```
