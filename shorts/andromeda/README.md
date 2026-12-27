# YouTube Short: "Andromeda Is Coming: Meet Milkdromeda"

`andromeda-short.mp4` is **4K (2160×3840) at 60 fps** and about 23 s long. It follows `../RENDER_STANDARD.md`.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "nicknamed Milkdromeda", with no outro or question, so it loops.

**Scenes:**
1. The tilted spiral of Andromeda filling the screen. The galaxies are procedural: log-spiral arms, dust lanes, HII knots and a star field.
2. Hyperspace-style star streaks with a 110 km/s counter, then the naked-eye smudge circled above a hilltop.
3. The Milky Way and Andromeda converge, with tidal swirl.
4. Two star populations stream through each other without touching.
5. The galaxies spiral together into one elliptical glow.

**Facts:**
- Andromeda is approaching the Milky Way at about 110 km/s, roughly 400,000 km/h.
- It is about 2.5 million light-years away and visible to the naked eye from dark sites.
- A collision or merger is expected in about 4–5 billion years. Recent Gaia/Hubble analyses give roughly even odds within 10 billion years, hence "may".
- Stars are so widely spaced that almost no direct star collisions would happen.
- "Milkdromeda" (or "Milkomeda") is the popular nickname for the merged galaxy.

## Upload kit
**Title:** Andromeda Is Coming for Us: Meet MILKDROMEDA 🌌 #shorts #space #science

**Description:** The Andromeda galaxy is closing in at 110 km/s. In 4–5 billion years it may merge with the Milky Way, but almost no stars would actually collide.
#space #andromeda #milkyway #galaxy #astronomy #science #spacefacts #universe

## Rebuild
```bash
B=/tmp/andromeda; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 2.5,8.5,13,22.5
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 23.3 andromeda-short.mp4
```
