# YouTube Short: "Mars Will Get Rings"

`mars-short.mp4` is **1440×2560 at 60 fps** and about 23 s long. It ends hard on "and Mars will get rings", with no outro or question, so it loops straight back to the blue sunset at the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Rendering:** Mars is ray-cast per pixel with the same engine as the Saturn Short. Its procedural albedo map has dark regions, craters, the Tharsis volcanoes, Olympus Mons, Valles Marineris and polar caps.

**Scenes:**
1. A blue Martian sunset over dusty terrain.
2. Olympus Mons rises beside Everest in a cross-section (heights to scale, vertical exaggeration for clarity).
3. Valles Marineris lights up across the globe.
4. A dust storm spreads until it covers the planet.
5. Phobos spirals inward on a decaying orbit.
6. Phobos is torn apart, and its debris spreads into a ring.

**Facts:**
- Martian sunsets look blue because fine dust scatters blue light forward, around the Sun.
- Olympus Mons is about 21.9 km high (from its base, about 22 km). Everest is 8.85 km, so Olympus Mons is roughly 2.5 times taller.
- Valles Marineris is about 4,000 km long, close to the width of the contiguous US (about 4,500 km), and up to 7 km deep.
- Global dust storms (for example in 2018) can cover the whole planet for months.
- Phobos's orbit shrinks by about 1.8 m per century. In roughly 30–50 million years it is expected to be torn apart by tides and could form a ring.

## Upload kit
**Title:** Mars Is Getting Rings 🔴🪐 #shorts #space #science

**Description:** Blue sunsets, a volcano 2.5 times taller than Everest, a canyon as long as the US is wide, storms that swallow the whole planet, and a moon that's falling in.
#space #mars #planets #astronomy #science #spacefacts #universe #solarsystem #phobos

## Rebuild
```bash
B=/tmp/mars; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1.8,6.5,20     # previews
python3 music.py $B
python3 render.py $B                         # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 17 -maxrate 22M -bufsize 44M -pix_fmt yuv420p -t 23.25 -af afade=t=out:st=23.15:d=0.1 -c:a aac -b:a 192k -movflags +faststart mars-short.mp4
```
