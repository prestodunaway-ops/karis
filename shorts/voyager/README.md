# YouTube Short: "Voyager 1: The Farthest Thing Humans Ever Built"

`voyager-short.mp4` is **4K (2160×3840) at 60 fps** and about 22.8 s long. It follows `../RENDER_STANDARD.md`.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "drift past another star", with no outro or question, so it loops.

**Scenes:**
1. A vector-drawn Voyager: dish, decagonal bus, RTG and magnetometer booms.
2. A zoom out from the planets' orbits to Voyager's distance, with a counter to 24.9 billion km. Then a green light-speed signal crawls home ("signal delay 23 h").
3. A close-up with glowing RTGs: ≈200 watts and 69 KB of memory.
4. The spinning Golden Record with grooves, an etched label and a moving specular highlight.
5. The probe drifting toward a bright star: Gliese 445, in about 40,000 years.

**Facts:**
- Voyager 1 launched in 1977 and is the most distant human-made object. At the end of 2026 it is about 25 billion km away, roughly one light-day, so signals take about 23 h.
- Its RTGs now supply roughly 200–220 W.
- Each computer subsystem has about 69 KB of memory in total.
- The Golden Record holds greetings in 55 languages, about 90 minutes of music and sounds of Earth.
- In about 40,000 years Voyager 1 passes within about 1.6 light-years of the star Gliese 445.

## Upload kit
**Title:** The Farthest Thing Humans Ever Built 🛰️ #shorts #space #science

**Description:** Voyager 1 is 24+ billion km away. Its signals take nearly a full day to reach us, it runs on about 200 watts and 69 KB of memory, and it carries a golden record of Earth.
#space #voyager #voyager1 #nasa #astronomy #science #spacefacts #goldenrecord

## Rebuild
```bash
B=/tmp/voyager; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 2.8,8.5,13.5,18,22.3
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 22.8 voyager-short.mp4
```
