# YouTube Short: "On Mercury the Sun Goes BACKWARDS"

`mercury-short.mp4` is **4K (2160×3840) at 60 fps** and about 22 s long. It follows `../RENDER_STANDARD.md`.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "goes backwards in the sky", with no outro or question, so it loops.

**Scenes:**
1. Cratered Mercury next to a huge Sun, with dials showing 1 year = 88 days and 1 day = 176 days.
2. A glowing hot day side against a blue night side, with counters for 430 °C and −180 °C.
3. A polar crater in permanent shadow, with ice glinting.
4. Mercury shrinking inside a dashed outline of its old size, with a cutaway of its giant cooling iron core.
5. A sunrise over the cratered horizon where the Sun rises, stops and sinks back.

**Facts:**
- A Mercury solar day (sunrise to sunrise) lasts about 176 Earth days. Its year lasts 88 days.
- Surface temperatures reach about 430 °C by day and fall to about −180 °C at night.
- MESSENGER confirmed water ice in permanently shadowed polar craters.
- Mercury has contracted by up to about 7 km in radius as its core cooled. Lobate scarps record the shrinking. The iron core spans about 85% of the planet's radius.
- Near perihelion, Mercury's orbital speed briefly outpaces its spin. From some longitudes the Sun rises, stops, moves backwards, then continues.

## Upload kit
**Title:** On Mercury, the Sun Goes BACKWARDS ☀️ #shorts #space #science

**Description:** A day longer than its year, 430 °C days and −180 °C nights, ice in craters, a shrinking planet, and a Sun that stops and reverses in the sky.
#space #mercury #planets #astronomy #science #spacefacts #solarsystem #sun

## Rebuild
```bash
B=/tmp/mercury; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 3,8,12.5,16,21.2
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 21.7 mercury-short.mp4
```
