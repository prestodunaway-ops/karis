# YouTube Short: "Voyager's Last Look at Home" (Pale Blue Dot)

`pale-dot-short.mp4` is **4K (2160×3840) at 60 fps** and about 27.3 s long. It follows `../RENDER_STANDARD.md`.

This one is built to be *felt*, not just watched:
- **Voice:** slower narration (Kokoro `af_heart` at 0.96×) with real pauses, including a held 0.8 s silence before the emotional turn (`PAUSE` in `script.py`).
- **Score:**
  - A heartbeat runs through the opening, and the picture pulses with it.
  - Then a minor drone with a dissonant rub, and falling piano notes.
  - On "For good." a shutter click and the sound drops out.
  - A thin high tone builds tension over the photo.
  - On "Everyone you've ever loved" it releases into a warm major swell with a rising piano line.
  - At the end everything falls away to one low note and a last heartbeat.
- **Picture:**
  - The probe turns around to face home.
  - A camera viewfinder with a blinking REC light and a battery that drains to red.
  - A flash as the last frame is taken.
  - The scattered-sunlight frame where Earth is 0.12 pixel, then a slow push into the dot until it becomes Earth.
  - The probe's light dies and the picture fades to black so the Short loops.
- **Captions:** they fade in softly instead of popping, with warm highlights. There is no closing question or call to action.

**Facts:**
- On 14 Feb 1990, Voyager 1 took the "Family Portrait", including the Pale Blue Dot image, from about 6 billion km.
- Earth fills about 0.12 pixel in that frame.
- The cameras were switched off shortly afterwards to save power and memory, and they have never been used again.

## Upload kit
**Title:** Voyager Turned Around for One Last Look at Home 🌍 #shorts #space #science

**Description:** In 1990, Voyager 1, six billion kilometers from Earth, turned its camera back toward home one last time. In that final picture, Earth is smaller than a single pixel.
#space #voyager #palebluedot #earth #nasa #astronomy #science #spacefacts

## Rebuild
```bash
B=/tmp/pale-dot; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 0.96
python3 render.py $B --stills 5.5,12.5,16.8,22.5,26.6
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 27.3 pale-dot-short.mp4
```
