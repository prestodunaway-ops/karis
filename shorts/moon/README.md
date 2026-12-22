# YouTube Short: "The Moon Is Leaving Us"

`moon-short.mp4` is **1440×2560 at 60 fps** and about 27 s long. It ends hard on "its last total eclipse", with no outro or question, so it loops straight back to the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Rendering:** the same ray-cast planet engine as the Saturn and Mars Shorts, with a procedural Moon (maria, craters, ray craters), Earth, tidal bulges, a 24-hour clock, a giant early Moon reflected in the ocean, and a procedural solar corona with a diamond ring.

**Facts:**
- Lunar laser ranging shows the Moon recedes about 3.8 cm per year.
- Tidal friction slows Earth's rotation, and that same friction pushes the Moon outward.
- About 70 million years ago, a day was about 23.5 hours (from growth rings in fossil shells).
- The young Moon orbited much closer and looked much larger in the sky.
- In about 600 million years the Moon will look too small to fully cover the Sun, so only annular eclipses will remain.

## Upload kit
**Title:** The Moon Is Leaving Us 🌙 #shorts #space #science

**Description:** The Moon drifts 3.8 cm farther away every year. It's slowing our days, it once looked huge, and one day it won't be able to cover the Sun.
#space #moon #eclipse #astronomy #science #spacefacts #universe #earth #solareclipse

## Rebuild
```bash
B=/tmp/moon; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 2.5,17,20.5     # previews
python3 music.py $B
python3 render.py $B                          # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 17 -maxrate 22M -bufsize 44M -pix_fmt yuv420p -t 27.25 -af afade=t=out:st=27.15:d=0.1 -c:a aac -b:a 192k -movflags +faststart moon-short.mp4
```
