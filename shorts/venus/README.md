# YouTube Short: "Venus: The Planet From Hell"

`venus-short.mp4` is 1080×1920 at 60 fps and about 30.4 s long. It ends hard on "we call it Earth's twin", with no outro or question, so it loops straight back to the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Visuals:** procedural Venus and Earth spheres, a dive through sulfuric-acid clouds with lightning, a glowing basalt surface with volcanoes and heat shimmer, a pressure crush with bubbles, and a Venera-style lander that loses its signal.
- **Sound:** an ominous score with thunder, a sizzle, a sub drone, clock ticks and a burst of static.

**Facts:**
- A sidereal day on Venus is about 243 Earth days, and its year is about 225 Earth days.
- It rotates retrograde, so the Sun rises in the west.
- The surface is about 460 °C. That is hotter than Mercury and above lead's melting point of 327 °C.
- Surface pressure is about 92 times Earth's, which is like being about 900 m underwater.
- Venera 13 (1982) survived 127 minutes on the surface.

## Upload kit
**Title:** Venus Is Worse Than You Think 🔥🪐 #shorts #space #science

**Description:** A day longer than a year, acid clouds, 460 °C and the pressure of 900 m of ocean. And we call it Earth's twin.
#space #venus #planets #astronomy #science #spacefacts #universe #solarsystem

## Rebuild
```bash
B=/tmp/venus; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1,8,24        # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 18 -maxrate 16M -bufsize 32M -t 30.35 -af afade=t=out:st=30.25:d=0.1 -c:a aac -b:a 192k -movflags +faststart venus-short.mp4
```
