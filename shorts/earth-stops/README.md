# YouTube Short: "What If Earth Stopped Spinning?"

`earth-stops-short.mp4`: 1080×1920 at 60 fps, about 40 s, with an AI voice-over, captions and a synthesized score with sound design.

**The science:** the equator moves at about 1,037 mph, faster than sound (about 767 mph), and most populated latitudes still exceed it. Simulations of a non-spinning Earth show the oceans migrating to the poles as the equatorial bulge relaxes, leaving one equatorial supercontinent. Without rotation, a solar day lasts a year: about 6 months of day and 6 months of night. In reality, Earth's day lengthens by roughly 1.7 to 2.3 ms per century.

## Upload kit
**Title:** What If Earth Stopped Spinning? 🌍💥 #shorts #space #science

**Description:** You're moving at 1,000 mph right now. If Earth suddenly stopped... you wouldn't. 🌍💨 Would you survive the first second? 👇
#space #earth #science #whatif #physics #astronomy #planet #sciencefacts #spacefacts #universe

**Pinned comment:** "Which would you rather survive: the winds, the floods, or the 6-month night? 👀"

## Rebuild
```bash
B=/tmp/earth; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.1
python3 render.py $B --stills 1,7,20       # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -c:a aac -b:a 192k -shortest earth-stops-short.mp4
```
