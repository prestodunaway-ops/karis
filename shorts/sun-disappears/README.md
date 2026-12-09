# YouTube Short: "What If the Sun Disappeared?"

`sun-disappears-short.mp4`: 1080×1920 at **60 fps**, twice the frame rate of the earlier Shorts, with 2× texture resolution and a high bitrate. About 41 s long, with an AI voice-over, captions and a synthesized score.

**The science:** sunlight and gravity both take about 8 min 20 s to reach Earth. The Moon shines only by reflected sunlight. The often-quoted estimates are about −18 °C after a week and about −73 °C after a year. Earth's internal heat keeps the deep ocean liquid under the ice, and ecosystems around hydrothermal vents don't depend on sunlight.

## Upload kit
**Title:** What If the Sun Disappeared Right Now? ☀️ #shorts

**Description:** You wouldn't notice for 8 minutes. Then the lights go out. ☀️➡️🌑 What should disappear next? 👇 #space #sun #science #astronomy #whatif #shorts

**Pinned comment:** "Moon next? Or should the Earth stop spinning? 👀"

## Rebuild
```bash
B=/tmp/sun; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.08
python3 render.py $B --stills 1,10,30
python3 music.py $B
python3 render.py $B            # resumable segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v copy -c:a aac -b:a 192k -shortest sun-disappears-short.mp4
```
