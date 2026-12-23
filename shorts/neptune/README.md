# YouTube Short: "Neptune Has Only Finished One Orbit"

`neptune-short.mp4` is **1440×2560 at 60 fps** and about 25 s long. It ends hard on "just one trip around the Sun", with no outro or question, so it loops straight back to the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Rendering:** the same ray-cast planet engine as the Saturn, Mars and Moon Shorts. Neptune has azure bands, a Great Dark Spot, cirrus streaks, faint rings and differential cloud rotation.

**Scenes:**
1. Equations and a targeting reticle: Neptune appears where the math said it would be.
2. Wind streaks race past at 2,100 km/h.
3. A thin crescent lit by a tiny, distant Sun.
4. Diamond rain falls inside the planet.
5. Triton orbits backwards and spirals inward.
6. A full orbit around the Sun while a counter runs from 1846 to 2011.

**Facts:**
- Urbain Le Verrier predicted Neptune's position from irregularities in Uranus's orbit, and Johann Galle found it in 1846 within about 1° of the prediction.
- Neptune's winds reach about 2,100 km/h, the fastest measured in the solar system.
- At about 30 AU, sunlight is about 1/900 as bright as at Earth.
- Diamond rain in ice giants is a hypothesis supported by lab experiments (hence "may").
- Triton orbits retrograde and is slowly spiralling inward through tidal decay.
- Neptune's year is about 165 Earth years. It completed its first full orbit since discovery in 2011.

## Upload kit
**Title:** Neptune Has Only Finished ONE Orbit 🔵 #shorts #space #science

**Description:** Found with math before anyone saw it. Supersonic winds, diamond rain and a moon going backwards. And since 1846 it's gone around the Sun just once.
#space #neptune #planets #astronomy #science #spacefacts #universe #solarsystem #triton

## Rebuild
```bash
B=/tmp/neptune; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 3,10.5,15.8     # previews
python3 music.py $B
python3 render.py $B                          # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 17 -maxrate 22M -bufsize 44M -pix_fmt yuv420p -t 25.3 -af afade=t=out:st=25.2:d=0.1 -c:a aac -b:a 192k -movflags +faststart neptune-short.mp4
```
