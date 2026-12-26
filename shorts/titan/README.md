# YouTube Short: "On Titan You Could FLY"

`titan-short.mp4` is **4K (2160×3840) at 60 fps** and about 25 s long. It follows `../RENDER_STANDARD.md`: about 1 hour of render time and a two-pass `veryslow` final encode.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "you could fly with wings strapped to your arms", with no outro or question, so it loops.

**Scenes:**
1. Hazy orange Titan, with its detached blue haze layer, in front of Saturn.
2. Methane rain falling on a methane lake under an orange sky.
3. Huygens descending under its parachute through the haze, then touching down among rounded ice pebbles.
4. NASA's Dragonfly octocopter flying over the dunes.
5. A person gliding over a methane lake on strapped-on wings.

**Facts:**
- Titan is the only moon with a thick atmosphere. The surface pressure is about 1.45 times Earth's.
- Titan has a methane cycle: rain, rivers and lakes or seas (Kraken Mare, Ligeia Mare) of liquid methane and ethane. The surface is about −179 °C.
- ESA's Huygens probe, carried by Cassini, landed on 14 January 2005. It's the most distant landing ever made.
- NASA's Dragonfly is a nuclear-powered (RTG) rotorcraft due to launch in 2028.
- Titan's surface gravity is about 14% of Earth's, and its air is about 4× denser. Human-powered flight with strapped-on wings would be possible.

## Upload kit
**Title:** On Titan, You Could FLY With Strapped-On Wings 🪽 #shorts #space #science

**Description:** Saturn's moon Titan: a sky thicker than Earth's, methane rain and lakes at −179 °C, the farthest landing ever, and a nuclear drone on the way.
#space #titan #saturn #astronomy #science #spacefacts #huygens #dragonfly #nasa

## Rebuild
```bash
B=/tmp/titan; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 4.6,12.5,21     # previews
python3 music.py $B
python3 render.py $B                          # resumable 4K 60 fps segments -> video.mp4 (~45 min)
../encode_final.sh $B/video.mp4 $B/mix.wav 24.8 titan-short.mp4   # two-pass veryslow (~18 min)
```
