# YouTube Short: "Apophis 2029: The Asteroid That Will Skim Earth"

`apophis-short.mp4` is **4K (2160×3840) at 60 fps** and about 23.7 s long. It follows `../RENDER_STANDARD.md`.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "god of chaos", with no outro or question, so it loops.

**Scenes:**
1. A tumbling, bilobed, cratered asteroid above Earth, then a glowing Eiffel Tower outline for scale.
2. A top-down view of Earth inside the geostationary satellite ring. The asteroid's bent path cuts inside the ring while a counter runs to 32,000 km.
3. A night sky over a dark horizon with town lights, where a naked-eye point of light streaks across.
4. The asteroid receding from Earth, then a green check mark: no impact for 100+ years.
5. Apophis lit blood-red over a low drone, for the god of chaos.

**Facts:**
- 99942 Apophis passes Earth on 13 April 2029 at about 32,000 km from the surface, inside the geostationary belt (about 35,800 km).
- It is about 340 m across. The Eiffel Tower is about 330 m tall.
- It will reach roughly magnitude 3, visible to the naked eye from Europe, Africa and western Asia (about 2 billion people, per NASA).
- In 2021 NASA ruled out any impact risk for at least 100 years.
- It is named after Apophis (Apep), the Egyptian serpent god of chaos.

## Upload kit
**Title:** This Asteroid Will Skim Past Earth in 2029 ☄️ #shorts #space #science

**Description:** On April 13, 2029, asteroid Apophis passes closer than our weather satellites: 32,000 km. About 2 billion people will see it with the naked eye.
#space #apophis #asteroid #earth #astronomy #science #spacefacts #nasa

## Rebuild
```bash
B=/tmp/apophis; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 5.5,11,17,22.5
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 23.7 apophis-short.mp4
```
