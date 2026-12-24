# YouTube Short: "Uranus Rolls Around the Sun Sideways"

`uranus-short.mp4` is **4K (2160×3840) at 60 fps** and about 27 s long. It ends hard on "like a bowling ball", with no outro or question, so it loops straight back to the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Rendering:** the same ray-cast planet engine as the other planet Shorts. Uranus is pale cyan with a polar hood and its narrow dark rings, and tips over to 98°.

**Scenes:**
1. The tip-over.
2. A 42-year day turning into a 42-year night as the Sun swings across.
3. A frost overlay creeps in from the edges while the temperature counts down to −224 °C.
4. Hydrogen-sulfide clouds with "stink" lines.
5. An Earth-sized impactor hits, with a flash, a shockwave and debris, and knocks Uranus over.
6. Uranus rolls around the Sun on its side.

**Facts:**
- Uranus's axial tilt is about 98°.
- Its 84-year orbit gives each pole about 42 years of continuous daylight, then about 42 years of night.
- Voyager 2 measured cloud-top temperatures down to about −224 °C, the coldest of any planet.
- Hydrogen sulfide was detected in its upper clouds in 2018.
- The leading explanation for the tilt is a giant impact (or several) with an Earth-sized body.

## Upload kit
**Title:** Uranus Is Rolling Around the Sun SIDEWAYS 🎳 #shorts #space #science

**Description:** Tipped on its side: 42-year nights, −224 °C, clouds that smell like rotten eggs, and an ancient Earth-sized impact that knocked it over.
#space #uranus #planets #astronomy #science #spacefacts #universe #solarsystem

## Rebuild
```bash
B=/tmp/uranus; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 2.6,12.5,20.6     # previews
python3 music.py $B
python3 render.py $B                            # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 16 -maxrate 26M -bufsize 52M -pix_fmt yuv420p -t 26.95 -af afade=t=out:st=26.85:d=0.1 -c:a aac -b:a 192k -movflags +faststart uranus-short.mp4
```
