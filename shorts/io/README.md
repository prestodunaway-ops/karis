# YouTube Short: "Io: The Ground Has Tides Made of Rock"

`io-short.mp4` is **4K (2160×3840) at 60 fps** and about 23 s long. It follows `../RENDER_STANDARD.md`.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "like a tide made of rock", with no outro or question, so it loops.

**Scenes:**
1. Sulphur-yellow Io in front of Jupiter, with volcanic hotspots igniting.
2. A 400+ volcano counter, then a glowing lava lake with its crust cracking.
3. A blue umbrella plume erupting over Io's limb.
4. A lava fountain and lava river, with a counter to 1,600 °C and a bar comparison with Earth.
5. Io squeezed and stretched toward Jupiter, with a "ground moves 100 m" marker.

**Facts:**
- Io is the most volcanically active body known, with more than 400 active volcanoes. Loki Patera is a lava lake about 200 km across.
- Its volcanic plumes rise up to about 300–500 km. Pele and Tvashtar were imaged by Galileo and New Horizons.
- Io's lava reaches about 1,600 °C (ultramafic). Typical basaltic eruptions on Earth today reach about 1,100–1,200 °C.
- Jupiter's tides flex Io's solid surface by up to about 100 m.

## Upload kit
**Title:** Io Has Tides Made of ROCK 🌋 #shorts #space #science

**Description:** Jupiter's moon Io: 400+ active volcanoes, lava lakes, plumes 400 km high, lava hotter than anything on Earth, and solid ground that rises and falls 100 meters.
#space #io #jupiter #volcano #astronomy #science #spacefacts #solarsystem

## Rebuild
```bash
B=/tmp/io; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 2.5,10.2,18.5
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 22.9 io-short.mp4
```
