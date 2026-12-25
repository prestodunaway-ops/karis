# YouTube Short: "Pluto and Charon Are Locked Together Forever"

`pluto-short.mp4` is **4K (2160×3840) at 60 fps** and about 24 s long. It follows `../RENDER_STANDARD.md`: about 1 hour of render time and a two-pass `veryslow` final encode.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "locked together, forever", with no outro or question, so it loops.

**Scenes:**
1. Pluto zooms in with its heart glowing.
2. A close-up of the nitrogen-ice convection cells churning.
3. Backlit water-ice mountains under layers of blue haze.
4. A size comparison with the Moon, then "PLANET" crossed out for "DWARF PLANET · 2006".
5. Pluto and Charon circle a centre of mass in empty space.
6. The two face each other, tidally locked, while the stars wheel behind them.

**Facts:**
- Sputnik Planitia, the western lobe of the "heart" (Tombaugh Regio), is a nitrogen-ice plain of about 1,000 × 800 km. That's larger than Texas.
- Its surface is made of convection cells that slowly overturn. The pattern was discovered by New Horizons in 2015.
- Pluto's mountains are water ice. Some are about 6 km tall (Tenzing Montes), taller than the Alps' highest peaks (Mont Blanc is 4.8 km).
- Pluto's diameter is 2,377 km. The Moon's is 3,474 km. The IAU reclassified Pluto as a dwarf planet in 2006.
- The Pluto–Charon barycentre lies about 2,100 km from Pluto's centre, outside Pluto, in open space.
- Pluto and Charon are mutually tidally locked, so each always shows the other the same face.

**Simplification:** the barycentre and orbit distances are not to scale. Their real separation would not fit on screen.

## Upload kit
**Title:** Pluto and Its Moon Are Locked Together FOREVER 🤍 #shorts #space #science

**Description:** A frozen heart bigger than Texas, mountains of solid water ice, a demotion in 2006, and a moon so big they orbit empty space.
#space #pluto #charon #dwarfplanet #astronomy #science #spacefacts #newhorizons #solarsystem

## Rebuild
```bash
B=/tmp/pluto; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 3,10.4,21     # previews
python3 music.py $B
python3 render.py $B                        # resumable 4K 60 fps segments -> video.mp4 (~45 min)
../encode_final.sh $B/video.mp4 $B/mix.wav 24.4 pluto-short.mp4   # two-pass veryslow (~17 min)
```
