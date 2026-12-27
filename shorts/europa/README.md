# YouTube Short: "Something Could Be Swimming Under Europa's Ice"

`europa-short.mp4` is **4K (2160×3840) at 60 fps** and about 24 s long. It follows `../RENDER_STANDARD.md`: about 1 hour of render time and a two-pass `veryslow` final encode.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Ending:** it ends hard on "if anything is swimming down there", with no outro or question, so it loops.

**Scenes:**
1. Europa in front of Jupiter, with a cutaway that opens to show the ice shell, the ocean, the rock and the core.
2. Earth and Europa to scale, with a sphere of all Earth's water next to a sphere of Europa's ocean.
3. Tidal heating: a pulsing, squeezed cross-section of Europa, warming from the inside.
4. A water plume erupting from the icy surface, with Jupiter on the horizon.
5. The Europa Clipper flyby, then a dive under the ice, where a dim shape glides past.

**Facts:**
- Europa's subsurface saltwater ocean is estimated to hold about 2–3× the water of all Earth's oceans.
- Tidal flexing from Jupiter, through Europa's eccentric orbit, keeps the ocean liquid.
- Hubble observations (2012 and 2016) found possible water plumes up to about 200 km high. They are not yet confirmed, hence "may have".
- NASA's Europa Clipper launched in October 2024 and arrives at Jupiter in 2030.
- The creature is illustrative only. No life has been detected.

## Upload kit
**Title:** Something Could Be Swimming Under Europa's Ice 🌊 #shorts #space #science

**Description:** Jupiter's moon Europa hides an ocean with twice Earth's water, kept liquid by Jupiter's squeeze. Possible plumes 200 km high, and NASA's Europa Clipper arrives in 2030.
#space #europa #jupiter #ocean #astronomy #science #spacefacts #nasa #alienlife

## Rebuild
```bash
B=/tmp/europa; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 3.4,9.5,21.8     # previews
python3 music.py $B
python3 render.py $B                           # resumable 4K 60 fps segments -> video.mp4 (~45 min)
../encode_final.sh $B/video.mp4 $B/mix.wav 23.8 europa-short.mp4   # two-pass veryslow (~17 min)
```
