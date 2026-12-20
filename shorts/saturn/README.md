# YouTube Short: "Saturn's Rings Won't Last"

`saturn-short.mp4` is **1440×2560 at 60 fps** and about 30 s long. It uses a higher resolution and bitrate than the earlier Shorts, so YouTube serves it with its higher-quality encode. It ends hard on "in the moment they're here", with no outro or question, so it loops straight back to the start.

- **Voice-over:** AI voice (Kokoro `af_heart` at 1.04×) with burned-in captions.
- **Saturn rendering:** Saturn is ray-cast per pixel:
  - the ring plane is intersected at the right tilt
  - the rings cast their shadow on the planet, and the planet shadows the rings
  - the radial ring profile includes the C, B and A rings, the Cassini Division, the Encke Gap and the F ring
  - an edge-on hairline shows how thin the rings are
  - the north pole has a hexagon jet stream around a central vortex

**Scenes:**
1. Saturn floats in an ocean.
2. The rings turn edge-on until they almost vanish.
3. The camera flies through ice chunks.
4. A top-down view of the polar hexagon with two Earths for scale.
5. Ring rain falls along magnetic field lines.
6. The rings dissolve from the inside out.
7. The rings snap back.

**Facts:**
- Mean density is 0.69 g/cm³, less than water's 1.00.
- The main rings span about 280,000 km, but are typically about 10 m thick.
- Ring particles are almost pure water ice, from dust and sand-sized grains to boulders several meters across.
- The north-pole hexagon is about 29,000 km across, more than twice Earth's 12,742 km diameter.
- Ring material falls into Saturn ("ring rain"). Estimates give the rings roughly 100–300 million years.

## Upload kit
**Title:** Saturn's Rings Are Disappearing 🪐 #shorts #space #science

**Description:** Saturn could float in water, its rings are only about 10 m thick, and they're slowly raining down into the planet. We just happen to be here at the right time.
#space #saturn #planets #astronomy #science #spacefacts #universe #solarsystem #nasa

## Rebuild
```bash
B=/tmp/saturn; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1,9.8,17     # previews
python3 music.py $B
python3 render.py $B                       # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -map 0:v -map 1:a -c:v libx264 -preset slow -crf 17 -maxrate 22M -bufsize 44M -pix_fmt yuv420p -t 29.95 -af afade=t=out:st=29.85:d=0.1 -c:a aac -b:a 192k -movflags +faststart saturn-short.mp4
```
