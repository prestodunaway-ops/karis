# YouTube Short: "What If Betelgeuse Exploded?"

`betelgeuse-short.mp4`: 1080×1920 at 60 fps, about 37 s, with an AI voice-over (Kokoro `af_heart`), burned-in captions and a synthesized score with sound design (a reverse "suck" into the core collapse, the supernova blast, shimmering arpeggios under the night-sky reveal).

**The science:** Betelgeuse is the red supergiant at Orion's shoulder. Its radius is roughly 750 times the Sun's (about 3.5 AU), so in our Sun's place it would reach past Mars's orbit (1.5 AU) but not Jupiter's (5.2 AU). It is expected to end in a core-collapse supernova, probably within the next 100,000 years. The core collapses in under a second. The supernova would shine with roughly a billion or more solar luminosities. From Earth it would peak at around magnitude −10 to −12, comparable to the Moon: bright enough to cast shadows at night and stay visible in daylight for months. At about 550–700 light-years it is far outside the roughly 50 light-year range where a supernova could damage Earth's ozone layer.

## Upload kit
**Title:** What If Betelgeuse Exploded? 💥🌟 #shorts #space #science

**Description:** This red star in Orion is going to explode. When it does, you'll see it in broad daylight. 🌟💥 Would you want to see it? 👇
#space #betelgeuse #supernova #astronomy #science #whatif #orion #stars #universe #spacefacts

**Pinned comment:** "Betelgeuse could explode tomorrow... or in 100,000 years. Would you rather see it day or night? 👀"

## Rebuild
```bash
B=/tmp/betel; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.1
python3 render.py $B --stills 1,14,20       # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -c:a aac -b:a 192k -shortest betelgeuse-short.mp4
```
