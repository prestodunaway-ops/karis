# YouTube Short: "How Small Is Earth Really?"

`size-compare-short.mp4`: 1080×1920 at 60 fps, 34.2 s (it ends on the punchline with no outro question, so it loops straight back to the start), with an AI voice-over (Kokoro `af_heart` at 1.04×), burned-in captions and a score that climbs in key with every reveal, then drops to a single note when Earth disappears.

**The scale (radii):** Earth = 1. Jupiter = 11.2 Earths (about 1,321 Earths by volume). Sun = 109 Earths (about 1.3 million by volume). Sirius A = 1.71 Suns. Arcturus = about 25 Suns. Betelgeuse = about 750 Suns (estimates vary with distance). Stephenson 2-18 = about 2,150 Suns (about 10 AU), so in the Sun's place its surface would lie beyond Jupiter's orbit (5.2 AU). On the final frame Earth would be about 0.001 pixels wide.

## Upload kit
**Title:** How Small Is Earth REALLY? 🌍➡️🌟 #shorts #space #science

**Description:** From Earth to one of the biggest stars ever found. By the end, you can't even see us. 🤯
#space #universe #stars #sizecomparison #astronomy #science #sun #betelgeuse #earth #spacefacts

**Pinned comment:** "Earth ended up 0.001 pixels wide 😳 Which star shocked you most?"

## Rebuild
```bash
B=/tmp/size; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1,8,24        # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -t 34.2 -af afade=t=out:st=34.1:d=0.1 -c:a aac -b:a 192k size-compare-short.mp4   # cut before the outro
```
