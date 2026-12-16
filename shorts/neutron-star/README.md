# YouTube Short: "What If You Touched a Neutron Star?"

`neutron-star-short.mp4`: 1080×1920 at 60 fps, about 35 s, with an AI voice-over (Kokoro `af_heart` at a natural 1.04× pace), burned-in captions and a synthesized score with sound design (a spoon THUD, a falling whistle into an atomic blast, and a pulsar click train that speeds up into a 716 Hz buzz, the spin rate of the fastest known pulsar).

**The science:** a neutron star is about 20 km (12 miles) across but typically holds about 1.4 solar masses. Its density is about 4×10¹⁷ kg/m³, so a 5 mL teaspoon would weigh about 2 billion tonnes, roughly 5,000 Empire State Buildings at about 365,000 t each. Escape speed at the surface is about 0.6c (about 190,000 km/s), so a 7 g marshmallow would arrive with about 10¹⁴ J, roughly 30 kilotons or twice the Hiroshima bomb. The fastest known pulsar, PSR J1748−2446ad, spins 716 times a second. Surface "mountains" are thought to be under a millimetre high. A magnetar's field (about 10¹⁰–10¹¹ T) would erase magnetic-stripe cards from about halfway to the Moon (about 120,000 miles).

## Upload kit
**Title:** What If You Touched a Neutron Star? 🌟🤯 #shorts #space #science

**Description:** A star 12 miles wide that's heavier than the Sun. One teaspoon weighs billions of tons. 🤯 Would you get close to one? 👇
#space #neutronstar #pulsar #magnetar #astronomy #science #physics #whatif #universe #spacefacts

**Pinned comment:** "Which fact broke your brain: the teaspoon, the marshmallow, or the 1 mm mountains? 👀"

## Rebuild
```bash
B=/tmp/ns; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 1.04
python3 render.py $B --stills 1,7,14       # previews
python3 music.py $B
python3 render.py $B                        # resumable 60 fps segments -> video.mp4
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v libx264 -crf 18 -maxrate 16M -bufsize 32M -c:a aac -b:a 192k -shortest neutron-star-short.mp4
```
