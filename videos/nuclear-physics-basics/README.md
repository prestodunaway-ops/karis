# Nuclear Physics: The Very Basics (neon explainer)

`nuclear-physics-basics.mp4`: 1920×1080, 30 fps, 15:36, AI voice-over. Every frame is neon line art drawn in code.
`captions.srt`: upload this to YouTube as English subtitles.

- **Voice:** Kokoro-82M neural TTS (Apache-2.0), voice `af_heart`
- **Visuals:** `neon.py` (vector strokes plus bloom) and `scenes.py` (one animated scene per chapter, synced to each narrated sentence)
- **Music:** an original synth pad and arpeggio loop, ducked under the voice

## Upload kit
**Title:** Nuclear Physics: The Very Basics in 15 Minutes ⚛️

**Description:**
What's inside an atom's nucleus, what holds it together, why some nuclei fall apart, and how fission and fusion release more energy than anything else we know. No equations to memorize, just the ideas.

0:00 Introduction
0:30 Discovering the nucleus
1:09 How small is a nucleus?
1:49 Protons and neutrons
2:45 Isotopes
3:35 The strong force
4:51 Quarks and gluons
5:30 Mass defect and binding energy
6:23 The binding energy curve
7:10 The valley of stability
7:57 Alpha, beta and gamma decay
9:39 Half-life
10:50 Nuclear fission
12:20 Nuclear fusion
13:54 We are made of stardust
14:43 Recap

#physics #nuclearphysics #science #education #atom

**Tags:** nuclear physics, atom, nucleus, protons, neutrons, strong force, radioactivity, half-life, fission, fusion, binding energy, E=mc2, physics explained

## Rebuild
```bash
B=/tmp/nuke; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B      # voice.wav, timeline.json, captions.srt, chapters.txt
python3 render.py $B --stills 60,300,600    # preview frames
python3 music.py $B                         # mix.wav
python3 render.py $B                        # video.mp4 (~30 min on 4 cores)
ffmpeg -i $B/video.mp4 -i $B/mix.wav -c:v copy -c:a aac -b:a 160k -shortest nuclear-physics-basics.mp4
```
