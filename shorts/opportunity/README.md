# YouTube Short: "It Never Answered" (Opportunity rover)

`opportunity-short.mp4` is **4K (2160×3840) at 60 fps** and about 25.6 s long. It follows `../RENDER_STANDARD.md`. It's an emotional cut in the style of `../pale-dot`.

- **Voice:** slow narration (Kokoro `af_heart` at 0.96×) with held pauses before "For eight months" and before the final line.
- **Picture:**
  - The rover under a blue Martian sunset: Mars sunsets really are blue.
  - A dust wall rolls in and the sky goes dark.
  - A green telemetry pulse beats, weakens, flatlines and turns red: SIGNAL LOST.
  - A radio dish on Earth sends rings into the stars with no reply.
  - The rover alone at dusk, then a fade to black so the Short loops.
- **Score:**
  - Nostalgic piano, then the storm wind rises with a dissonant drone.
  - Telemetry beeps track the pulse line, then a flat tone and silence.
  - Cold pings go unanswered.
  - Ends on an original gentle music-box "love song".
- **Ending:** no closing question or call to action.

**Facts:**
- Opportunity landed in January 2004 on a 90-day (sol) mission and operated until June 2018, about 14 years.
- A planet-encircling dust storm cut its solar power. Its last data, on 10 June 2018, showed about 22 watt-hours of solar-array energy and an atmospheric opacity (tau) of about 10.8.
- NASA sent more than 1,000 recovery commands over about eight months.
- On 12 February 2019 the team played "I'll Be Seeing You" as the final transmission, and the mission was declared complete the next day.

## Upload kit
**Title:** It Was Built for 90 Days. It Lasted 14 Years. 💔 #shorts #space #mars

**Description:** NASA's Opportunity rover was built to last 90 days on Mars. It kept going for 14 years, until a dust storm swallowed the planet and its sky went dark. NASA called out to it for eight months.
#space #mars #opportunity #nasa #rover #astronomy #science #spacefacts

## Rebuild
```bash
B=/tmp/opportunity; mkdir -p $B
python3 voice.py <kokoro_model_dir> $B af_heart 0.96
python3 render.py $B --stills 1.5,6.5,14.5,18,24
python3 music.py $B
python3 render.py $B
../encode_final.sh $B/video.mp4 $B/mix.wav 25.6 opportunity-short.mp4
```
