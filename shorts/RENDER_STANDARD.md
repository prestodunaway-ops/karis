# Render standard for all Shorts (from Dec 24, 2026)

Each Short gets about **1 hour** of render and encode time, spent on quality:

| Stage | Setting | Time for a ~27 s Short |
|---|---|---|
| Frame render | **4K, 2160×3840 at 60 fps** (`W, H, FPS = 2160, 3840, 60`), 240-frame resumable segments (`SEG = 240`), 3 workers | ~45 min |
| Segment encode | x264 `-preset slow -crf 14` (near-lossless intermediate) | (included) |
| Final encode | `encode_final.sh`: **two-pass x264 `veryslow` `-tune film`**, bitrate sized to land at ~95 MB | ~19 min |

```bash
../encode_final.sh $B/video.mp4 $B/mix.wav <cut_seconds> <name>-short.mp4
```

**Notes:**
- Keep Shorts at 30 s or shorter. GitHub's 100 MB file limit sets the bitrate, and a shorter Short gets a higher bitrate, up to a 45 Mb/s cap.
- Run the segment runner with a long background timeout: about 7200 s for the whole job and 1500 s per segment.
- Content rules still apply: natural AI voice-over, and a hard ending on the punchline with no question or "follow for more", so the Short loops.
