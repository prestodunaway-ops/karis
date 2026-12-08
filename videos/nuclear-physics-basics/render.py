"""Render frames for the nuclear physics explainer and pipe to ffmpeg.
usage: python3 render.py BUILD [--stills t1,t2] [--workers N]"""
import sys, json, math, time, argparse, subprocess, os
import numpy as np, cv2
import neon
from neon import W, H, A, F, text, line
from scenes import SCENES

FPS = 30
ap = argparse.ArgumentParser(); ap.add_argument("build"); ap.add_argument("--stills"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--one", action="store_true")
args = ap.parse_args()
TL = json.load(open(f"{args.build}/timeline.json"))
DUR, SECS = TL["duration"], TL["sections"]


def frame(fi):
    tg = fi / FPS
    i = max(k for k, s in enumerate(SECS) if s["start"] <= tg or k == 0)
    s = SECS[i]
    t = tg - s["start"]; d = s["end"] - s["start"]
    b = [x["start"] - s["start"] for x in s["beats"]]; e = [x["end"] - s["start"] for x in s["beats"]]
    img = np.zeros((H, W, 3), np.float32)
    SCENES[s["id"]](img, t, b, e, d)
    fade = min(1.0, t / 0.45) * min(1.0, (d - t) / 0.35)
    img *= max(fade, 0)
    if s["id"] != "intro":
        ca = (0.35 + 0.65 * F(t, 5.0, 1.0)) * min(1, t / 0.6) * min(1.0, (d - t) / 0.35)
        text(img, f"{i:02d}", (60, 1030), 30, "mag", ca, anchor="lm", font="black")
        text(img, s["title"].upper(), (118, 1030), 26, "cyan", ca * 0.9, anchor="lm", font="semi")
    return neon.post(img)


if __name__ == "__main__":
    if args.stills:
        os.makedirs(f"{args.build}/stills", exist_ok=True)
        for st in args.stills.split(","):
            t0 = time.time(); tg = float(st)
            cv2.imwrite(f"{args.build}/stills/{tg:07.2f}.jpg", cv2.cvtColor(frame(int(tg * FPS)), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print(f"{tg}: {time.time() - t0:.2f}s", flush=True)
        sys.exit()
    import multiprocessing as mp
    n = int(DUR * FPS)
    SEG = 2400
    segdir = f"{args.build}/segs"; os.makedirs(segdir, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(args.workers) as pool:
        for si, s0 in enumerate(range(0, n, SEG)):
            out = f"{segdir}/seg_{si:03d}.mp4"
            if os.path.exists(out):
                continue
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-tune", "animation",
                                   "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
            for fr in pool.imap(frame, range(s0, min(s0 + SEG, n)), chunksize=8):
                ff.stdin.write(fr.tobytes())
            ff.stdin.close(); ff.wait()
            os.rename(out + ".tmp.mp4", out)
            print(f"segment {si} done ({min(s0 + SEG, n)}/{n}) {time.time() - t0:.0f}s", flush=True)
            if args.one:
                sys.exit(0)
    segs = sorted(f for f in os.listdir(segdir) if f.startswith("seg_") and f.endswith(".mp4") and "tmp" not in f)
    open(f"{segdir}/list.txt", "w").write("".join(f"file '{f}'\n" for f in segs))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{segdir}/list.txt", "-c", "copy",
                    f"{args.build}/video.mp4"], check=True)
    print("done", time.time() - t0)
