"""Shared timing helpers used by both the renderer and the music generator."""
import json
import numpy as np

W, H, FPS = 1080, 1920, 30


def load_timeline(build):
    tl = json.load(open(f"{build}/timeline.json"))
    clauses = tl["clauses"]
    scenes = []
    for c in clauses:
        if not scenes or scenes[-1]["name"] != c["scene"]:
            start = 0.0 if not scenes else c["start"] - 0.15
            scenes.append({"name": c["scene"], "start": start})
    for i, s in enumerate(scenes):
        s["end"] = scenes[i + 1]["start"] if i + 1 < len(scenes) else tl["duration"]
    return tl["duration"], clauses, scenes


def scene_at(scenes, name):
    return next(s for s in scenes if s["name"] == name)


# ---- pulsar geometry (the beam sweeps past the camera once per rotation) ----
PULSAR_HZ = 0.85
_spin = np.array([np.sin(np.radians(12)), np.cos(np.radians(58)), np.sin(np.radians(58))])
_spin /= np.linalg.norm(_spin)
_alpha = np.arccos(_spin[2])  # beam cone passes straight through the camera
_e1 = np.cross(_spin, [0.0, 0.0, 1.0]); _e1 /= np.linalg.norm(_e1)
_e2 = np.cross(_spin, _e1)


def pulsar_axis(t):
    """Magnetic axis (x right, y up, z toward camera) at local time t."""
    w = 2 * np.pi * PULSAR_HZ * t
    return np.cos(_alpha) * _spin + np.sin(_alpha) * (np.cos(w) * _e1 + np.sin(w) * _e2)


def pulsar_flash(t):
    m = pulsar_axis(t)
    ang = np.arccos(np.clip(m[2], -1, 1))
    return float(np.exp(-(ang / 0.22) ** 2))


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)
