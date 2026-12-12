"""Presentation-only integer-frame edit and original CC0 electronic soundtrack."""

import hashlib
import json
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from learning_2048.cinema.offline import soundtrack

ROOT = Path("artifacts/cinema-release")
RUN = Path("runs/cinema-release")
SOURCE = Path("runs/cinema/2048-final-fixed.mp4")
OUTPUT = Path("runs/cinema/2048-final-release.mp4")


def plan(movie):
    ranges = []
    for s in movie["scenes"]:
        start = math.ceil(s["start"] * 60)
        end = math.ceil((s["start"] + s["duration"]) * 60)
        kind = s["kind"]
        if kind == "countdown":
            continue
        if kind == "opening":
            end = start + 150
        elif kind == "untrained":
            end = start + 90
        elif kind == "montage":
            start = end - 45
        elif kind == "frozen":
            end = start + 60
        elif kind == "training":
            ranges += [(start, start + 30), (start + 120, end - 30)]
            continue
        elif kind == "attack":
            ranges.append((start, start + 30))
            start += 60
        ranges.append((start, end))
    return ranges


def remap(frame, ranges):
    offset = 0
    for start, end in ranges:
        if start <= frame < end:
            return offset + frame - start
        offset += end - start
    return None


def music(frames, attack, goal):
    """120 BPM synth score, no samples, no loops pasted at boundaries."""
    rate = 48000
    n = frames * 800
    out = np.zeros(n, np.float32)
    rng = np.random.default_rng(20484096)

    def note(at, duration, hz, gain, noise=False):
        first = round(at * rate)
        length = min(round(duration * rate), n - first)
        if length <= 0:
            return
        t = np.arange(length, dtype=np.float32) / rate
        envelope = np.minimum(t / 0.012, 1) * np.minimum((duration - t) / 0.06, 1)
        signal = rng.uniform(-1, 1, length) if noise else np.sin(2 * np.pi * hz * t)
        out[first : first + length] += (gain * envelope * signal).astype(np.float32)

    for beat in np.arange(0, frames / 60, 0.5):
        progress = np.clip((beat - attack) / max(1, goal - attack), 0, 1)
        triad = (
            [60, 64, 67]
            if beat >= goal
            else [[60, 63, 67], [56, 60, 63], [58, 62, 65], [55, 59, 62]][int(beat // 8) % 4]
        )
        note(beat, 0.38, 440 * 2 ** ((triad[0] - 36 - 69) / 12), 0.018)
        note(beat, 0.12, 64, 0.014)
        for half in range(2):
            pitch = triad[(int(beat * 2) + half) % 3] + 12
            note(beat + half * 0.25, 0.20, 440 * 2 ** ((pitch - 69) / 12), 0.012 + 0.005 * progress)
            note(beat + half * 0.25, 0.055, 0, 0.003 + 0.003 * progress, True)
    for pitch in [60, 64, 67, 72]:
        note(goal + 0.9, 2.8, 440 * 2 ** ((pitch - 69) / 12), 0.014)
    return out


def main():
    ROOT.mkdir(exist_ok=True)
    RUN.mkdir(exist_ok=True)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    begin = time.time()
    movie = json.loads(Path("runs/cinema/movie.json").read_bytes())
    ranges = plan(movie)
    frames = sum(b - a for a, b in ranges)
    events = json.loads(Path("runs/cinema/2048-final-fixed.offline.json").read_bytes())["events"]
    events = [[remap(f, ranges), k] for f, k in events if remap(f, ranges) is not None]
    attack = (
        remap(
            math.ceil(next(s["start"] for s in movie["scenes"] if s["kind"] == "attack") * 60),
            ranges,
        )
        / 60
    )
    goal = (
        remap(
            math.ceil(next(s["start"] for s in movie["scenes"] if s["kind"] == "goal") * 60), ranges
        )
        / 60
    )
    soundtrack(RUN / "effects.wav", frames, events)
    bgm = music(frames, attack, goal)
    duck = np.ones(len(bgm), np.float32)
    for frame, _ in events:
        a, b = max(0, frame * 800 - 2400), min(len(duck), frame * 800 + 28800)
        # Smooth fades prevent amplitude discontinuities/clicks.
        x = np.linspace(0, 1, b - a)
        duck[a:b] = np.minimum(
            duck[a:b], 0.22 + 0.78 * np.minimum(1, np.minimum(x / 0.12, (1 - x) / 0.2))
        )
    bgm *= duck
    bgm *= 0.5
    bgm[:48000] *= np.linspace(0, 1, 48000)
    bgm[-144000:] *= np.linspace(1, 0, 144000)
    with wave.open(str(RUN / "effects.wav")) as f:
        effects = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32767
    mixed = bgm + effects
    peak = float(np.max(np.abs(mixed)))
    assert peak < 0.95
    with wave.open(str(RUN / "release.wav"), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        f.writeframes((mixed * 32767).astype("<i2").tobytes())
    expression = "+".join(f"between(n,{a},{b - 1})" for a, b in ranges)
    # Replace the old source-time label; the player timeline is the release clock.
    filters = (
        f"select='{expression}',setpts=N/(60*TB),"
        "drawbox=x=1760:y=1050:w=160:h=30:color=0x080d16:t=fill"
    )
    command = [
        "runs/cinema/tools/ffmpeg.exe",
        "-v",
        "error",
        "-n",
        "-threads",
        "2",
        "-i",
        str(SOURCE),
        "-i",
        str(RUN / "release.wav"),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        filters,
        "-fps_mode",
        "passthrough",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-threads",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(OUTPUT),
    ]
    subprocess.run(command, check=True)
    (ROOT / "edit-plan.json").write_text(
        json.dumps(
            {
                "ranges": ranges,
                "frames": frames,
                "duration": frames / 60,
                "opening_seconds": 4,
                "attack_seconds": attack,
                "goal_seconds": goal,
                "events": events,
                "peak_pcm": peak,
                "source_sha256": hashlib.file_digest(SOURCE.open("rb"), "sha256").hexdigest(),
                "seconds": time.time() - begin,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
