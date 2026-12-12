"""Fixed-step, bounded-memory full-HD export; no live capture or game execution."""

import base64
import hashlib
import json
import math
import os
import subprocess
import time
import wave
from pathlib import Path
from threading import Thread

import numpy as np

from .media import encoder
from .server import server


def soundtrack(path, frames, events):
    """The live player's original sine tones on the same integer-frame clock."""
    rate = 48000
    samples = np.zeros(frames * 800, dtype=np.float32)
    for frame, kind in events:
        notes = (
            [523.25, 659.25, 783.99, 1046.5]
            if kind == "goal"
            else [660, 880, 1108]
            if kind == "record"
            else [440, 660]
        )
        for index, hz in enumerate(notes):
            start = frame * 800 + round(index * (0.18 if kind == "goal" else 0.05) * rate)
            t = np.arange(round(0.4 * rate), dtype=np.float32) / rate
            gain = np.where(
                t < 0.015, 0.13 * t / 0.015, 0.13 * np.power(0.001 / 0.13, (t - 0.015) / 0.365)
            )
            note = (0.24 * gain * np.sin(2 * np.pi * hz * t)).astype(np.float32)
            end = min(len(samples), start + len(note))
            samples[start:end] += note[: end - start]
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def export(archive, destination, lang="ja", limit=None):
    from playwright.sync_api import sync_playwright

    destination = Path(destination)
    video = destination.with_suffix(".frames.mp4")
    wav = destination.with_suffix(".wav")
    proof = destination.with_suffix(".offline.json")
    for path in (destination, video, wav, proof):
        if path.exists():
            raise FileExistsError(path)
    executable = encoder()
    if not executable:
        raise RuntimeError("FFmpeg with libx264 is required")
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    begin = time.perf_counter()
    with server(archive, 0) as http:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=["--renderer-process-limit=1", "--js-flags=--max-old-space-size=256"],
                )
                try:
                    page = browser.new_page(viewport={"width": 1920, "height": 1080})
                    page.goto(f"http://127.0.0.1:{http.server_port}/?lang={lang}")
                    page.wait_for_selector("#play:not([disabled])")
                    duration = page.evaluate("CINEMA.duration")
                    frames = math.ceil(duration * 60) if limit is None else limit
                    command = [
                        executable,
                        "-v",
                        "error",
                        "-n",
                        "-threads",
                        "2",
                        "-f",
                        "image2pipe",
                        "-framerate",
                        "60",
                        "-vcodec",
                        "mjpeg",
                        "-i",
                        "pipe:0",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "18",
                        "-pix_fmt",
                        "yuv420p",
                        "-vf",
                        "scale=in_range=pc:out_range=tv,format=yuv420p",
                        "-color_range",
                        "tv",
                        "-threads",
                        "2",
                        "-fps_mode",
                        "passthrough",
                        "-movflags",
                        "+frag_keyframe+empty_moov+default_base_moof",
                        str(video),
                    ]
                    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                        try:
                            for first in range(0, frames, 8):
                                batch = page.evaluate(
                                    "([i,n])=>CINEMA.offlineBatch(i,n)",
                                    [first, min(8, frames - first)],
                                )
                                for jpeg in batch:
                                    process.stdin.write(base64.b64decode(jpeg))
                                if first % 2400 == 0:
                                    elapsed = time.perf_counter() - begin
                                    print(
                                        f"frame {first}/{frames} elapsed {elapsed:.1f}s",
                                        flush=True,
                                    )
                        finally:
                            process.stdin.close()
                        assert process.wait() == 0
                    events = page.evaluate("CINEMA.offlineEvents")
                finally:
                    browser.close()
        finally:
            http.shutdown()
            thread.join()
    soundtrack(wav, frames, events)
    subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-n",
            "-threads",
            "2",
            "-i",
            str(video),
            "-i",
            str(wav),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )
    proof.write_text(
        json.dumps(
            {
                "frames": frames,
                "fps": 60,
                "duration": frames / 60,
                "source_duration": duration,
                "events": events,
                "frame_indices": [0, frames - 1],
                "contiguous_submission": True,
                "clock": "integer frame / 60; audio frame * 800 samples",
                "archive_sha256": hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                "seconds": time.perf_counter() - begin,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print(proof.read_text(), flush=True)
