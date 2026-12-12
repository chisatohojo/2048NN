"""Optional local H.264/AAC conversion; never modifies an existing output."""

import json
import shutil
import subprocess
from pathlib import Path


def encoder():
    portable = Path("runs/cinema/tools/ffmpeg.exe")
    return str(portable.resolve()) if portable.is_file() else shutil.which("ffmpeg")


def h264(source, destination, executable):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.stem + ".encoding.mp4")
    if temporary.exists():
        raise FileExistsError(temporary)
    command = [
        executable,
        "-hide_banner",
        "-nostdin",
        "-n",
        "-threads",
        "2",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "60",
        "-threads",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    subprocess.run(command, check=True, timeout=900)
    temporary.rename(destination)
    probe = Path(executable).with_name("ffprobe.exe")
    if not probe.exists():
        found = shutil.which("ffprobe")
        if not found:
            return {"encoder": "libx264", "fps_target": 60, "verified_by_ffprobe": False}
        probe = Path(found)
    info = json.loads(
        subprocess.check_output(
            [probe, "-v", "error", "-show_streams", "-show_format", "-of", "json", destination],
            timeout=30,
        )
    )
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert video["codec_name"] == "h264" and video["width"] == 1920 and video["height"] == 1080
    assert video["r_frame_rate"] == "60/1"
    return {
        "verified_by_ffprobe": True,
        "probe": info,
        "render_vs_output": (
            "CFR60 encoding may repeat frames; actual browser rendering rate is reported separately"
        ),
    }
