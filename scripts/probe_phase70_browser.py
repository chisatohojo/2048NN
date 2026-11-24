"""Local blank-page capability/typography probe; no arena, game, or learning run."""

import ctypes
import os
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

from scripts.phase70_support import ROOT, RUN, write_json


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    user32 = ctypes.windll.user32
    result = {
        "scope": "about:blank, canvas text metrics only; no game/UI implementation",
        "primary_display_pixels": [user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)],
    }
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080}, offline=True)
        page = context.new_page()
        result["browser_version"] = browser.version
        result["capabilities"] = page.evaluate("""() => {
            const c = document.createElement('canvas').getContext('2d');
            const sizes = [16,18,20,24,28];
            return {
              text_widths: sizes.map(size => {c.font = `${size}px Arial`;
                return {font_px:size, label:'131072', width:c.measureText('131072').width};}),
              device_pixel_ratio:devicePixelRatio,
              media_recorder: typeof MediaRecorder !== 'undefined',
              webm_vp8: typeof MediaRecorder !== 'undefined' &&
                MediaRecorder.isTypeSupported('video/webm;codecs=vp8'),
              mp4_h264: typeof MediaRecorder !== 'undefined' &&
                MediaRecorder.isTypeSupported('video/mp4;codecs=avc1.42E01E')
            };
        }""")
        context.close()
        browser.close()
    executable = Path(".tools/playwright/ffmpeg-1011/ffmpeg-win64.exe")
    outputs = {}
    for label, argument in (("version", "-version"), ("encoders", "-encoders")):
        completed = subprocess.run(
            [str(executable), argument], capture_output=True, text=True, check=False, timeout=15
        )
        text = completed.stdout + completed.stderr
        with (RUN / f"bundled-ffmpeg-{label}.txt").open("x", encoding="utf-8") as h:
            h.write(text)
        outputs[label] = {"returncode": completed.returncode, "text": text[:12000]}
    result["bundled_ffmpeg"] = outputs
    result["no_video_export_attempted"] = True
    write_json(ROOT / "browser-capabilities.json", result)
    print(result["browser_version"], result["primary_display_pixels"])


if __name__ == "__main__":
    main()
