"""Play or automatically export the complete authentic cinema presentation."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from threading import Thread

from .media import encoder, h264
from .server import server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("runs/cinema/movie.json"))
    p.add_argument("--port", type=int, default=18800)
    p.add_argument(
        "--export", type=Path, help="Automatically record the complete film to this path"
    )
    p.add_argument("--format", choices=("auto", "webm", "mp4"), default="auto")
    p.add_argument("--lang", choices=("ja", "en"), default="ja")
    args = p.parse_args()
    if args.export and args.format != "webm":
        import psutil

        from .offline import export

        psutil.Process().cpu_affinity(psutil.Process().cpu_affinity()[:2])
        export(args.archive, args.export.with_suffix(".mp4"), args.lang)
        return
    if args.export:
        import psutil

        psutil.Process().cpu_affinity(psutil.Process().cpu_affinity()[:2])
    with server(args.archive, 0 if args.export else args.port) as http:
        url = f"http://127.0.0.1:{http.server_port}/?lang={args.lang}&format={args.format}"
        if not args.export:
            print(f"CINEMA MODE: {url}", flush=True)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass
            return
        from playwright.sync_api import sync_playwright

        convert = encoder() if args.format != "webm" else None
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-background-networking",
                        "--renderer-process-limit=1",
                        "--disable-extensions",
                        "--disable-site-isolation-trials",
                        "--js-flags=--max-old-space-size=256",
                    ],
                )
                try:
                    page = browser.new_page(
                        viewport={"width": 1920, "height": 1080}, accept_downloads=True
                    )
                    errors = []
                    page.on("pageerror", lambda e: errors.append(str(e)))
                    page.goto(url)
                    page.wait_for_selector("#play:not([disabled])")
                    duration = page.evaluate("window.CINEMA.duration")
                    if duration > 650:
                        raise ValueError("Film exceeds safe automatic-export duration")
                    print(f"Recording {duration:.1f}s, 1920x1080, target60fps", flush=True)
                    with page.expect_download(timeout=int((duration + 90) * 1000)) as download:
                        page.click("#record")
                    item = download.value
                    suffix = Path(item.suggested_filename).suffix
                    destination = args.export.with_suffix(suffix)
                    if convert:
                        destination = destination.with_name(destination.stem + "-capture" + suffix)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        raise FileExistsError(destination)
                    item.save_as(destination)
                    audit = page.evaluate("window.CINEMA.audit")
                    audit["archive_sha256"] = hashlib.sha256(args.archive.read_bytes()).hexdigest()
                    audit["renderer_sha256"] = hashlib.sha256(
                        Path(__file__).with_name("static").joinpath("cinema.js").read_bytes()
                    ).hexdigest()
                    audit["output"] = str(destination)
                    audit["page_errors"] = errors
                    if errors or not audit["goal_reached"] or not audit["automatic_stop"]:
                        raise RuntimeError(audit)
                finally:
                    browser.close()
            if convert:
                output = args.export.with_suffix(".mp4")
                started = time.perf_counter()
                audit["h264_output"] = h264(destination, output, convert)
                audit["transcode_seconds"] = time.perf_counter() - started
                audit["capture"] = str(destination)
                destination = output
                audit["output"] = str(destination)
            audit["final_bytes"] = destination.stat().st_size
            path = destination.with_suffix(".audit.json")
            with path.open("x", encoding="utf8") as f:
                json.dump(audit, f, indent=2)
            print(json.dumps(audit, indent=2), flush=True)
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
