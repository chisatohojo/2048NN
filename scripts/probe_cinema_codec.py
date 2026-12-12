"""Short opening-only capture to check the browser's actual MP4 codec."""

# ruff: noqa: E501 -- JavaScript recorder probe embedded verbatim.

import base64
import json
import os
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright

from learning_2048.cinema.server import server


def main():
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(Path(".tools/playwright").resolve())
    with server("runs/cinema/movie.json", 0) as http:
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    args=[
                        "--disable-background-networking",
                        "--renderer-process-limit=1",
                        "--js-flags=--max-old-space-size=256",
                    ],
                )
                try:
                    page = browser.new_page(viewport={"width": 1920, "height": 1080})
                    page.goto(f"http://127.0.0.1:{http.server_port}")
                    page.wait_for_selector("#play:not([disabled])")
                    page.click("#play")
                    result = page.evaluate("""async()=>{
                      await new Promise(r=>setTimeout(r,300));
                      const s=new MediaStream([...canvas.captureStream(60).getVideoTracks(),...mix.stream.getAudioTracks()]);
                      const r=new MediaRecorder(s,{mimeType:'video/mp4',videoBitsPerSecond:6000000});
                      const chunks=[];r.ondataavailable=e=>chunks.push(e.data);
                      const done=new Promise(resolve=>{r.onstop=()=>resolve();});
                      r.start();await new Promise(r=>setTimeout(r,2000));r.stop();await done;
                      const blob=new Blob(chunks,{type:r.mimeType});
                      const base64=await new Promise(resolve=>{const f=new FileReader();f.onload=()=>resolve(String(f.result).slice(String(f.result).indexOf('base64,')+7));f.readAsDataURL(blob);});
                      const v=document.createElement('video');v.muted=true;v.src=URL.createObjectURL(blob);
                      await new Promise((resolve,reject)=>{v.onloadedmetadata=resolve;v.onerror=reject;});
                      return {mime:r.mimeType,width:v.videoWidth,height:v.videoHeight,bytes:blob.size,base64};
                    }""")
                    raw = base64.b64decode(result.pop("base64"))
                    result["contains_avc1"] = b"avc1" in raw
                    result["contains_mp4a"] = b"mp4a" in raw
                    result["scope"] = "Two-second opening-only codec probe, not the completed movie"
                    with Path("runs/cinema/codec-probe.mp4").open("xb") as f:
                        f.write(raw)
                    with Path("artifacts/cinema/codec-audit.json").open("x", encoding="utf8") as f:
                        json.dump(result, f, indent=2)
                    print(json.dumps(result), flush=True)
                finally:
                    browser.close()
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
