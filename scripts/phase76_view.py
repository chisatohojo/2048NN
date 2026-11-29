"""Open a completed Phase 7.6 lineage in the existing local Evolution Arena."""

import argparse

from scripts import phase75_view
from scripts.phase76_run import ARTIFACTS, RUN_IDS, RUNS, lineage_plan, load_plan


def make_lineage_server(run_id, plan, port):
    per_run = lineage_plan(plan, run_id)
    # Phase 7.5 reads its record catalogue when creating the handler. The returned
    # server owns that catalogue and does not need a shared mutable path.
    previous = phase75_view.ARTIFACTS
    try:
        phase75_view.ARTIFACTS = ARTIFACTS / run_id
        server = phase75_view.study_server(RUNS / run_id, per_run, port)
    finally:
        phase75_view.ARTIFACTS = previous
    label = f"系統 {run_id[-1].upper()}"

    class Handler(server.RequestHandlerClass):
        def send(self, status, mime, body):
            if mime.startswith("text/html"):
                body = body.replace(b"PHASE 7.5", f"PHASE 7.6 · {label}".encode())
                body = body.replace(b"Phase 7.5", f"Phase 7.6 · {label}".encode())
            super().send(status, mime, body)

    server.RequestHandlerClass = Handler
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, choices=RUN_IDS)
    parser.add_argument("--port", type=int, default=18756)
    args = parser.parse_args()
    with make_lineage_server(args.run_id, load_plan(), args.port) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
