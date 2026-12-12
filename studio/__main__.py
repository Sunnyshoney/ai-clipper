"""Command line for the studio.

    python -m studio serve [--host 127.0.0.1] [--port 8765]
    python -m studio clip VIDEO_OR_URL "Make 2 vertical clips about pricing" [--subtitles file.srt] [--out DIR]
    python -m studio create "Create a 30-second vertical video about ..." [--media img1.jpg ...] [--out DIR]
    python -m studio health
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="studio", description="AI Video Studio V1 (local, free, private)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("clip")
    c.add_argument("source")
    c.add_argument("instruction")
    c.add_argument("--subtitles")
    c.add_argument("--out", default="studio-output/clip")
    k = sub.add_parser("create")
    k.add_argument("instruction")
    k.add_argument("--media", nargs="*", default=[])
    k.add_argument("--out", default="studio-output/create")
    sub.add_parser("health")
    a = p.parse_args(argv)

    from .core.env import StudioError
    try:
        if a.cmd == "health":
            from .app import health
            print(json.dumps(health(), indent=2))
        elif a.cmd == "serve":
            local = a.host in ("127.0.0.1", "localhost", "::1")
            if not local and not os.environ.get("STUDIO_TOKEN"):
                print("Refusing to listen beyond this machine without STUDIO_TOKEN set "
                      "(it protects your videos). Example: STUDIO_TOKEN=$(openssl rand -hex 16)", file=sys.stderr)
                return 2
            from .app import create_app
            print(f"AI Video Studio on http://{a.host}:{a.port}  (Ctrl+C to stop)")
            create_app().run(host=a.host, port=a.port, threaded=True)
        elif a.cmd == "clip":
            from .core.clip import run_clip
            from .core.ingest import fetch_url
            out = Path(a.out).resolve()
            src = fetch_url(a.source, out / "input") if a.source.startswith(("http://", "https://")) else Path(a.source)
            r = run_clip(src, a.instruction, out, subtitles=Path(a.subtitles) if a.subtitles else None)
            for o in r["outputs"]:
                print("CLIP:", out / o["file"])
        else:
            from .core.create import run_create
            out = Path(a.out).resolve()
            r = run_create(a.instruction, out, media=[Path(m) for m in a.media])
            for o in r["outputs"]:
                print("VIDEO:", out / o["file"])
    except StudioError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
