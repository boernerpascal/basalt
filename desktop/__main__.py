"""The Basalt control panel's native window and web launcher: python3 -m desktop [--port N] [--web]
[--screenshot=PATH].

The window attaches to a panel that already runs on this PC, or starts one (bin/basalt controller) and ends it
with itself; --web opens the same panel in the browser instead of in a window: attached, it opens and leaves the
running panel alone; started, it waits here, so the terminal's Ctrl+C ends the panel as documented. GTK 4 and
libadwaita come from the system Python (PyGObject), the panel's API from serve/controller.py over loopback.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTENING = re.compile(r"http://[^:\s]+:(\d+)/")


def probe(url: str):
    """The panel's state at `url`, or None when nothing answers as a panel."""
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            st = json.loads(r.read().decode("utf-8", "replace"))
        return st if isinstance(st, dict) and "controller_port" in st else None
    except (OSError, ValueError):
        return None


def start_panel(port: int):
    """Start bin/basalt controller and wait for it to say where it listens: (process, port)."""
    engine = ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
    proc = subprocess.Popen([str(engine), "controller", "--port", str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))
    end = time.time() + 15
    while time.time() < end:
        line = proc.stdout.readline()
        if not line:
            break
        found = LISTENING.search(line)
        if found and "listening on" in line:
            # drain the rest forever: a pipe nobody reads would fill, and the controller's stop path writes to it
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
            return proc, int(found.group(1))
    proc.kill()
    raise SystemExit("the panel never started; build the engine first, or pass --port with a free one")


def main():
    def on_term(signum, frame):
        raise KeyboardInterrupt            # a stop must run the finally that ends what was started
    try:
        signal.signal(signal.SIGTERM, on_term)
    except (ValueError, OSError):
        pass

    args = sys.argv[1:]
    screenshot = None
    web = False
    size = (1020, 820)
    port = 8080
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--screenshot="):
            screenshot = a.split("=", 1)[1]
            args.pop(i)
        elif a == "--web":
            web = True
            args.pop(i)
        elif a.startswith("--size="):
            w, _, h = a.split("=", 1)[1].partition("x")
            size = (int(w), int(h))
            args.pop(i)
        elif a == "--port":
            port = int(args[i + 1])
            args.pop(i)
            args.pop(i)
        elif a.startswith("--port="):
            port = int(a.split("=", 1)[1])
            args.pop(i)
        else:
            i += 1

    st = probe(f"http://127.0.0.1:{port}/api/state")
    proc = None
    if st is not None:
        chosen, url = port, f"http://127.0.0.1:{port}"          # a panel already runs: attach to it
    else:
        proc, chosen = start_panel(port)
        url = f"http://127.0.0.1:{chosen}"
    try:
        if web:
            import webbrowser
            webbrowser.open(url)
            if proc is not None:
                try:
                    return proc.wait()          # the terminal stays: its Ctrl+C ends the panel, as documented
                except KeyboardInterrupt:
                    pass
            return 0
        from .api import Api
        from .app import PanelApp
        app = PanelApp(Api(url), chosen, screenshot, size=size)
        return app.run(args)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()                                    # the panel's contract: what it starts dies with it
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

if __name__ == "__main__":
    raise SystemExit(main())