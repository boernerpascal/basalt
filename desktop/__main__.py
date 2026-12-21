"""The Basalt control panel's native window, terminal and web launcher: python3 -m desktop [--port N]
[--web] [--tui] [--screenshot=PATH].

The window attaches to a panel that already runs on this PC, or starts one (bin/basalt controller, or the source
tree's own panel when no Basalt binary is beside it); --web opens the same panel in the browser and --tui runs it
in the terminal, instead of in a window. A panel this launcher
starts is a daemon: it outlives the window, keeps the server it started, and ends by itself once that server is
stopped and nothing asks for its state for a while -- so a later window finds it through the address it leaves in
the data dir and attaches instead of starting a second one beside it. GTK 4 and libadwaita come from the system
Python (PyGObject), the panel's API from serve/controller.py over loopback.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTENING = re.compile(r"http://(?:\[[^\]]+\]|[^:\s]+):(\d+)/")
START_WAIT_S = 15.0


def probe(url: str):
    """The panel's state at `url`, or None when nothing answers as a panel."""
    try:
        with urllib.request.urlopen(url, timeout=1.5) as r:
            st = json.loads(r.read().decode("utf-8", "replace"))
        return st if isinstance(st, dict) and "controller_port" in st else None
    except (OSError, ValueError):
        return None


def recorded_panel() -> tuple[str, int] | None:
    """The address the panel of this data dir left in its panel.json, when a panel still answers there: the
    daemon panel that moved off the port asked for stays findable, so a later window attaches to it."""
    try:
        from serve.paths import data_dir_of
        data = json.loads((data_dir_of(None) / "panel.json").read_text(encoding="utf-8"))
        host, port = str(data["host"]), int(data["port"])
    except (ImportError, OSError, ValueError, KeyError, TypeError):
        return None
    return (host, port) if probe(panel_url(host, port) + "/api/state") is not None else None


def panel_url(host: str, port: int) -> str:
    """The address a panel listens on, as a URL: a literal IPv6 host goes in brackets."""
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def start_panel(port: int, engine_bin: str | None = None, *, _allow_engine: bool = True):
    """Start the panel and wait for it to say where it listens: (process, port). With a compatible Basalt binary
    beside this source tree that is `bin/basalt controller`; without a usable one the panel is this source
    tree's own code, run by this interpreter. Either way the panel is this window's daemon: it outlives the
    window, keeps the server it started, and ends by itself once that server is stopped and nothing asks for
    its state for a while; nothing here ties its death to this process."""
    engine = ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
    if _allow_engine and engine.is_file():
        argv = [str(engine), "controller", "--port", str(port), "--daemon"]
    else:
        # no usable Basalt binary beside this source tree: the panel runs from the source tree itself, and the
        # engine it starts is --engine-bin's, or the one a past start remembered in the data dir
        argv = [sys.executable, "-m", "serve.controller", "--port", str(port), "--daemon"]
    if engine_bin:
        argv += ["--engine-bin", engine_bin]
    # not the lifeline: the lifeline's death signal would end the panel with this launcher, and the panel must
    # stay on; its own session keeps a closed terminal away from it, and say() tolerates the pipe going quiet
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                cwd=str(ROOT), start_new_session=True)
    except OSError as e:
        raise SystemExit(f"cannot start {argv[0]}: {e.strerror or e}") from None
    # a reader thread feeds the wait: a queue, not select on the pipe, because readline reads ahead and
    # would leave the bytes select needs in Python's own buffer
    lines: queue.Queue = queue.Queue()

    def drain():
        try:
            for line in proc.stdout:
                lines.put(line)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)                                # the panel ended its output
    threading.Thread(target=drain, daemon=True).start()
    seen: list[str] = []
    deadline = time.time() + START_WAIT_S
    while True:
        left = deadline - time.time()
        if left <= 0:
            break
        try:
            line = lines.get(timeout=left)
        except queue.Empty:
            break                                          # the wait is a wait: a panel that stays silent ends here
        if line is None:
            break
        seen.append(line.rstrip())
        found = LISTENING.search(line)
        if found and "listening on" in line:
            return proc, int(found.group(1))               # the reader keeps draining the pipe from here on
    proc.kill()
    proc.wait()
    if _allow_engine and engine.is_file() and any(
            "unknown argument: controller" in line for line in seen):
        # A binary from another Basalt version can predate the controller subcommand. Use this source tree's
        # panel instead of leaving the window or terminal unable to start.
        return start_panel(port, engine_bin, _allow_engine=False)
    said = "\n".join(seen[-6:])
    raise SystemExit("the panel never started" + (f"; what it said:\n{said}" if said else
                                                  "; it said nothing (build the engine first, or pass --port "
                                                  "with a free one)"))


def main():
    def on_term(signum, frame):
        raise KeyboardInterrupt            # a stop must run the finally that ends what was started
    try:
        signal.signal(signal.SIGTERM, on_term)
    except (ValueError, OSError):
        pass

    ap = argparse.ArgumentParser(prog="python3 -m desktop", allow_abbrev=False,
                                 description="the Basalt control panel in a window, in the terminal, or in the "
                                             "browser")
    ap.add_argument("--port", type=int, default=8080, metavar="N",
                    help="the address to look for or start (default 8080)")
    ap.add_argument("--web", action="store_true", help="open the panel in the browser instead of a window")
    ap.add_argument("--tui", action="store_true", help="run the panel in the terminal instead of a window")
    ap.add_argument("--size", default="880x640", metavar="WxH",
                    help="the window's first size (the window is freely resizable after startup)")
    ap.add_argument("--screenshot", metavar="PATH", help="capture the window to PATH and quit (diagnostic)")
    ap.add_argument("--engine-bin", metavar="BIN", help="the Basalt executable the panel starts")
    a, extra = ap.parse_known_args()
    w, _, h = a.size.partition("x")
    try:
        size = (int(w), int(h))
    except ValueError:
        raise SystemExit(f"--size is WxH, like 880x640, not {a.size!r}") from None

    run_tui = None
    if a.tui and not a.web:
        if not sys.stdin.isatty():
            raise SystemExit("the terminal UI needs a terminal; use --web for the browser instead")
        try:
            import curses  # noqa: F401  the terminal UI's one dependency beyond the API client
            from .api import Api
            from .tui import run as run_tui
        except ImportError as e:
            raise SystemExit(f"the terminal UI needs curses ({e}); use --web for the browser instead") from None

    st = probe(f"http://127.0.0.1:{a.port}/api/state")
    if st is not None:
        chosen, url = a.port, f"http://127.0.0.1:{a.port}"          # a panel already runs: attach to it
    else:
        found = recorded_panel()
        if found is not None:
            host, chosen = found                                    # the daemon panel of this PC, moved or not
            url = panel_url(host, chosen)
        else:
            _, chosen = start_panel(a.port, a.engine_bin)
            url = f"http://127.0.0.1:{chosen}"
    try:
        if a.web:
            import webbrowser
            webbrowser.open(url)
            print(f"[controller] the panel keeps running on {url}; open it again any time, and stop the server "
                  "only from its Start/Stop buttons", flush=True)
            return 0                       # the panel is a daemon now: leaving here must not end it, nor its server
        if a.tui:
            return run_tui(Api(url), chosen)
        try:
            from .api import Api
            from .app import PanelApp
        except (ImportError, ValueError) as e:
            raise SystemExit(f"the native window needs PyGObject with GTK 4 and libadwaita "
                             f"(on Ubuntu: python3-gi, gir1.2-gtk-4.0, gir1.2-adw-1): {e}") from None
        app = PanelApp(Api(url), chosen, a.screenshot, size=size)
        return app.run(extra)
    finally:
        # the panel a window started stays on as its daemon: closing the window leaves the server running,
        # and the next window attaches to that panel (the contract the docs state); nothing here ends it
        pass

if __name__ == "__main__":
    raise SystemExit(main())
