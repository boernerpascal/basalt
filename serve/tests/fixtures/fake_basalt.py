"""A stand-in for `basalt serve` in the controller's tests: it reads the config the panel wrote, answers /health
with a load sequence, and ends the way the real server does (graceful on SIGTERM/SIGINT, an error exit when it
cannot bind). Test hints ride in the config's "engine" block, which Basalt's parser passes through:
fake-load-seconds (the first load's length), fake-exit-after (end on its own with status 3 after N seconds)."""
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
cfg_path = args[args.index("--config") + 1] if "--config" in args else None
with open(cfg_path, encoding="utf-8") as f:
    cfg = json.load(f)
server = cfg.get("server") or {}
engine = cfg.get("engine") or {}
host = str(server.get("host") or "127.0.0.1")
port = int(server.get("port") or 8080)
load_s = float(engine.get("fake-load-seconds") or 0)
exit_after = float(engine.get("fake-exit-after") or 0)
model = (cfg.get("models") or [{}])[0].get("alias") or "fake"

print(f"[server] fake: {cfg_path}  model={model}  host={host} port={port}", flush=True)
if exit_after:
    print(f"[server] fake: ending on its own in {exit_after}s", flush=True)

started = time.time()
stop = threading.Event()


def health():
    el = time.time() - started
    if el < 0.4:
        return 503, {"status": "starting", "service": "basalt"}
    if el < 0.4 + load_s:
        return 200, {"status": "ok", "loaded": False, "loading": True,
                     "percent": round(100 * (el - 0.4) / max(load_s, 1e-9), 1), "model": model, "service": "basalt"}
    return 200, {"status": "ok", "loaded": True, "loading": False, "percent": None, "model": model, "service": "basalt"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/health"):
            code, obj = health()
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/metrics":
            obj = {"engine": {"model": model, "expert_slots": 4, "expert_total": 8},
                   "experts_map": {"total": 8, "tier": [0, 1, 2, 2, 0, 1, 2, 2],
                                   "routed": [2, 0, 1, 0, 0, 0, 3, 0], "recent": [4, 0, 1, 0, 0, 0, 2, 0]},
                   "requests": [{"hit_rate": 0.89, "pcie_share": 0.0}]}
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/":
            body = b"<html><body>fake dashboard</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)


try:
    httpd = ThreadingHTTPServer((host if host not in ("0.0.0.0", "") else "", port), H)
except OSError as e:
    print(f"[server] error: cannot bind {host}:{port}: {e}", file=sys.stderr, flush=True)
    sys.exit(1)
print("[server] fake: listening; the page is up", flush=True)


def bye(*_):
    stop.set()
    threading.Thread(target=httpd.shutdown).start()


signal.signal(signal.SIGTERM, bye)
signal.signal(signal.SIGINT, bye)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
while not stop.wait(0.2):
    if exit_after and time.time() - started > exit_after:
        print("[server] fake: ending (fake-exit-after)", flush=True)
        httpd.shutdown()
        sys.exit(3)
print("[server] stopped", flush=True)
sys.exit(0)