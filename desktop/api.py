"""The native window's client of the panel: the same loopback routes the web page uses, over urllib."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request


class ApiError(Exception):
    """A refusal from the panel: its own words, as a list, and the status it came with."""

    def __init__(self, message: str, errors=None, status: int = 0):
        super().__init__(message)
        self.errors = list(errors or [message])
        self.status = status


class Api:
    """One panel address; every route the window uses, in the page's own order and words."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def request(self, method: str, path: str, body=None):
        data = json.dumps(body).encode() if body is not None else None
        # every mutation answers only JSON, and the panel's guard reads the header even where
        # there is no body (a DELETE), as the web page's own client does
        headers = {"Content-Type": "application/json"} if data is not None or method != "GET" else {}
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            try:
                obj = json.loads(e.read().decode("utf-8", "replace"))
            except ValueError:
                obj = {}
            err = obj.get("error")
            errors = obj.get("errors") or ([err["message"]] if isinstance(err, dict) else [e.reason])
            raise ApiError("; ".join(str(x) for x in errors), errors, e.code) from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise ApiError(f"the panel is not answering: {e}") from None

    def get(self, path: str):
        return self.request("GET", path)

    def post(self, path: str, body):
        return self.request("POST", path, body)

    def delete(self, path: str):
        return self.request("DELETE", path)

    def state(self):
        return self.get("/api/state")

    def fields(self):
        return self.get("/api/fields")["fields"]

    def defaults(self):
        return self.get("/api/defaults")

    def profiles(self):
        return self.get("/api/profiles")["profiles"]

    def load_profile(self, name: str):
        return self.get(f"/api/profile?name={urllib.parse.quote(name)}")["config"]

    def logs(self, after: int | None = None, limit: int = 300):
        query = f"limit={limit}" if after is None else f"after={after}&limit={limit}"
        return self.get(f"/api/logs?{query}")

    def server_metrics(self):
        return self.get("/api/metrics")

    def model_info(self, path: str):
        return self.get(f"/api/model-info?path={urllib.parse.quote(path, safe='')}")

    def save_profile(self, name: str, config: dict):
        return self.post("/api/profiles", {"name": name, "config": config})

    def delete_profile(self, name: str):
        return self.delete(f"/api/profiles?name={urllib.parse.quote(name)}")

    def models(self):
        return self.get("/api/models")

    def detect_models(self, folder: str, config: dict):
        return self.post("/api/models/detect", {"path": folder, "config": config})

    def engine(self):
        return self.get("/api/engine")

    def set_engine(self, engine_bin: str):
        return self.post("/api/engine", {"engine_bin": engine_bin})

    def register_model(self, name: str, config: dict, engine_bin: str | None = None):
        body = {"name": name, "config": config}
        if engine_bin is not None:
            body["engine_bin"] = engine_bin
        return self.post("/api/models", body)

    def forget_model(self, name: str):
        return self.delete(f"/api/models?name={urllib.parse.quote(name)}")

    def import_config(self, path: str):
        return self.post("/api/config/import", {"path": path})

    def export_config(self, path: str, config: dict, overwrite: bool = False):
        return self.post("/api/config/export", {"path": path, "config": config, "overwrite": overwrite})

    def start(self, config: dict, name: str, engine_bin: str | None = None):
        body = {"config": config, "name": name}
        if engine_bin is not None:
            body["engine_bin"] = engine_bin
        return self.post("/api/start", body)

    def stop(self):
        return self.post("/api/stop", {})

    def panel_port(self, port: int):
        return self.post("/api/panel-port", {"port": port})