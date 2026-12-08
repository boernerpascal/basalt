"""Basalt Controller -- the terminal: the control panel's form, profiles, lifecycle and log in a curses screen,
over the same loopback API the web page and the native window use.

Design: the window's own logic in a terminal -- the panel's field definitions (/api/fields) as the single source
of the form, desktop/forms.py for every mapping and warning the window does, the same six pages (Overview, Model,
Generation, Server, Advanced, Logs), and the same contract: attaching to a panel that already runs on this PC,
or starting one as its daemon; quitting the terminal leaves the panel and the server it started on. The model and
the frame below are plain Python -- a test drives them without a display; only run() needs a terminal.

Keys (also on the help page, ?):
  Tab            next page                1..6         jump to a page
  Up / Down      move between rows        Enter        edit a field, pick a row
  Left / Right   cycle a select's options Esc          close an overlay, cancel an edit, clear a message
  p / s / d      profile: pick / save / delete          i / o   import / export a config file
  M / R / F      registered model: pick / register / forget
  g / X          start / stop the server                m         move the panel's port
  w              the endpoint, to open in a browser     q         quit
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time

from . import forms
from .api import Api, ApiError

POLL_S = 1.5                       # how often the panel's state and log are asked for
LOG_LINES_MAX = 400                # the log page keeps a bounded view, like the window's
RECENT_MAX = 20                    # the overview's activity card reads the last few
INFO_DEBOUNCE_S = 0.35             # a typed model path is asked about once it rests
PROFILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
STATE_TEXT = {"stopped": "Stopped", "starting": "Starting", "loading": "Loading", "ready": "Ready",
              "stopping": "Stopping", "failed": "Failed", "offline": "Panel offline"}
RUNNING_STATES = ("starting", "loading", "ready", "stopping")
PAGES = ("overview", "model", "generation", "server", "advanced", "logs")
PAGE_TITLES = {"overview": "Overview", "model": "Model", "generation": "Generation",
               "server": "Server", "advanced": "Advanced", "logs": "Logs"}
GROUP_TITLES = {"model": "Model", "sample": "Generation", "server": "Server",
                "mem": "Memory and cache", "draft": "Drafting and prompt"}
PAGE_GROUPS = {"model": ("model",), "generation": ("sample",), "server": ("server",),
               "advanced": ("mem", "draft")}
PAGE_HINTS = {
    "overview": "p profile  s save  d delete  i import  o export  M models  R register  F forget  g start  X stop  m port  ? help",
    "model": "Up/Down move  Enter edit  Left/Right cycle  p profile  s save  g start  X stop  ? help",
    "generation": "Up/Down move  Enter edit  Left/Right cycle  p profile  s save  g start  X stop  ? help",
    "server": "Up/Down move  Enter edit  Left/Right cycle  p profile  s save  m port  ? help",
    "advanced": "Up/Down move  Enter edit  Left/Right cycle  p profile  s save  g start  X stop  ? help",
    "logs": "Up/Down scroll  f follow  p profile  s save  g start  X stop  ? help",
}


class Tui:
    """The terminal UI's model: one config object the form edits, the panel's state behind it, the keys that
    drive both. Everything here is plain Python; run() is the only part that needs a terminal."""

    def __init__(self, api: Api, panel_port: int):
        self.api = api
        self.panel_port = panel_port
        self.fields: list[dict] = []
        self.base: dict | None = None
        self.defaults: dict | None = None
        self.defaults_error = ""
        self.values: dict[str, str] = {}          # field key -> the string the form holds
        self.profile_sel = ""                     # the profile the dropdown stands on; "" is new settings
        self.name_entry = ""                      # the name a Save would use
        self.saved_json: str | None = None
        self.running_json: str | None = None
        self.model_info: dict | None = None
        self.profiles: list[dict] = []
        self.models: list[dict] = []
        self.model_sel = ""                       # the registered model the dropdown stands on
        self.state: dict = {"state": "stopped"}
        self.log_lines: list[dict] = []
        self.recent: list[dict] = []
        self.log_cursor = 0
        self.log_scroll = 0                       # the log page's top offset; follow parks it at the bottom
        self.follow = True
        self.page = "overview"
        self.focus: dict[str, int] = {p: 0 for p in PAGES}
        self.overlay: dict | None = None          # the open picker/confirm/help, or None
        self.input_mode: dict | None = None       # the open text edit: title, text, pos, on_done
        self.message: tuple | None = None         # (kind, text), until replaced or cleared
        self.port_warning = ""
        self.port_warn_dismissed = False
        self.busy = False
        self.quit_requested = False
        self.lock = threading.Lock()
        self.inbox: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._poll_state: dict | None = None
        self._pending: list[dict] = []
        self._info_path: str | None = None
        self._info_deadline = 0.0
        self._content_h = 10

    # --- the plumbing ---------------------------------------------------------------
    def _spawn(self, fn) -> None:
        threading.Thread(target=fn, daemon=True).start()

    def _post(self, fn) -> None:
        self.inbox.put(fn)

    def drain(self) -> None:
        """Run everything the workers posted, on this thread -- the terminal's one pair of hands."""
        while True:
            try:
                fn = self.inbox.get_nowait()
            except queue.Empty:
                return
            fn()

    def _say(self, kind: str, text: str) -> None:
        self.message = (kind, text)

    def shutdown(self) -> None:
        self._stop.set()

    # --- the panel's answers ----------------------------------------------------------
    def bootstrap(self) -> None:
        """What every view opens with: the fields, the machine's defaults, the profiles and the registry."""
        self.fields = self.api.fields()
        try:
            d = self.api.defaults()
            self.defaults = d.get("config")
            self.defaults_error = str(d.get("error") or "")
        except ApiError:
            self.defaults = None
            self.defaults_error = ""
        try:
            self.profiles = self.api.profiles()
        except ApiError:
            self.profiles = []
        try:
            self.models = self.api.models()["models"]
        except ApiError:
            self.models = []
        self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
        self.saved_json = None
        if self.defaults_error:
            self._say("warn", f"the defaults file could not be read: {self.defaults_error}; the form opens empty")

    def refresh_profiles(self) -> None:
        self._spawn(self._refresh_profiles_work)

    def _refresh_profiles_work(self) -> None:
        try:
            profiles = self.api.profiles()
        except ApiError:
            return
        self._post(lambda: setattr(self, "profiles", profiles))

    def _poll_loop(self) -> None:
        """The state and the log, asked for on a clock of their own. The log cursor moves here, before the next
        poll may start: a poll whose lines are still on their way to the view cannot fetch them twice."""
        while not self._stop.is_set():
            try:
                st = self.api.state()
            except ApiError:
                st = {"state": "offline"}
                lines = []
            else:
                lines = []
                try:
                    r = self.api.logs(self.log_cursor)
                    lines = r.get("lines", [])
                    self.log_cursor = max(self.log_cursor, int(r.get("last") or 0))
                except ApiError:
                    pass
            with self.lock:
                self._poll_state = st
                self._pending.extend(lines)
            self._stop.wait(POLL_S)

    def tick(self) -> None:
        """One turn of the main loop: the poll's answers land, the workers' posts run, a rested model path is
        asked about."""
        with self.lock:
            if self._poll_state is not None:
                self.state = self._poll_state
                self._poll_state = None
            lines, self._pending = self._pending, []
        self.apply_state(self.state)
        if lines:
            self.append_log(lines)
        self.drain()
        self._check_info()

    def apply_state(self, st: dict) -> None:
        rc = st.get("running_config")
        self.running_json = json.dumps(rc, sort_keys=True) if rc else None
        self.port_warning = str(st.get("port_warning") or "")
        cp = st.get("controller_port")
        if isinstance(cp, int) and cp > 0:
            self.panel_port = cp

    def append_log(self, lines: list[dict]) -> None:
        self.log_lines.extend(lines)
        del self.log_lines[:-LOG_LINES_MAX]
        self.recent.extend(lines)
        del self.recent[:-RECENT_MAX]

    # --- the form -------------------------------------------------------------------
    def _apply_config(self, cfg) -> None:
        self.base = cfg
        for f in self.fields:
            self.values[f["key"]] = forms.read_value(cfg, f)
        self._schedule_info()

    def _schedule_info(self) -> None:
        """The model file's own words follow the typed path, once it rests."""
        self._info_path = self.values.get("model", "").strip()
        self._info_deadline = time.time() + INFO_DEBOUNCE_S

    def _check_info(self) -> None:
        if not self._info_path or self._info_deadline == 0.0 or time.time() < self._info_deadline:
            return
        path, self._info_path, self._info_deadline = self._info_path, None, 0.0
        self._spawn(lambda: self._info_work(path))

    def _info_work(self, path: str) -> None:
        try:
            info = self.api.model_info(path)
        except ApiError as e:
            info = {"error": str(e)}
        self._post(lambda: self._info_done(path, info))

    def _info_done(self, path: str, info: dict) -> None:
        if path != self.values.get("model", "").strip():
            return                                   # the path moved on while the panel answered
        self.model_info = info

    def _canonical(self, cfg) -> str:
        """What the form's rebuild of `cfg` says, as one string: a file that keeps a form key somewhere else,
        or in another order, holds the same settings, and must not read as unsaved changes."""
        rebuilt, _ = forms.build_config(cfg, self.fields, self.values)
        return json.dumps(rebuilt, sort_keys=True)

    def _build(self):
        return forms.build_config(self.base, self.fields, self.values)

    def notes(self) -> str:
        cfg, _ = self._build()
        cur = json.dumps(cfg, sort_keys=True)
        running = self.state.get("state") in RUNNING_STATES
        if running and self.running_json and cur != self.running_json:
            return "the settings changed: stop and start again to apply them"
        if not running and self.saved_json and cur != self.saved_json:
            return "unsaved changes to this profile"
        return ""

    def warnings(self) -> dict:
        return forms.field_warnings(self.values, self.model_info, self.panel_port)

    def placeholders(self) -> dict:
        return forms.placeholders(self.fields, self.model_info)

    def summary(self) -> str:
        v = self.values
        model = v.get("model", "").strip()
        host = v.get("host", "").strip() or "127.0.0.1"
        port = v.get("port", "").strip() or "8080"
        return (f"model {forms.basename(model) if model else 'none'}   ·   "
                f"gpu {v.get('gpu', '').strip() or 'default'}   ·   "
                f"context {v.get('max-context', '').strip() or 'default 8192'} tokens   ·   "
                f"http://{forms.url_host(host)}:{port}/")

    def _field_of(self, key: str) -> dict | None:
        return next((f for f in self.fields if f["key"] == key), None)

    # --- prompts and confirmations ----------------------------------------------------
    def _prompt(self, title: str, initial: str, on_done) -> None:
        self.input_mode = {"title": title, "text": initial, "pos": len(initial), "on_done": on_done}

    def _confirm(self, text: str, on_yes) -> None:
        self.overlay = {"kind": "confirm", "text": text, "on_yes": on_yes}

    def _picker(self, title: str, items: list, on_pick, allow_delete: bool = False) -> None:
        self.overlay = {"kind": "picker", "title": title, "items": list(items), "cursor": 0,
                        "on_pick": on_pick, "allow_delete": allow_delete}

    # --- profiles ---------------------------------------------------------------------
    def _pick_profile(self) -> None:
        items = [""] + [str(p["name"]) for p in self.profiles]
        self._picker("profiles  (Enter loads, d deletes, Esc cancels)", items, self._load_profile_choice,
                     allow_delete=True)

    def _load_profile_choice(self, i: int) -> None:
        name = self.overlay_items()[i] if i < len(self.overlay["items"]) else ""
        self.overlay = None
        if not name:
            self.profile_sel = ""
            self.name_entry = ""
            self.saved_json = None
            self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
            self._say("ok", "new settings (not saved)")
            return
        self._spawn(lambda: self._load_profile_work(name))

    def overlay_items(self) -> list:
        ov = self.overlay or {}
        return ov.get("items", [])

    def _load_profile_work(self, name: str) -> None:
        try:
            cfg = self.api.load_profile(name)
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._profile_loaded(name, cfg))

    def _profile_loaded(self, name: str, cfg) -> None:
        self.profile_sel = name
        self.name_entry = name
        self._apply_config(cfg)
        self.saved_json = self._canonical(cfg)
        self._say("ok", f"profile {name} loaded")

    def _save(self) -> None:
        cfg, errors = self._build()
        if errors:
            return self._say("err", "; ".join(errors))
        self._prompt("profile name", self.name_entry or self.profile_sel,
                     lambda name: self._spawn(lambda: self._save_work(name, cfg)))

    def _save_work(self, name: str, cfg) -> None:
        name = name.strip()
        if not PROFILE_NAME.fullmatch(name):
            self._post(lambda: self._say("err", "name the profile: 1..64 letters, digits, dots, dashes or "
                                                "underscores, starting with a letter or digit"))
            return
        try:
            self.api.save_profile(name, cfg)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._after_save(name, cfg))

    def _after_save(self, name: str, cfg) -> None:
        self.base = cfg
        self.profile_sel = name
        self.name_entry = name
        self.saved_json = self._canonical(cfg)
        self._say("ok", f"profile {name} saved; Basalt validates it on every start")
        self.refresh_profiles()

    def _delete_profile(self) -> None:
        if not self.profile_sel:
            return self._say("err", "no profile is selected")
        name = self.profile_sel
        self._confirm(f"Delete the profile {name}? The model pack is not touched. (y/n)",
                      lambda: self._spawn(lambda: self._delete_profile_work(name)))

    def _delete_profile_work(self, name: str) -> None:
        try:
            self.api.delete_profile(name)
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._after_delete(name))

    def _after_delete(self, name: str) -> None:
        # the deleted profile is gone from the dropdown; if the form stood on it, it must not stay there either
        if self.profile_sel == name:
            self.profile_sel = ""
            self.name_entry = ""
            self.saved_json = None
            self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
        self._say("ok", f"profile {name} deleted")
        self.refresh_profiles()

    # --- registered models --------------------------------------------------------------
    def _pick_model(self) -> None:
        if not self.models:
            return self._say("err", "none registered yet: register the current settings with R")
        self._picker("registered models  (Enter loads, Esc cancels)",
                     [str(m["name"]) for m in self.models], self._load_model_choice)

    def _load_model_choice(self, i: int) -> None:
        items = self.overlay_items()
        self.overlay = None
        if not 0 <= i < len(items):
            return
        name = items[i]
        m = next((m for m in self.models if str(m["name"]) == name), None)
        if m is None:
            return
        self.model_sel = name
        self._apply_config(json.loads(json.dumps(m["config"])))
        self._say("ok", f"registered model {name} loaded")

    def _register(self) -> None:
        self._prompt("register the current settings as", "",
                     lambda t: self._spawn(lambda: self._register_work(t)))

    def _register_work(self, name: str) -> None:
        name = name.strip()
        cfg, errors = self._build()
        if not name:
            self._post(lambda: self._say("err", "a registered model needs a name"))
            return
        if errors:
            self._post(lambda: self._say("err", "; ".join(errors)))
            return
        try:
            self.api.register_model(name, cfg)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return

        def done():
            self.model_sel = name
            self._spawn(self._load_models_work)
            self._say("ok", f"registered {name}")
        self._post(done)

    def _load_models_work(self) -> None:
        try:
            models = self.api.models()["models"]
        except ApiError:
            return
        self._post(lambda: setattr(self, "models", models))

    def _forget_model(self) -> None:
        if not self.model_sel:
            return self._say("err", "no registered model is selected")
        name = self.model_sel
        self._confirm(f"Forget {name}? The registered settings go with it. (y/n)",
                      lambda: self._spawn(lambda: self._forget_model_work(name)))

    def _forget_model_work(self, name: str) -> None:
        try:
            self.api.forget_model(name)
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._say("err", message))
            return

        def done():
            self._spawn(self._load_models_work)
            if self.model_sel == name:
                self.model_sel = ""
            self._say("ok", f"forgot {name}")
        self._post(done)

    # --- import and export ---------------------------------------------------------------
    def _import(self) -> None:
        self._prompt("config file to import", "",
                     lambda t: self._spawn(lambda: self._import_work(t)))

    def _import_work(self, path: str) -> None:
        path = path.strip()
        if not path:
            self._post(lambda: self._say("err", "name the config file to import first"))
            return
        try:
            r = self.api.import_config(path)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._import_done(path, r))

    def _import_done(self, path: str, r) -> None:
        self._apply_config(r["config"])
        self.saved_json = self._canonical(r["config"])
        # the import is new settings: it must not stay tied to the profile that was selected, or a later Save
        # would overwrite that profile with the imported config
        stem = forms.basename(path).removesuffix(".json")
        self.profile_sel = ""
        self.name_entry = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in stem)[:64]
        self._say("ok", "; ".join(r.get("notes") or ["the config loaded"]))

    def _export(self) -> None:
        cfg, errors = self._build()
        if errors:
            return self._say("err", "; ".join(errors))
        self._prompt("export the config to (a .json path)", "",
                     lambda p: self._spawn(lambda: self._export_work(p, cfg, False)))

    def _export_work(self, path: str, cfg, overwrite: bool) -> None:
        path = path.strip()
        if not path.lower().endswith(".json"):
            self._post(lambda: self._say("err", "the export path must end in .json"))
            return
        try:
            r = self.api.export_config(path, cfg, overwrite)
        except ApiError as e:
            if e.status == 409 and not overwrite:
                message = f"{e.message} Replace it? (y/n)"
                self._post(lambda: self._confirm(message,
                                                 lambda: self._spawn(lambda: self._export_work(path, cfg, True))))
            else:
                errors = "; ".join(e.errors)
                self._post(lambda: self._say("err", errors))
            return
        self._post(lambda: self._say("ok", f"{r.get('exported', path)} is a v2 config"))

    # --- the server's lifecycle ------------------------------------------------------------
    def _start(self) -> None:
        if self.busy:
            return self._say("warn", "one action at a time: wait for the running one")
        if self.state.get("state") == "offline":
            return self._say("err", "the panel is not answering: it may have ended, or moved")
        cfg, errors = self._build()
        if errors:
            return self._say("err", "; ".join(errors))
        if not self.values.get("model", "").strip():
            return self._say("err", "name the model file first")
        self.busy = True
        name = self.profile_sel or self.name_entry
        self._spawn(lambda: self._start_work(cfg, name))

    def _start_work(self, cfg, name: str) -> None:
        try:
            r = self.api.start(cfg, name)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._start_done(False, message))
            return
        self._post(lambda: self._start_done(True, "", r))

    def _start_done(self, ok: bool, message: str, status=None) -> None:
        self.busy = False
        if ok:
            # the panel resolved the form's relative paths into the run config: the form keeps what it runs,
            # so a clean start does not read as changed settings
            inner = status.get("status") if isinstance(status, dict) else None
            run = inner.get("running_config") if isinstance(inner, dict) else None
            models = run.get("models") if isinstance(run, dict) else None
            if isinstance(models, list) and models and isinstance(models[0], dict):
                model = models[0].get("model")
                if isinstance(model, str) and model:
                    self.base = run
                    self.values["model"] = model
                    self._schedule_info()
            self._say("ok", "starting the server")
        else:
            self._say("err", message)

    def _stop_server(self) -> None:
        if self.busy:
            return self._say("warn", "one action at a time: wait for the running one")
        if self.state.get("state") == "offline":
            return self._say("err", "the panel is not answering: it may have ended, or moved")
        self.busy = True
        self._spawn(self._stop_work)

    def _stop_work(self) -> None:
        try:
            self.api.stop()
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._stop_done(message))
            return
        self._post(lambda: self._stop_done(""))

    def _stop_done(self, message: str) -> None:
        self.busy = False
        if message:
            self._say("err", message)

    def _move_port(self) -> None:
        self._prompt("the panel's new port", str(self.panel_port), self._move_port_work)

    def _move_port_work(self, raw: str) -> None:
        try:
            port = int(raw.strip())
        except ValueError:
            self._post(lambda: self._say("err", "the panel's port is a whole number 1..65535"))
            return
        if not 1 <= port <= 65535:
            self._post(lambda: self._say("err", "the panel's port is a whole number 1..65535"))
            return
        self._spawn(lambda: self._move_port_send(port))

    def _move_port_send(self, port: int) -> None:
        try:
            r = self.api.panel_port(port)
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._moved(r))

    def _moved(self, r) -> None:
        if r.get("moved"):
            self.panel_port = int(r["port"])
            self.api = Api(self.api.url.rsplit(":", 1)[0] + ":" + str(r["port"]))
            self._say("ok", f"the panel moves to port {r['port']}")
        else:
            self._say("ok", f"the panel already listens on {r['port']}")

    def _show_endpoint(self) -> None:
        st = self.state
        if st.get("endpoint"):
            self._say("ok", f"the API is at {st['endpoint']}v1 -- open it in a browser")
        else:
            v = self.values
            host = v.get("host", "").strip() or "127.0.0.1"
            port = v.get("port", "").strip() or "8080"
            self._say("ok", f"the server will listen on http://{forms.url_host(host)}:{port}/ once it starts")

    # --- the rows of each page -------------------------------------------------------------
    def page_rows(self, page: str | None = None) -> list:
        """The focusable rows of a page, as (kind, payload): what Up/Down moves over and Enter acts on.
        The overview's rows jump to their section like the page's edit buttons; the settings pages list the
        fields of their groups, with the group titles between them."""
        page = page or self.page
        if page == "overview":
            v = self.values
            return [
                ("profile", f"Profile:  {self.profile_sel or 'New settings (not saved)'}"),
                ("models", f"Registered model:  {self.model_sel or '— none registered —'}"),
                ("jump", ("model", f"GPU:  {v.get('gpu', '').strip() or 'default'}")),
                ("jump", ("model", f"Context:  {v.get('max-context', '').strip() or 'default 8192'} tokens")),
                ("jump", ("model", f"Concurrency:  {v.get('max-running', '').strip() or 'the model\u2019s most'}")),
                ("jump", ("model", f"KV format:  {v.get('kv', '').strip() or 'the model\u2019s'}")),
                ("jump", ("server", f"Endpoint:  http://{forms.url_host(v.get('host', '').strip() or '127.0.0.1')}"
                                    f":{v.get('port', '').strip() or '8080'}/")),
            ]
        if page == "logs":
            return []
        rows: list = []
        for group in PAGE_GROUPS[page]:
            rows.append(("header", GROUP_TITLES[group]))
            for f in self.fields:
                if f["group"] == group:
                    rows.append(("field", f))
        if page == "advanced":
            rows.append(("header", "Kept from the imported file"))
            rows.append(("kept", None))
        return rows

    def _focus_rows(self) -> list:
        """The focusable rows of the current page (headers and the kept block are not focus stops)."""
        return [r for r in self.page_rows() if r[0] in ("profile", "models", "jump", "field")]

    def _move_focus(self, delta: int) -> None:
        rows = self._focus_rows()
        if not rows:
            return
        i = min(max(self.focus[self.page] + delta, 0), len(rows) - 1)
        self.focus[self.page] = i

    def _focused_field(self) -> dict | None:
        rows = self._focus_rows()
        if not rows:
            return None
        i = min(self.focus[self.page], len(rows) - 1)
        row = rows[i]
        return row[1] if row[0] == "field" else None

    def _show_page(self, name: str) -> None:
        if name not in PAGES:
            return
        self.page = name
        self.overlay = None
        self.input_mode = None
        if name == "logs" and self.follow:
            self.log_scroll = max(0, len(self.log_lines))

    # --- keys --------------------------------------------------------------------------------
    def key(self, sym: str | None) -> None:
        if sym is None:
            return
        if self.input_mode is not None:
            return self._input_key(sym)
        if self.overlay is not None:
            return self._overlay_key(sym)
        if sym == "esc":
            if self.message:
                self.message = None
            elif self.port_warning and not self.port_warn_dismissed:
                self.port_warn_dismissed = True
            return
        if sym == "?":
            self.overlay = {"kind": "help"}
            return
        if sym == "q":
            return self._quit()
        if sym == "tab":
            return self._show_page(PAGES[(PAGES.index(self.page) + 1) % len(PAGES)])
        if sym in "123456":
            return self._show_page(PAGES[int(sym) - 1])
        if sym == "g":
            return self._start()
        if sym == "X":
            return self._stop_server()
        if sym == "m":
            return self._move_port()
        if sym == "w":
            return self._show_endpoint()
        # the form's own actions, from any page: they act on the form, not on the page it shows
        if sym == "p":
            return self._pick_profile()
        if sym == "s":
            return self._save()
        if sym == "d":
            return self._delete_profile()
        if sym == "i":
            return self._import()
        if sym == "o":
            return self._export()
        if sym == "M":
            return self._pick_model()
        if sym == "R":
            return self._register()
        if sym == "F":
            return self._forget_model()
        if self.page == "overview":
            return self._overview_key(sym)
        if self.page == "logs":
            return self._logs_key(sym)
        return self._settings_key(sym)

    def _quit(self) -> None:
        """Quitting leaves the panel and its server on, like closing the window: a running server is asked
        about first, so a stray q does not walk away from it."""
        if self.state.get("state") in RUNNING_STATES:
            self._confirm("Basalt keeps running: quitting this terminal does not stop the server. Quit anyway? (y/n)",
                          self._really_quit)
        else:
            self._really_quit()

    def _really_quit(self) -> None:
        self.overlay = None
        self.quit_requested = True

    def _overview_key(self, sym: str) -> None:
        if sym in ("up", "down"):
            return self._move_focus(-1 if sym == "up" else 1)
        if sym == "enter":
            rows = self._focus_rows()
            if not rows:
                return
            row = rows[min(self.focus[self.page], len(rows) - 1)]
            if row[0] == "profile":
                self._pick_profile()
            elif row[0] == "models":
                self._pick_model()
            elif row[0] == "jump":
                self._show_page(row[1][0])

    def _settings_key(self, sym: str) -> None:
        if sym in ("up", "down"):
            return self._move_focus(-1 if sym == "up" else 1)
        if sym not in ("enter", "left", "right"):
            return
        f = self._focused_field()
        if f is None:
            return
        if sym == "enter":
            if f["type"] in ("select", "tri"):
                values, _ = self._option_values(f)
                self._picker(f"{f['label']}  (Enter picks, Esc cancels)", values,
                             lambda i: self._set_field(f, values[i]))
            else:
                self._prompt(f["label"], self.values.get(f["key"], ""),
                             lambda text, f=f: self._set_field(f, text))
        else:
            values, _ = self._option_values(f)
            if len(values) < 2:
                return
            cur = self.values.get(f["key"], "")
            i = values.index(cur) if cur in values else -1
            i = (i + (1 if sym == "right" else -1)) % len(values)
            self._set_field(f, values[i])

    def _option_values(self, f: dict) -> tuple[list, list]:
        """(the values, the labels) of a select/tri field, an imported value outside its list appended at the
        end, as the window does: the form never loses a value it was given."""
        values, extra = forms.combo_extras(f["options"], self.values.get(f["key"], ""))
        labels = {v: t for v, t in f["options"]}
        return values, [labels.get(v, f"{v} (kept from the file)") for v in values]

    def _set_field(self, f: dict, value: str) -> None:
        self.values[f["key"]] = str(value)
        if f["key"] == "model":
            self._schedule_info()

    def _logs_key(self, sym: str) -> None:
        if sym == "up":
            self.follow = False
            self.log_scroll = max(0, self.log_scroll - 1)
        elif sym == "down":
            self.follow = False
            limit = max(0, len(self.log_lines) - 1)
            self.log_scroll = min(self.log_scroll + 1, limit)
        elif sym == "f":
            self.follow = not self.follow
            if self.follow:
                self.log_scroll = max(0, len(self.log_lines))

    def _input_key(self, sym: str) -> None:
        im = self.input_mode
        if sym == "esc":
            self.input_mode = None
            return
        if sym == "enter":
            text = im["text"]
            self.input_mode = None
            im["on_done"](text)
            return
        if sym == "left":
            im["pos"] = max(0, im["pos"] - 1)
        elif sym == "right":
            im["pos"] = min(len(im["text"]), im["pos"] + 1)
        elif sym in ("backspace", "bs"):
            if im["pos"] > 0:
                im["text"] = im["text"][:im["pos"] - 1] + im["text"][im["pos"]:]
                im["pos"] -= 1
        elif sym == "delete":
            im["text"] = im["text"][:im["pos"]] + im["text"][im["pos"] + 1:]
        elif sym == "home":
            im["pos"] = 0
        elif sym == "end":
            im["pos"] = len(im["text"])
        elif len(sym) == 1 and sym.isprintable():
            im["text"] = im["text"][:im["pos"]] + sym + im["text"][im["pos"]:]
            im["pos"] += 1

    def _overlay_key(self, sym: str) -> None:
        ov = self.overlay
        kind = ov["kind"]
        if kind == "help":
            self.overlay = None
            return
        if kind == "confirm":
            if sym in ("y", "Y"):
                self.overlay = None
                ov["on_yes"]()
            elif sym in ("n", "N", "esc", "q"):
                self.overlay = None
            return
        if kind == "picker":
            items = ov["items"]
            if sym in ("esc", "q"):
                self.overlay = None
            elif sym == "up":
                ov["cursor"] = max(0, ov["cursor"] - 1)
            elif sym == "down":
                ov["cursor"] = min(len(items) - 1, ov["cursor"] + 1)
            elif sym == "enter" and items:
                ov["on_pick"](ov["cursor"])
            elif sym == "d" and ov.get("allow_delete") and items:
                name = items[ov["cursor"]]
                if name:
                    self._confirm(f"Delete the profile {name}? (y/n)",
                                  lambda: self._delete_from_picker(name))
            return

    def _delete_from_picker(self, name: str) -> None:
        self._spawn(lambda: self._delete_profile_work(name))

    # --- the frame: what the terminal shows, as lines of (text, style) segments -------------
    def frame(self, w: int, h: int) -> list:
        """The whole screen as lines of (text, style) segments. Plain data: a test reads it without a display,
        and run() is the only thing that turns it into curses calls."""
        if w < 40 or h < 12:
            return [[("the terminal is too small: the panel needs at least 40x12", "err")]]
        lines: list = []
        lines.append(self._header_line(w))
        lines.append(self._nav_line(w))
        lines.append(self._banner_line(w, self.port_warning if not self.port_warn_dismissed else "", "warn", "!"))
        kind, text = self.message if self.message else ("", "")
        lines.append(self._banner_line(w, text, kind, ">"))
        bottom = self._bottom_lines(w)
        self._content_h = max(1, h - 4 - len(bottom))
        lines.extend(self._content_lines(w, self._content_h))
        lines.extend(bottom)
        if self.overlay is not None:
            self._draw_overlay(lines, w, h)
        while len(lines) < h:
            lines.append([])
        return lines[:h]

    def _bottom_lines(self, w: int) -> list:
        """The rows under the content: the summary with its note, the hint line, and the input when one is
        open. The note takes a row of its own when the summary and it do not fit side by side."""
        bottom: list = []
        summary, notes = self.summary(), self.notes()
        note_style = "warn" if "changed" in notes else "dim"
        if notes and len(summary) + 3 + len(notes) <= w - 2:
            bottom.append(self._clip([(f" {summary}", "dim"), (f"   {notes}", note_style)], w))
        else:
            bottom.append(self._clip([(f" {summary}", "dim")], w))
            if notes:
                bottom.append(self._clip([(f" {notes}", note_style)], w))
        bottom.append(self._hint_line(w))
        if self.input_mode is not None:
            bottom.append(self._input_line(w))
        return bottom

    def _header_line(self, w: int) -> list:
        st = self.state.get("state", "stopped")
        state_style = {"ready": "ok", "failed": "err", "offline": "err",
                       "loading": "warn", "starting": "warn", "stopping": "warn"}.get(st, "dim")
        segs = [(" Basalt", "accent"), (" / Controller", "title"), ("  (terminal)", "dim"), ("   ", "text")]
        segs.append((STATE_TEXT.get(st, st), state_style))
        ep = self.state.get("endpoint")
        if ep and st in ("loading", "ready"):
            segs.append((f"   API: {ep}v1", "dim"))
        segs.append((f"   panel:{self.panel_port}", "dim"))
        if self.busy:
            segs.append(("   [working]", "warn"))
        return self._clip(segs, w)

    def _nav_line(self, w: int) -> list:
        segs = []
        for i, p in enumerate(PAGES, 1):
            mark = f"[{i} {PAGE_TITLES[p]}]"
            if p == self.page:
                segs.append((mark, "accent"))
            else:
                segs.append((mark, "dim"))
            segs.append((" ", "text"))
        return self._clip(segs, w)

    def _banner_line(self, w: int, text: str, kind: str, mark: str) -> list:
        if not text:
            return []
        style = {"ok": "ok", "warn": "warn", "err": "err"}.get(kind, "text")
        return self._clip([(f"{mark} {text}", style)], w)

    def _content_lines(self, w: int, h: int) -> list:
        if self.page == "overview":
            return self._overview_content(w, h)
        if self.page == "logs":
            return self._logs_content(w, h)
        return self._settings_content(w, h)

    def _clip(self, segs: list, w: int) -> list:
        """One line's segments, cut to the screen's width."""
        out: list = []
        room = w - 1
        for text, style in segs:
            if room <= 0:
                break
            cut = text[:room]
            out.append((cut, style))
            room -= len(cut)
        return out or [("", "text")]

    def _focused(self, i: int) -> bool:
        return self.page != "logs" and i == min(self.focus.get(self.page, 0), max(0, len(self._focus_rows()) - 1))

    def _overview_content(self, w: int, h: int) -> list:
        lines: list = []
        rows = self._focus_rows()
        v = self.values
        info = self.model_info or {}
        # the profile and the registry, then the pack, then the configuration, then the state
        focus_i = 0
        for label, payload in (("profile", None), ("models", None)):
            row = rows[focus_i] if focus_i < len(rows) else (label, "")
            text = row[1]
            style = "sel" if self._focused(focus_i) else "text"
            lines.append(self._clip([(f" {text}", style)], w))
            focus_i += 1
        lines.append(self._clip([(" Model", "header")], w))
        name = info.get("name") or (forms.basename(v.get("model", "").strip())
                                    if v.get("model", "").strip() else "no model yet")
        lines.append(self._clip([(f"  {name}", "title")], w))
        chips: list = []
        if info.get("error"):
            chips.append((str(info["error"]), "err"))
        elif info.get("exists"):
            if info.get("arch"):
                chips.append((str(info["arch"]), "dim"))
            if info.get("size"):
                chips.append((f"{info['size'] / 1024 ** 3:.1f} GiB", "dim"))
            if (info.get("vision") or {}).get("projector"):
                chips.append(("vision projector", "ok"))
        if chips:
            segs = [("  ", "text")]
            for i, (text, style) in enumerate(chips):
                if i:
                    segs.append((" · ", "dim"))
                segs.append((text, style))
            lines.append(self._clip(segs, w))
        path = v.get("model", "").strip()
        if path:
            lines.append(self._clip([(f"  {path}", "dim")], w))
        lines.append(self._clip([(" Configuration", "header")], w))
        for _ in range(5):                       # the five jumping rows, as the overview draws them
            if focus_i >= len(rows):
                break
            row = rows[focus_i]
            text = row[1][1] if row[0] == "jump" else row[1]
            style = "sel" if self._focused(focus_i) else "text"
            lines.append(self._clip([(f"  {text}", style)], w))
            focus_i += 1
        lines.append(self._clip([(" Status", "header")], w))
        st = self.state
        state = st.get("state", "stopped")
        state_style = {"ready": "ok", "failed": "err", "offline": "err",
                       "loading": "warn", "starting": "warn", "stopping": "warn"}.get(state, "dim")
        segs = [(f"  {STATE_TEXT.get(state, state)}", state_style)]
        if state == "loading" and isinstance((st.get("load") or {}).get("percent"), (int, float)):
            segs.append((f"  loading the model: {round(st['load']['percent'])}%", "warn"))
        elif st.get("pid"):
            segs.append((f"  pid {st['pid']}", "dim"))
        if state == "failed" and st.get("error"):
            segs.append((f"  {st['error']}", "err"))
        lines.append(self._clip(segs, w))
        if self.recent:
            lines.append(self._clip([(" Recent activity", "header")], w))
            for e in self.recent[-6:][::-1]:
                stamp = time.strftime("%H:%M:%S", time.localtime(e.get("t", 0)))
                style = {"warn": "warn", "err": "err"}.get(e.get("lvl"), "dim")
                lines.append(self._clip([(f"  {stamp}  {e.get('msg', '')}", style)], w))
        return lines[:h]

    def _settings_content(self, w: int, h: int) -> list:
        lines: list = []
        rows = self.page_rows()
        warn = self.warnings()
        focus_i = 0
        for kind, payload in rows:
            if kind == "header":
                lines.append(self._clip([(f" {payload}", "header")], w))
                continue
            if kind == "kept":
                kept = forms.kept_entries(self.base or {}, self.fields)
                if not kept:
                    lines.append(self._clip([("  (the imported file keeps nothing beyond the form)", "dim")], w))
                for entry in kept:
                    lines.append(self._clip([(f"  {entry}", "dim")], w))
                continue
            f = payload
            foc = self._focused(focus_i)
            value = self.values.get(f["key"], "")
            ph = self.placeholders().get(f["key"], "")
            unit = f" ({f['unit']})" if f.get("unit") else ""
            if f["type"] in ("select", "tri"):
                labels = {v: t for v, t in f["options"]}
                shown = labels.get(value, f"{value} (kept from the file)" if value else "")
                shown = shown or (f["options"][0][1] if f["options"] else "")
            elif value:
                shown = value
            else:
                shown = ph or "—"
            # the label wears the field's warning, so what Basalt will refuse stays visible without focus
            field_warn = warn.get(f["key"])
            label_style = "sel" if foc else (field_warn[0] if field_warn else "text")
            value_style = "dim" if (not value and f["type"] not in ("select", "tri")) else ("sel" if foc else "text")
            lines.append(self._clip([(f"{f['label']}{unit}: ", label_style), (shown, value_style)], w))
            focus_i += 1
        return lines[:h]

    def _logs_content(self, w: int, h: int) -> list:
        if self.follow:
            self.log_scroll = max(0, len(self.log_lines) - h)
        self.log_scroll = min(self.log_scroll, max(0, len(self.log_lines) - 1)) if self.log_lines else 0
        lines: list = []
        visible = self.log_lines[self.log_scroll:self.log_scroll + h]
        if not visible:
            lines.append(self._clip([(" No output yet.", "dim")], w))
        for e in visible:
            stamp = time.strftime("%H:%M:%S", time.localtime(e.get("t", 0)))
            prefix = {"warn": "warning  ", "err": "error  "}.get(e.get("lvl"), "")
            style = {"warn": "warn", "err": "err"}.get(e.get("lvl"), "dim")
            lines.append(self._clip([(f" {stamp}  {e.get('src', '')}  {prefix}{e.get('msg', '')}", style)], w))
        st = self.state
        meta = []
        if st.get("engine_bin"):
            meta.append(f"engine: {st['engine_bin']}" + ("" if st.get("engine_bin_found") else " (missing)"))
        if st.get("data_dir"):
            meta.append(f"profiles: {st['data_dir']}")
        if meta:
            while len(lines) < h:
                lines.append([])
            lines[h - 1] = self._clip([(f" {'   ·   '.join(meta)}", "dim")], w)
        return lines[:h]

    def _hint_line(self, w: int) -> list:
        f = self._focused_field()
        if f is not None:
            warn = self.warnings().get(f["key"])
            if warn:
                return self._clip([(f" {warn[1]}", warn[0])], w)
            return self._clip([(f" {f.get('hint', '')}", "dim")], w)
        return self._clip([(f" {PAGE_HINTS.get(self.page, '')}", "dim")], w)

    def _input_line(self, w: int) -> list:
        im = self.input_mode
        if im is None:
            return []
        return self._clip([(f" {im['title']}: {im['text']}", "text")], w)

    def _draw_overlay(self, lines: list, w: int, h: int) -> None:
        """The open overlay, drawn over the content rows: a picker, a yes/no, or the help."""
        ov = self.overlay
        if ov["kind"] == "help":
            body = [("The terminal's keys", "header")]
            for keys, what in (
                ("Tab / 1-6", "the pages"), ("Up/Down", "move between rows"), ("Enter", "edit or pick"),
                ("Left/Right", "cycle a select's options"), ("Esc", "close, cancel, clear"),
                ("p s d", "profile: pick, save, delete"), ("i o", "import / export a config file"),
                ("M R F", "registered model: pick, register, forget"),
                ("g X", "start / stop the server"), ("m", "move the panel's port"),
                ("w", "the endpoint"), ("q", "quit (the server stays on)"),
            ):
                body.append((f"  {keys:<12} {what}", "text"))
            self._stamp_box(lines, w, h, body, min(w - 4, 60))
            return
        if ov["kind"] == "confirm":
            body = [(ov["text"], "text"), ("", "text"), ("  y: yes   n / Esc: no", "dim")]
            self._stamp_box(lines, w, h, body, min(w - 4, 70))
            return
        # the picker
        body = [(ov["title"], "header")]
        items = ov["items"]
        shown = items[:max(1, self._content_h - 2)]
        for i, item in enumerate(shown):
            label = item or "New settings (not saved)"
            style = "sel" if i == ov["cursor"] else "text"
            mark = ">" if i == ov["cursor"] else " "
            body.append((f" {mark} {label}", style))
        if len(items) > len(shown):
            body.append((f"  ... and {len(items) - len(shown)} more", "dim"))
        self._stamp_box(lines, w, h, body, min(w - 4, 70))

    def _stamp_box(self, lines: list, w: int, h: int, body: list, box_w: int) -> None:
        """Write the overlay's rows over the content, centred, with a border of the screen's own ground."""
        box_h = min(len(body) + 2, max(3, h - 6))
        top = max(4, (h - box_h) // 2)
        left = max(0, (w - box_w) // 2)
        border = ("+" + "-" * (box_w - 2) + "+", "dim")
        while len(lines) < top:
            lines.append([])
        for row in range(box_h):
            y = top + row
            while len(lines) <= y:
                lines.append([])
            if row == 0 or row == box_h - 1:
                lines[y] = [("", "text")] * left + [border]
                continue
            content = body[row - 1] if row - 1 < len(body) else ("", "text")
            text, style = content
            cut = text[:box_w - 5]
            inner = f"| {cut:<{box_w - 5}s} |"
            lines[y] = [("", "text")] * left + [(inner, style)]


# --- the terminal: the only part that needs one -------------------------------------------------

def _init_colors() -> dict:
    """The panel's language in the terminal's own palette: accent, ok, warn, err, dim. A terminal without
    colour keeps the structure and leans on bold and reverse."""
    import curses
    attrs = {"text": 0, "dim": curses.A_DIM, "title": curses.A_BOLD, "header": curses.A_BOLD,
             "accent": curses.A_BOLD, "ok": curses.A_BOLD, "warn": 0, "err": curses.A_BOLD, "sel": curses.A_REVERSE}
    if not curses.has_colors():
        attrs["accent"] |= curses.A_REVERSE
        attrs["err"] |= curses.A_REVERSE
        return attrs
    curses.start_color()
    try:
        curses.use_default_colors()
        bg = -1
    except curses.error:
        bg = curses.COLOR_BLACK
    for pair, (name, fg) in enumerate((("accent", curses.COLOR_CYAN), ("ok", curses.COLOR_GREEN),
                                       ("warn", curses.COLOR_YELLOW), ("err", curses.COLOR_RED)), 1):
        curses.init_pair(pair, fg, bg)
        attrs[name] = curses.color_pair(pair) | (curses.A_BOLD if name in ("accent", "ok", "err") else 0)
    return attrs


RAW_ARROWS = {(91, 65): "up", (79, 65): "up",                 # ESC [ A and ESC O A, and their kin:
              (91, 66): "down", (79, 66): "down",             # the arrows of a terminal that did not switch
              (91, 67): "right", (79, 67): "right",          # to the application mode its terminfo describes
              (91, 68): "left", (79, 68): "left",
              (91, 72): "home", (79, 72): "home",
              (91, 70): "end", (79, 70): "end"}


def _push_back(scr, key: int) -> None:
    """One key back to the screen's input: a window has no ungetch of its own and the module's needs the
    screen initscr made, so a test stands a recorder in through the window's own attribute."""
    import curses
    ungetch = getattr(scr, "ungetch", None)
    (ungetch or curses.ungetch)(key)


def _peek_arrow(scr) -> str | None:
    """An Esc the screen's terminfo did not decode: the bytes that follow are read a moment ahead, and an
    arrow in either of its two forms is returned. Anything else goes back to the screen as its own keys,
    and the Esc stands: a cancel must never eat what was typed after it."""
    import curses
    scr.timeout(20)
    try:
        second = scr.getch()
        if second == -1 or second not in (91, 79):            # ESC [ or ESC O heads an arrow
            if second != -1:
                _push_back(scr, second)
            return "esc"
        third = scr.getch()
        if third == -1:
            _push_back(scr, second)
            return "esc"
        sym = RAW_ARROWS.get((second, third))
        if sym is None:
            _push_back(scr, third)
            _push_back(scr, second)
            return "esc"
        return sym
    finally:
        scr.timeout(200)


def _symbol(key: int) -> str | None:
    """One getch() as the model's key names."""
    import curses
    if key == curses.KEY_UP:
        return "up"
    if key == curses.KEY_DOWN:
        return "down"
    if key == curses.KEY_LEFT:
        return "left"
    if key == curses.KEY_RIGHT:
        return "right"
    if key in (curses.KEY_ENTER, 10, 13):
        return "enter"
    if key == 27:
        return "esc"
    if key == 9:
        return "tab"
    if getattr(curses, "KEY_BTAB", None) is not None and key == curses.KEY_BTAB:
        return "shift-tab"
    if key in (curses.KEY_BACKSPACE, 8, 127):
        return "backspace"
    if key == curses.KEY_DC:
        return "delete"
    if key in (curses.KEY_HOME, 1):
        return "home"
    if key == curses.KEY_END:
        return "end"
    if key == curses.KEY_NPAGE:
        return "pgdn"
    if key == curses.KEY_PPAGE:
        return "pgup"
    if 32 <= key < 127:
        return chr(key)
    return None


def _draw(scr, tui: Tui, attrs: dict) -> None:
    import curses
    h, w = scr.getmaxyx()
    scr.erase()
    for y, segments in enumerate(tui.frame(w, h)):
        if y >= h:
            break
        x = 0
        for text, style in segments:
            if x >= w - 1:
                break
            chunk = text[:w - 1 - x]
            if chunk:
                try:
                    scr.addstr(y, x, chunk, attrs.get(style, 0))
                except curses.error:
                    pass
            x += len(text)
    # the cursor belongs to the input line, and nowhere else
    if tui.input_mode is not None:
        try:
            curses.curs_set(1)
            im = tui.input_mode
            cur_y = min(len(tui.frame(w, h)) - 1, h - 1)
            cur_x = min(w - 2, 1 + len(im["title"]) + 2 + im["pos"])
            scr.move(cur_y, cur_x)
        except curses.error:
            pass
    else:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
    scr.refresh()


def _loop(scr, tui: Tui) -> None:
    import curses
    try:
        curses.set_escdelay(50)              # a lone Esc is this TUI's cancel key: it must not wait a second
    except curses.error:
        pass
    attrs = _init_colors()
    curses.curs_set(0)
    while not tui.quit_requested and not tui._stop.is_set():
        tui.tick()
        _draw(scr, tui, attrs)
        scr.timeout(200)
        key = scr.getch()
        if key == curses.KEY_RESIZE:
            continue
        if key == 27:
            sym = _peek_arrow(scr)
        else:
            sym = _symbol(key)
            if sym is None:
                continue
        if sym == "pgup" or sym == "pgdn":
            delta = -10 if sym == "pgup" else 10
            if tui.page == "logs":
                tui.follow = False
                tui.log_scroll = max(0, tui.log_scroll + delta * max(1, tui._content_h))
            else:
                tui._move_focus(delta)
            continue
        tui.key(sym)


def run(api: Api, panel_port: int) -> int:
    """The terminal UI until quit: 0 when it ends of its own accord. The panel and the server it runs stay on,
    like the window's contract."""
    import curses
    import sys
    tui = Tui(api, panel_port)
    try:
        tui.bootstrap()
    except ApiError as e:
        print(f"[controller] error: {e}", file=sys.stderr)
        return 1
    threading.Thread(target=tui._poll_loop, daemon=True, name="tui-poll").start()
    try:
        curses.wrapper(_loop, tui)
    except KeyboardInterrupt:
        pass
    finally:
        tui.shutdown()
    return 0
