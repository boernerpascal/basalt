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
  PgUp / PgDn    move a page at a time    f            the log follows again
  p / s / d      profile: pick / save / delete          i / o   import / export a config file
  M / R / F      registered model: pick / register / forget
  g / X          start / stop the server                m         move the panel's port
  w              the endpoint, to open in a browser     q         quit

Look: the page's own, in the terminal's terms. serve/web/app.css states Basalt's tokens and PALETTE below
carries each one at the 256-colour entry nearest it; the marks are the ones every monospace font a terminal
runs carries, and no meaning rests on a mark alone -- a warning says "warn", the state says its word, and a
screen that is not UTF-8 draws plain ASCII instead. The screen's ground is Basalt's own, so its surfaces are
the design and not an accident of the terminal's theme.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
import unicodedata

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
# The keys each page answers to, and what the screen keeps when it is too narrow for all of them: the
# keys that move and the one that lists them all stay, and the page's own actions are what a narrow
# screen gives up first.
MOVE = [("Up/Down move", 5), ("Enter edit", 5), ("Left/Right cycle", 5)]
HELP = [("? help", 4)]
ACT = [("p profile", 2), ("s save", 2), ("d delete", 2), ("i import", 2), ("o export", 2),
       ("M models", 2), ("R register", 2), ("F forget", 2), ("g start", 3), ("X stop", 3), ("m port", 2)]
PAGE_KEYS = {
    "overview": [("p profile", 3), ("s save", 3), ("d delete", 3), ("i import", 2), ("o export", 2),
                 ("M models", 3), ("R register", 2), ("F forget", 2), ("g start", 4), ("X stop", 4),
                 ("m port", 2)] + HELP,
    "model": MOVE + [("p profile", 2), ("s save", 3), ("g start", 4), ("X stop", 4)] + HELP,
    "generation": MOVE + [("p profile", 2), ("s save", 3), ("g start", 4), ("X stop", 4)] + HELP,
    "server": MOVE + [("p profile", 2), ("s save", 3), ("m port", 4)] + HELP,
    "advanced": MOVE + [("p profile", 2), ("s save", 3), ("g start", 4), ("X stop", 4)] + HELP,
    "logs": [("Up/Down scroll", 5), ("f follow", 5), ("p profile", 2), ("s save", 3), ("g start", 4),
             ("X stop", 4)] + HELP,
}


# --- the design: Basalt's own tokens, marks and styles ------------------------------------------
# serve/web/app.css states the palette in its :root; every colour the terminal wears is one of those
# tokens, at the entry of the 256-colour palette nearest it. The hex is the source of truth, the number
# what the terminal draws -- so a change in the page's tokens has one place to be carried here.
PALETTE = {                        # name: (the token it is, its hex, the nearest 256-colour entry)
    "ground": ("--basalt-950", "#0E1114", 233),
    "surface": ("--basalt-900", "#151A1F", 234),
    "raised": ("--basalt-800", "#1D242B", 235),
    "line": ("--line", "#262E36", 236),
    "fg": ("--fg", "#E9ECEE", 255),
    "fg2": ("--fg-2", "#A7B0B8", 145),
    "fg3": ("--fg-3", "#7E8993", 245),
    "accent": ("--accent", "#FF7A3D", 209),
    "ember": ("--ember", "#F2662B", 202),
    "olivine": ("--olivine", "#A3B84B", 143),
    "sulfur": ("--sulfur", "#E9C341", 221),
    "garnet": ("--garnet", "#D93A5B", 161),
    "ink": ("the ember button's own text", "#1B0A04", 232),
}
IDX_OF = {name: entry[2] for name, entry in PALETTE.items()}

# The marks the screen draws. Every one is in the monospace fonts a terminal is likely to run -- DejaVu
# Sans Mono, Liberation Mono, Noto Sans Mono all carry these -- because a font without a glyph draws a
# box or breaks the cell grid. And no meaning rests on a mark alone: the word is always beside it, so a
# terminal that cannot draw one loses appearance and never function. A screen that is not UTF-8 gets
# plain ASCII instead, so nothing is ever drawn as a question mark.
MARKS_UNI = {"rule": "─", "vbar": "│", "tl": "┌", "tr": "┐", "bl": "└", "br": "┘", "bar": "│",
             "dot": "●", "ring": "○", "full": "█", "empty": "░", "ok": "●", "warn": "▲", "err": "×",
             "down": "↓", "up": "↑", "dash": "—", "mark": "■", "sep": "·"}
MARKS_ASCII = {"rule": "-", "vbar": "|", "tl": "+", "tr": "+", "bl": "+", "br": "+", "bar": ">",
               "dot": "*", "ring": "o", "full": "#", "empty": ".", "ok": "*", "warn": "!", "err": "x",
               "down": "v", "up": "^", "dash": "--", "mark": "#", "sep": "."}


def _marks() -> dict:
    """The marks this screen draws, for the encoding the screen itself has."""
    import locale
    import sys
    for enc in (getattr(sys.stdout, "encoding", ""), getattr(sys.stdin, "encoding", ""),
                locale.getpreferredencoding(False)):
        if enc and "utf" in enc.lower().replace("_", "-"):
            return MARKS_UNI
    return MARKS_ASCII


MARKS = _marks()

# The styles the screen wears: (the text colour, the ground behind it, whether it is bold). A style with
# no ground of its own stands on the page's ground, which is Basalt's --basalt-950 -- so the screen keeps
# its surfaces whatever the terminal's own theme is.
STYLES: dict[str, tuple] = {
    "ground": ("fg", "ground", False),      # the page itself: Basalt's --basalt-950 under its --fg
    "text": ("fg", None, False),            # --fg, the page's own ink
    "dim": ("fg3", None, False),            # --fg-3: labels, notes, placeholders
    "head": ("fg2", None, False),           # --fg-2: section headings, worn uppercased
    "title": ("fg", None, True),            # the wordmark, a page's heading, a card's headline
    "accent": ("accent", None, True),       # --accent: the current page, what is live
    "ok": ("olivine", None, False),         # --olivine
    "warn": ("sulfur", None, False),        # --sulfur
    "err": ("garnet", None, True),          # --garnet
    "rule": ("line", None, False),          # --line: hairlines, borders, the crumb's separator
    "mark": ("ember", None, True),          # --ember: the brand's mark
    "focus": ("accent", None, True),        # the gutter's bar beside the selected row
    "label": ("fg2", None, False),          # a field's label
    "surf": ("fg2", "surface", False),      # the strips and the chips, on the surface
    "surf-dim": ("fg3", "surface", False),
    "pill": ("fg2", "surface", False),      # the header's state pill
    "pill-ok": ("olivine", "surface", True),
    "pill-warn": ("sulfur", "surface", True),
    "pill-err": ("garnet", "surface", True),
    "pill-off": ("fg3", "surface", False),
    "pill-bar": ("accent", "surface", False),
    "pill-track": ("line", "surface", False),
    "banner": ("fg2", "surface", False),
    "banner-ok": ("olivine", "surface", False),
    "banner-warn": ("sulfur", "surface", False),
    "banner-err": ("garnet", "surface", False),
    "card": ("fg", None, True),             # a card's own heading, as the page's .card h2
    "strip": ("fg2", None, False),          # the launch strip: Basalt's footer, on the page's ground
    "strip-dim": ("fg3", None, False),
    "strip-note": ("sulfur", None, False),
    "ember": ("ink", "ember", True),        # the launch button, as the page's .ctl-btn.ember
    "danger": ("garnet", None, False),      # and its .ctl-btn.danger
    "button-off": ("fg3", None, False),
    "input": ("fg", "surface", False),      # the open text edit, on the surface
}
# The selected row keeps every segment's own colour and takes the fill behind it, as the page's selected
# row does (.mon-row[aria-selected]); so each style a row can wear has a variant on that fill.
for _name in ("text", "dim", "head", "title", "accent", "ok", "warn", "err", "mark", "label", "focus"):
    _fg, _bg, _bold = STYLES[_name]
    STYLES[f"sel::{_name}"] = (_fg, "raised", _bold)
del _name, _fg, _bg, _bold

# A page's own words, as serve/web/controller.html states them beside each heading.
PAGE_SUBS = {
    "model": "Which pack runs, on which cards, at what context",
    "generation": "Sampling and reasoning, for every request this server answers",
    "server": "The address Basalt listens on. Loopback by default",
    "advanced": "Memory, caching, drafting, and what an imported file keeps beyond the form",
    "logs": "The managed server's output, newest last",
}
# The state pill's colour and dot, from the page's .ctl-status
STATE_PILL = {"ready": ("pill-ok", "ok"), "failed": ("pill-err", "err"), "offline": ("pill-off", "ring"),
              "loading": ("pill-warn", "warn"), "starting": ("pill-warn", "warn"),
              "stopping": ("pill-warn", "warn")}
STATE_STYLE = {"ready": "ok", "failed": "err", "offline": "err", "loading": "warn", "starting": "warn",
               "stopping": "warn"}

# --- measuring: what a terminal's grid counts -------------------------------------------------
#
# A terminal's grid counts cells, and a cell is not always a character: a combining mark takes none,
# a character East Asian Wide or Fullwidth takes two. Every width below is measured in cells, so a
# model path or an alias in any script lays out and a caret lands on the character it stands on.
def _cell_of(ch: str) -> int:
    """How many cells one character takes: none for a combining mark, two for a wide one, one for
    the rest -- which is what a terminal's own grid does with it."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _cells(text: str) -> int:
    """How many cells `text` takes on the screen. Nearly everything the form holds is ASCII and takes
    one cell a character, which is checked first and costs nothing; the rest are measured."""
    if text.isascii():
        return len(text)
    return sum(_cell_of(ch) for ch in text)


def _cut(text: str, room: int) -> str:
    """As much of `text` as fits in `room` cells. The characters are cut whole: a wide one that would
    not fit is left out rather than halved into a box the font cannot draw."""
    if room <= 0:
        return ""
    if text.isascii():
        return text[:room]
    used, out = 0, []
    for ch in text:
        want = _cell_of(ch)
        if used + want > room:
            break
        out.append(ch)
        used += want
    return "".join(out)


def _edit_window(text: str, index: int, room: int) -> tuple:
    """(the words an edit of `room` cells shows, the caret's cell inside them). The character at
    `index` stays inside the window and is kept at its last column when the text is longer than the
    window, as an input's does; and the caret is counted in cells, so the character under it is the
    one the caret stands on however wide it is."""
    at = _cells(text[:index])
    start = 0
    if at > room - 1:
        want = at - (room - 1)
        used = 0
        for i, ch in enumerate(text):
            if used >= want:
                start = i
                break
            used += _cell_of(ch)
        else:
            start = len(text)
    shown = text[start:]
    return _cut(shown, room), _cells(shown[:max(0, index - start)])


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
        self.scroll: dict[str, int] = {p: 0 for p in PAGES}   # a long page's top row; 0 opens at the top
        self._line_of: dict[int, int] = {}       # where the last render put each focus stop, for scrolling
        self._line_of_page = ""
        self._label_w_of_page = 0                # the label column the last render used, for a hint's indent
        self._hint_stop: int | None = None       # the focus stop the last render put a hint under
        self._hint_rows = 0                      # and how many rows that hint took
        self._win = (0, 0)                       # the last render's window: its top row and its rows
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
        """One ask on a thread of its own, its answer coming back through the inbox. A worker that cannot
        finish says so on the screen: a thread that ends in silence leaves the terminal looking exactly as
        if nothing had been asked -- and the picker it was to fill, the message it was to post, and the
        button it was to release would all be gone without a word."""
        def guarded():
            try:
                fn()
            except ApiError as e:
                # the words are taken now: `e` is unbound by the time the inbox runs this
                message = str(e)
                self._post(lambda: self._say("err", message))
            except Exception as e:                   # an answer this terminal could not read
                message = f"the panel did not answer as expected: {e}"
                self._post(lambda: self._say("err", message))
        threading.Thread(target=guarded, daemon=True).start()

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
    @staticmethod
    def _asked(what: str, fn, default=None):
        """One of the opening asks. A refusal is the panel's own words and stays an ApiError, for the
        launcher to report; an answer with nothing in the key it was asked for is the same thing in
        another costume, and must not end the session as a traceback instead."""
        try:
            return fn()
        except ApiError:
            raise
        except (KeyError, TypeError, AttributeError) as e:
            raise ApiError(f"the panel did not answer with {what}: {e}") from None
        except Exception as e:
            return default

    def bootstrap(self) -> None:
        """What every view opens with: the fields, the machine's defaults, the profiles and the registry."""
        # the fields are what the whole form is built from: a panel that sends none has nothing to edit
        fields = self._asked("the fields to edit", self.api.fields)
        if not isinstance(fields, list) or not fields:
            raise ApiError("the panel sent no fields to edit")
        self.fields = fields
        try:
            d = self.api.defaults()
            self.defaults = d.get("config")
            self.defaults_error = str(d.get("error") or "")
        except ApiError:
            self.defaults = None
            self.defaults_error = ""
        self.profiles = self._asked("the profiles", self.api.profiles, []) or []
        self.models = self._asked("the registered models", self.api.models, {}).get("models") or []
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

    def _poll_once(self) -> tuple:
        """One ask of the panel: the state, and the log's new lines. A refusal to answer leaves the state
        unknown; a refusal to say what the last line was leaves the cursor where it is, for the next ask to
        pick up."""
        try:
            st = self.api.state()
        except ApiError:
            return {"state": "offline"}, []
        lines: list = []
        try:
            r = self.api.logs(self.log_cursor)
            if isinstance(r, dict):
                got = r.get("lines")
                # a line the terminal cannot read is one line lost, not a screen it can no longer draw
                lines = [entry for entry in (got if isinstance(got, list) else [])
                         if isinstance(entry, dict)]
                last = r.get("last")
                if isinstance(last, int) and not isinstance(last, bool):
                    self.log_cursor = max(self.log_cursor, last)
        except ApiError:
            pass
        return (st if isinstance(st, dict) else {"state": "offline"}), lines

    def _poll_loop(self) -> None:
        """The state and the log, asked for on a clock of their own. The log cursor moves here, before the next
        poll may start: a poll whose lines are still on their way to the view cannot fetch them twice.

        This loop must never end. A poll that cannot be read is one poll lost; a thread that has ended
        takes the state and the log with it, and the screen would sit there looking alive while every
        number on it was stale -- the one failure a monitor cannot afford."""
        while not self._stop.is_set():
            try:
                st, lines = self._poll_once()
            except Exception:                       # the panel answered something unreadable: try again
                st, lines = {"state": "offline"}, []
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

    def state_line(self) -> str:
        """What the server is doing, in the page's own words -- the sentence its progress bar carries,
        which is also where a failure's own words are."""
        st = self.state
        state = str(st.get("state", "stopped"))
        pct = (st.get("load") or {}).get("percent")
        if state == "loading" and isinstance(pct, (int, float)):
            return f"loading the model: {round(pct)}%"
        if state == "stopped":
            return "the server is stopped"
        if state == "starting":
            return "starting the server"
        if state == "stopping":
            return "stopping the server"
        if state == "failed":
            ended = "the server ended"
            if isinstance(st.get("exit_code"), int):
                ended += f" (exit status {st['exit_code']})"
            return f"{ended}: {st['error']}" if st.get("error") else ended
        if state == "ready":
            return f"ready (pid {st['pid']})" if st.get("pid") else "ready"
        return STATE_TEXT.get(state, state)

    def summary_groups(self) -> list:
        """What the launch strip says, as groups of (text, style) pieces -- the model, the cards, the
        context and the endpoint -- each with its label dim and its value the page's ink, as the page's
        own strip does. Kept as groups so a narrow screen can drop the ones Basalt would rather do
        without, and never cut one of them in half."""
        v = self.values
        model = v.get("model", "").strip()
        host = forms.url_host(v.get("host", "").strip() or "127.0.0.1")
        port = v.get("port", "").strip() or "8080"
        ctx = v.get("max-context", "").strip()
        return [[("model ", "strip-dim"), (forms.basename(model) if model else "none", "strip")],
                [("gpu ", "strip-dim"), (v.get("gpu", "").strip() or "default", "strip")],
                [("context ", "strip-dim"), (f"{ctx or 'default 8192'} tokens", "strip")],
                [("endpoint ", "strip-dim"), (f"http://{host}:{port}/", "strip")]]

    def summary(self) -> str:
        """The launch strip's summary, as one line of words."""
        return " · ".join("".join(text for text, _ in group) for group in self.summary_groups())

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
        # an answer the panel did not shape as a named profile is left out of the list rather than
        # ending the terminal: a picker offers what it can name
        items = [""] + [str(p["name"]) for p in self.profiles
                        if isinstance(p, dict) and str(p.get("name") or "")]
        self._picker("profiles", items, self._load_profile_choice,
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
        if not isinstance(cfg, dict):
            # the panel answered with something that is not a config: say so rather than hand it to the form
            return self._say("err", f"profile {name} did not answer with a config")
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
        names = [str(m["name"]) for m in self.models if isinstance(m, dict) and str(m.get("name") or "")]
        if not names:
            return self._say("err", "none of the registered models could be named: check the controller")
        self._picker("registered models", names, self._load_model_choice)

    def _load_model_choice(self, i: int) -> None:
        items = self.overlay_items()
        self.overlay = None
        if not 0 <= i < len(items):
            return
        name = items[i]
        m = next((m for m in self.models if str(m.get("name")) == name), None)
        if not isinstance(m, dict) or not isinstance(m.get("config"), dict):
            return self._say("err", f"the registered model {name} has no settings to load")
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
            models = self.api.models().get("models") or []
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
        cfg = r.get("config") if isinstance(r, dict) else None
        if not isinstance(cfg, dict):
            return self._say("err", f"the file did not answer with a config: {path}")
        self._apply_config(cfg)
        self.saved_json = self._canonical(cfg)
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
        port = r.get("port") if isinstance(r, dict) else None
        if not isinstance(port, int) or isinstance(port, bool):
            return self._say("err", "the panel did not say which port it listens on")
        if r.get("moved"):
            self.panel_port = port
            self.api = Api(self.api.url.rsplit(":", 1)[0] + ":" + str(port))
            self._say("ok", f"the panel moves to port {port}")
        else:
            self._say("ok", f"the panel already listens on {port}")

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
            # the row's label and value are what the frame lays out; the jump's page is where Enter goes
            v = self.values
            return [
                ("profile", "Profile", self.profile_sel or "New settings (not saved)"),
                ("models", "Registered model", self.model_sel or "— none registered —"),
                ("jump", "model", "GPU", v.get("gpu", "").strip() or "default"),
                ("jump", "model", "Context",
                 f"{v.get('max-context', '').strip() or 'default 8192'} tokens"),
                ("jump", "model", "Concurrency", v.get("max-running", "").strip() or "the model\u2019s most"),
                ("jump", "model", "KV format", v.get("kv", "").strip() or "the model\u2019s"),
                ("jump", "server", "Endpoint",
                 f"http://{forms.url_host(v.get('host', '').strip() or '127.0.0.1')}:"
                 f"{v.get('port', '').strip() or '8080'}/"),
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
        self.focus[self.page] = min(max(self.focus[self.page] + delta, 0), len(rows) - 1)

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
        self.scroll[name] = 0
        self._line_of, self._line_of_page = {}, ""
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
                self._show_page(row[1])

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
                self._picker(f["label"], values, lambda i: self._set_field(f, values[i]))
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
        end, as the window does: the form never loses a value it was given. A field that offers no choices
        at all -- the model's path, a port, a temperature -- has nothing to cycle and answers with none,
        rather than raising on a key that is perfectly ordinary to press."""
        options = f.get("options") or ()
        values, extra = forms.combo_extras(options, self.values.get(f["key"], ""))
        labels = {v: t for v, t in options}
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
                ov["cursor"] = max(0, min(len(items) - 1, ov["cursor"] + 1))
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
    #
    # Basalt's page in a terminal: the header's brand and its state pill, the page navigation under it,
    # the page's own heading, the content in cards under hairline rules, and the launch strip at the
    # bottom with what it will start, its note, its two buttons, and the keys the screen answers to.
    # Every colour is a token of serve/web/app.css and every mark a glyph the usual monospace fonts
    # carry; the layout spends the screen the way the page does -- the important thing first, related
    # things together, and no box inside another box.

    GUT = 2                              # the screen's gutter, as --gut is the page's
    OVERVIEW_COLS = 112                  # from this width the overview's cards stand two across
    FIELD_COLS = 116                     # and the settings' fields two across
    LABEL_MIN, LABEL_MAX = 14, 30        # the label column's bounds on a settings page
    FILL_ROOM = 2                        # a selected row's fill reaches a little past its value
    PAGE_MIN = 3                         # the rows a page keeps whatever the banners ask of it
    BAR_CELLS = 10                       # the state pill's loading bar, as the page's .pbar
    RULE_GAP = 1                         # the cells a rule keeps before the screen's edge

    def frame(self, w: int, h: int) -> list:
        """The whole screen as lines of (text, style) segments. Plain data: a test reads it without a
        display, and run() is the only thing that turns it into curses calls."""
        if w < 40 or h < 12:
            return [[("the terminal is too small: the panel needs at least 40x12", "err")]]
        head = self._header_lines(w)
        bottom = self._bottom_lines(w)
        # the banners take the rows the page and the strip leave them, and the page keeps PAGE_MIN of them:
        # a message longer than the screen can spare says how much of it is out of sight, and Esc gives the
        # page its rows back rather than costing the strip its place
        banners = self._banner_lines(w, max(1, h - len(head) - len(bottom) - self.PAGE_MIN))
        self._content_h = max(1, h - len(head) - len(banners) - len(bottom))
        # one layout: the page scrolls under its own focus while it is laid out, so there is no second
        # pass to make and nothing here depends on the render before it
        content = self._content_lines(w, self._content_h)
        # the content is cut to the room it was given and padded to it, so the footer never moves: a page
        # longer than the screen has its rows out of sight with a marker saying so, and a short one leaves
        # its air above the strip, where the page's own cards leave theirs. Esc clears a banner and gives
        # the page its rows back.
        content = content[:self._content_h]
        content += [[]] * (self._content_h - len(content))
        lines = head + banners + content + bottom
        if self.overlay is not None:
            self._draw_overlay(lines, w, h)
        while len(lines) < h:
            lines.append([])
        return lines[:h]

    # --- the pieces a row is built from ---------------------------------------------------
    @staticmethod
    def _wide(segs: list) -> int:
        """How many cells a row's segments take."""
        return sum(_cells(text) for text, _ in segs)

    @staticmethod
    def _filled(segs: list, width: int) -> list:
        """The selected row: Basalt's selection is a background, not a new colour, so the row keeps its
        own text colours, takes basalt-800 behind it, and is padded to `width` cells so the fill has an
        edge."""
        out = [(text, f"sel::{style}" if f"sel::{style}" in STYLES else style) for text, style in segs]
        room = width - Tui._wide(out)
        if room > 0:
            out.append((" " * room, "sel::text"))
        return out

    def _row(self, w: int, left: list, right: list | None = None, gap: int = 3, fill: int = 0) -> list:
        """One row: `left` from the gutter, `right` against the right edge, the right left out whole when
        the row is too short for it. `fill` gives a selected row its background, to that many cells. The
        row never reaches past `w`, so a card's line cannot run into the card beside it."""
        segs = self._filled(left, fill) if fill else list(left)
        used = self._wide(segs)
        if right and used + gap + self._wide(right) <= w - 1:
            segs = segs + [(" " * (w - 1 - used - self._wide(right)), "text")] + list(right)
        elif used > w:
            segs = self._clip(w, segs)
        return segs or [("", "text")]

    @staticmethod
    def _clip(w: int, segs: list) -> list:
        """A row's segments cut to `w` cells, so nothing a row is given can reach past the screen."""
        cut: list = []
        room = w
        for text, style in segs:
            if room <= 0:
                break
            take = _cut(text, room)
            cut.append((take, style))
            room -= _cells(take)
        return cut

    def _groups(self, w: int, left: list, groups: list, gap: int = 3, priority: list | None = None) -> list:
        """One row: `left` from the gutter, then the groups pushed against the right edge in the order
        they are given. When the row is too short for all of them, `priority` says which go -- the lowest
        first, and the last group when none is given -- so what the screen must carry is never the one
        that leaves."""
        room = w - 1 - self._wide(left)
        keep = list(range(len(groups)))

        def fits(kept: list) -> bool:
            return sum(self._wide(groups[i]) for i in kept) + gap * max(0, len(kept) - 1) <= room

        for i in (sorted(range(len(groups)), key=lambda i: priority[i]) if priority
                  else list(range(len(groups) - 1, -1, -1))):
            if fits(keep) or i not in keep:
                break
            keep = [k for k in keep if k != i]
        if not keep:
            # nothing of the right-hand side fits, so what is left is `left` alone -- and a model file's
            # path longer than the screen makes `left` longer than the screen too, which the row still
            # must not be: the strip ends where the screen ends, as the page's strip does
            return self._clip(w - 1, left) if self._wide(left) > w - 1 else (left or [("", "text")])
        segs = list(left) + [(" " * max(1, room - sum(self._wide(groups[i]) for i in keep)
                                          - gap * (len(keep) - 1)), "text")]
        for n, i in enumerate(keep):
            if n:
                segs.append((" " * gap, "text"))
            segs.extend(groups[i])
        return self._clip(w - 1, segs) if self._wide(segs) > w - 1 else segs

    def _indented(self, text: str, style: str, indent: int = 0) -> list:
        """A row of one run of words, at the screen's gutter and an optional indent."""
        return [(" " * (self.GUT + indent), "text"), (text, style)]

    def _focused(self, i: int) -> bool:
        """Whether the screen's focus stands on row `i` of the page it shows."""
        return self.page != "logs" and i == min(self.focus.get(self.page, 0),
                                                max(0, len(self._focus_rows()) - 1))

    # --- the header: the brand, the state pill, the panel's port ---------------------------
    def _header_lines(self, w: int) -> list:
        return [self._header_line(w)] + self._nav_lines(w)

    def _header_line(self, w: int) -> list:
        """The header: Basalt's brand, the crumb to this page, and at the edge the state pill, the
        endpoint it serves and the panel's own port."""
        left = [(" " * self.GUT, "text"), (MARKS["mark"], "mark"), (" ", "text"), ("Basalt", "title"),
                (" / ", "rule"), ("Controller", "head")]
        state = self.state.get("state", "stopped")
        groups = [self._state_pill(w, state)]
        # the endpoint is a where-it-is-now cue, and the panel is the one that decides when a server has one:
        # it provides it for a server that is or is becoming up, and the port is in the pill beside it
        if self.state.get("endpoint"):
            groups.append([(str(self.state["endpoint"]).rstrip("/"), "surf-dim")])
        groups.append([("panel ", "surf-dim"), (str(self.panel_port), "surf")])
        return self._groups(w, left, groups, priority=[3, 1, 2])

    def _state_pill(self, w: int, state: str) -> list:
        """The state pill: Basalt's dot and its word on the surface, with the loading bar while the server
        is on its way up. The word carries the meaning and the dot only says which colour it wears."""
        style, dot = STATE_PILL.get(state, ("pill", "ring"))
        segs = [(" ", "pill"), (MARKS[dot], style), (" ", style), (STATE_TEXT.get(state, state), style)]
        if state == "loading" and w >= 40 + self.BAR_CELLS * 3:
            pct = (self.state.get("load") or {}).get("percent")
            if isinstance(pct, (int, float)):
                filled = max(0, min(self.BAR_CELLS, round(pct / 100 * self.BAR_CELLS)))
                segs += [(" ", style), (f"{round(pct)}%", style), (" ", style),
                         (MARKS["full"] * filled, "pill-bar"),
                         (MARKS["empty"] * (self.BAR_CELLS - filled), "pill-track")]
        segs.append((" ", "pill"))
        return segs

    def _nav_lines(self, w: int) -> list:
        """The page navigation: the current page wears the ember inset Basalt draws beside it and its
        colour, and the rule after the last item is the tab bar's own border, run to the screen's edge. A
        screen too narrow for all six keeps them on a further row rather than dropping the last pages."""
        gap = "  " if w >= 90 else " "
        items: list = []
        for i, page in enumerate(PAGES, 1):
            current = page == self.page
            items.append([(MARKS["bar"] if current else " ", "focus" if current else "text"),
                          (str(i), "dim"), (f" {PAGE_TITLES[page]}", "accent" if current else "head")])
        lines: list = []
        row: list = [(" " * self.GUT, "text")]
        width = self._wide(row)
        for n, item in enumerate(items):
            need = self._wide(item) + (len(gap) if n else 0)
            if n and width + need > w - self.RULE_GAP:
                lines.append(row)
                row, width = [(" " * self.GUT, "text")], self.GUT
            if n:
                row.append((gap, "text"))
            row.extend(item)
            width += need
        room = w - self.RULE_GAP - self._wide(row)
        if room > 0:
            row.append((MARKS["rule"] * room, "rule"))
        lines.append(row)
        return lines

    # --- the banners: what the panel and Basalt answered ----------------------------------
    def _banner_lines(self, w: int, budget: int) -> list:
        """Above every page: the port warning and the last thing the panel or Basalt said, each as one of
        the page's banners -- its mark, its words, and the key that clears it. A banner's words fold rather
        than being cut, and `budget` is the rows the screen has to spare for them: the rows are shared out,
        so neither banner pushes the other off, and a message longer than its share says how much of it is
        out of sight rather than hiding that it has any."""
        messages: list = []
        if self.port_warning and not self.port_warn_dismissed:
            messages.append(("warn", self.port_warning))
        kind, text = self.message if self.message else ("", "")
        if text:
            messages.append((kind, text))
        if not messages:
            return []
        room = max(1, w - self.GUT - 3 - _cells("Esc clears"))     # one banner row's words
        needs = [len(self._words(text, room)) for _kind, text in messages]
        # the rows go to the newest message first: it is the one that happened last and the one the screen
        # must not lose, and an older one takes what is left rather than costing the newer its words
        left = max(1, budget)
        takes = [0] * len(messages)
        for n in sorted(range(len(messages)), key=lambda n: n != len(messages) - 1):
            takes[n] = min(needs[n], left)
            left -= takes[n]
        lines: list = []
        for n, (kind, text) in enumerate(messages):
            if takes[n] > 0:
                lines += self._banner_line(w, kind, text, takes[n], needs[n] - takes[n])
        return lines

    def _banner_line(self, w: int, kind: str, text: str, take: int, more: int) -> list:
        """One of the page's banners, folded to `take` rows of its message: its mark, its words, and the key
        that clears it. The page breaks a banner's words rather than clipping them (`word-break:
        break-word`), so the message is read to its end at any width; `more` is the rows it could not show,
        said in words as the page says them, and a mark is never left to carry the meaning alone."""
        marks = {"ok": "ok", "warn": "warn", "err": "err"}
        mark = MARKS[marks.get(kind, "dot")]
        style = {"ok": "banner-ok", "warn": "banner-warn", "err": "banner-err"}.get(kind, "banner")
        hint = "Esc clears"
        # the gutter, the mark and its space, the words, and the key that clears it: every row of a folded
        # message is the same width, so the banner is one block however many rows the message takes
        room = max(1, w - self.GUT - 3 - _cells(hint))
        tail = f"{MARKS['sep']} {more} more" if more > 0 else ""
        body = (self._words(text, room) or [""])[:max(1, take)]
        out = []
        for i, line in enumerate(body):
            last = i == len(body) - 1
            shown = _cut(line, max(1, room - (_cells(tail) + 1 if last and tail else 0)))
            segs = [(" " * self.GUT, "text"), (mark, style), (" ", style),
                    (shown + " " * max(0, room - _cells(shown) - (_cells(tail) + 1 if last and tail else 0)),
                     style)]
            if last:
                if tail:
                    segs += [(f" {tail}", style)]
                segs += [(" ", "text"), (hint, "surf-dim")]
            else:
                segs.append((" " * (_cells(hint) + 1), style))
            out.append(self._row(w, segs, fill=self.GUT + _cells(mark) + room + _cells(hint) + 3))
        return out

    # --- the bottom: Basalt's launch strip, and the keys ----------------------------------
    def _bottom_lines(self, w: int) -> list:
        """What sits under the content: the open edit when there is one, then the footer -- its hairline,
        the launch strip with what it will start, its note and its two buttons, and the line of keys."""
        bottom: list = []
        if self.input_mode is not None:
            bottom += self._input_lines(w)
        bottom.append([(MARKS["rule"] * max(0, w), "rule")])
        bottom += self._strip_lines(w)
        bottom.append(self._hint_line(w))
        return bottom

    def _strip_lines(self, w: int) -> list:
        """Basalt's launch strip: the model, the cards, the context and the endpoint it will start with,
        its note, and Start and Stop -- the one that can act wears its own colour, the other rests. The
        note sits between the summary and the buttons, as the page puts it; when the two cannot both have
        the room, the note takes a row of its own rather than the summary giving up a group it could have
        carried -- what Basalt will start with is the line of the screen that matters most."""
        running = self.state.get("state", "stopped") in RUNNING_STATES
        buttons = [(" Start ", "ember" if not running else "button-off"), (" ", "strip"),
                   (" Stop ", "danger" if running else "button-off")]
        note = self.notes()
        sep = f" {MARKS['sep']} "
        groups = self.summary_groups()
        spare = w - 1 - self.GUT - self._wide(buttons)

        def carries_all(budget: int) -> bool:
            """Whether every group of the summary fits in `budget` cells, separators included."""
            room = budget
            for i, group in enumerate(groups):
                want = self._wide(group) + (len(sep) if i else 0)
                if room < want:
                    return False
                room -= want
            return True

        # the note beside the summary only when the summary can still carry all of it beside it
        beside = bool(note) and carries_all(spare - len(note) - 3)
        budget = (spare - len(note) - 3) if beside else spare
        left = ([ (" " * self.GUT, "text")]
                + self._fit_groups(max(20, budget), groups, [5, 4, 3, 2], sep))
        if note and beside:
            return [self._groups(w, left + [("  ", "text"), (note, "strip-note")], [buttons], gap=2)]
        rows = [self._groups(w, left, [buttons], gap=2)]
        return rows + (self._wrapped(w, note, "strip-note", 1) if note else [])

    def _fit_groups(self, budget: int, groups: list, priority: list, sep: str) -> list:
        """The groups that fit in `budget` cells, in the order they were given: the higher-priority ones
        get the room first, and what does not fit is left out whole rather than cut mid-word."""
        keep: list = []
        room = budget
        for i in sorted(range(len(groups)), key=lambda i: -priority[i]):
            need = self._wide(groups[i]) + (len(sep) if keep else 0)
            if keep and room < need:
                continue
            keep.append(i)
            room -= need
        segs: list = []
        for i in sorted(keep):
            if segs:
                segs.append((sep, "strip-dim"))
            segs.extend(groups[i])
        return segs or [("", "strip")]

    def _hint_line(self, w: int) -> list:
        """The bottom line: the keys the screen answers to, always -- a field's own words sit under the
        field, where the page puts them, so the keys never give up their place."""
        keys = PAGE_KEYS.get(self.page, [])
        return self._row(w, [(" " * self.GUT, "text")] + self._fit_groups(
            w - self.GUT - 1, [[(text, "dim")] for text, _ in keys], [rank for _text, rank in keys], "  "))

    def _input_field(self, w: int) -> tuple:
        """(the open edit's own rows, the caret's column on the screen). The question stands beside the
        field when the row has room for both and above it when it does not, so the field always keeps the
        width it needs to be typed in; and a caret past the field's own width takes the words with it, as
        an input's does, so the character being edited is the one under the caret however long and however
        wide it is."""
        im = self.input_mode or {}
        title, text = str(im.get("title", "")), str(im.get("text", ""))
        pos = max(0, min(int(im.get("pos", 0)), len(text)))
        asked = _cells(title)
        beside = self.GUT + asked + 4 + 12 <= w          # the field never takes less than twelve
        room = min(56, (w - self.GUT - asked - 4) if beside else (w - self.GUT - 3))
        room = max(12, min(room, w - self.GUT - 3))
        shown, caret = _edit_window(text, pos, room)
        words = shown + " " * max(0, room - _cells(shown))
        bar = (MARKS["bar"], "focus")
        if beside:
            # gutter, the question, the gap, the bar, the words -- and the caret counted to where they begin
            row = [(" " * self.GUT, "text"), (title, "dim"), ("  ", "text"), bar, (words, "input")]
            return [row], self.GUT + asked + 3 + caret
        # the question takes a row of its own, so the words begin right after the gutter's bar
        return [[(" " * self.GUT, "text"), (title, "dim")],
                [(" " * self.GUT, "text"), bar, (words, "input")]], self.GUT + 1 + caret

    def _input_lines(self, w: int) -> list:
        """The open text edit: what is asked for, then the words so far on the surface, in a field the
        cursor sits in."""
        return self._input_field(w)[0]

    def input_cursor(self, w: int, h: int):
        """Where the terminal's cursor belongs: on the character the edit's caret stands on, or nowhere --
        the screen has no other place for it. The edit is the first row under the content, so its own row
        is the screen's height less the rows that follow it."""
        if self.input_mode is None:
            return None
        rows, at = self._input_field(w)
        y = max(0, h - len(self._bottom_lines(w)) + len(rows) - 1)
        return max(0, min(w - 2, at)), y

    # --- the content of each page ----------------------------------------------------------
    def _content_lines(self, w: int, h: int) -> list:
        if self.page == "overview":
            return self._overview_content(w, h)
        if self.page == "logs":
            return self._logs_content(w, h)
        return self._settings_content(w, h)

    def _page_head(self, w: int, title: str, sub: str) -> list:
        """A page's heading and its own words beside it, as the page's .page-head does."""
        return self._row(w, [(" " * self.GUT, "text"), (title, "title"), ("   ", "text"), (sub, "dim")])

    def _card_sub(self, text: str) -> list:
        """A card's own words under its heading, folded to the column it stands in."""
        return self._wrapped(self._col_w, text, "dim", 1)

    def _section(self, w: int, title: str, note: str = "", micro: bool = False) -> list:
        """A card's heading, in the two the page uses: the card's own -- sentence case, the page's ink --
        and the micro-label over a group of rows, uppercased and dim. Its note sits at the right edge."""
        text = str(title).upper() if micro else str(title)
        style = "head" if micro else "card"
        return self._row(w, [(" " * self.GUT, "text"), (text, style)],
                         [(note, "dim")] if note else None)

    def _blank(self) -> list:
        return []

    def _overview_content(self, w: int, h: int) -> list:
        """The overview: the page's four cards -- what it edits, the pack, what Basalt will be started
        with, and the server's state with its last words. Two across from OVERVIEW_COLS, as the page's
        own grid puts them; one below that, so a narrow screen keeps one thing under another."""
        rows = self._focus_rows()
        info = self.model_info or {}
        sep = MARKS["sep"]
        cols = 2 if w >= self.OVERVIEW_COLS else 1
        self._col_w = max(24, (w - self.GUT - 4 * (cols - 1)) // cols)

        def cell(i):
            """(the label, the value) of a row, whichever kind of row it is."""
            row = rows[i] if i < len(rows) else ("", "", "", "")
            return (row[1], row[2]) if row[0] in ("profile", "models") else (row[2], row[3])

        def named(i, value):
            """One of the page's label-value rows: the label dim, the value the page's ink, and the
            selection behind the row when the focus stands on it."""
            label = cell(i)[0]
            focused = self._focused(i)
            segs = [(" " * self.GUT, "text"), (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                    (f"{label}:", "sel::dim" if focused else "dim"), ("  ", "text"),
                    (value, "sel::text" if focused else "text")]
            return self._row(self._col_w, segs,
                             fill=self.GUT + 2 + _cells(label) + 2 + _cells(value) + 1 if focused else 0)

        def keys(*words):
            """The card's own actions, where the page puts its buttons: the keys that act on it."""
            return self._row(self._col_w, self._indented(f" {(' ' + sep + ' ').join(words)}", "dim", 1))

        # what this page edits
        profile = [self._section(self._col_w, "Profile")] + self._card_sub(
            "Which config this page edits, and where it is kept.") + [
                   named(0, cell(0)[1]),
                   self._row(self._col_w, [(" " * self.GUT, "text"), (" ", "text"), ("Name:", "dim"),
                                           ("  ", "text"), (self.name_entry or MARKS["dash"], "text")]),
                   keys("p pick", "s save", "d delete", "i import", "o export")]

        # the pack, in the page's own words
        model = self.values.get("model", "").strip()
        pack = [self._section(self._col_w, "Model"), named(1, cell(1)[1]),
                self._row(self._col_w, self._indented(
                    info.get("name") or (forms.basename(model) if model else "no model yet"), "title", 1))]
        if model:
            pack.append(self._row(self._col_w, self._indented(model, "dim", 1)))
        chips: list = []
        if info.get("error"):
            chips.append((str(info["error"]), "err"))
        elif info.get("exists"):
            if info.get("arch"):
                chips.append((str(info["arch"]), "surf"))
            size = info.get("size")
            if isinstance(size, (int, float)) and size > 0:
                chips.append((f"{size / 1024 ** 3:.1f} GiB", "surf"))
            if (info.get("vision") or {}).get("projector"):
                chips.append(("vision projector", "ok"))
        if chips:
            segs = [(" " * (self.GUT + 1), "text")]
            for i, (text, style) in enumerate(chips):
                if i:
                    segs.append((f" {sep} ", "dim"))
                segs.append((f" {text} ", style))
            pack.append(self._row(self._col_w, segs))
        pack.append(keys("M pick", "R register", "F forget"))

        # what Basalt will be started with; each row jumps to its section like the page's edit buttons
        width = max([_cells(cell(i)[0]) for i in range(2, len(rows))] or [8])
        config = [self._section(self._col_w, "This configuration")] + self._card_sub(
            "What Basalt will be started with. Each row jumps to its section.")
        for i in range(2, len(rows)):
            label, value = cell(i)
            focused = self._focused(i)
            segs = [(MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                    (f"{label}:", "sel::dim" if focused else "dim"),
                    (" " * (width - _cells(label) + 3), "text"),
                    (value, "sel::text" if focused else "text")]
            config.append(self._row(self._col_w, segs,
                                    fill=self.GUT + 1 + width + 3 + _cells(value) + 1 if focused else 0))

        # the server, and its last words
        state = self.state.get("state", "stopped")
        mark = STATE_PILL.get(state, ("pill", "ring"))[1]
        segs = self._indented(f"{MARKS[mark]}  {STATE_TEXT.get(state, state)}", STATE_STYLE.get(state, "dim"), 1)
        status = [self._section(self._col_w, "Status"), self._row(self._col_w, segs)]
        words = self.state_line()
        status += self._wrapped(self._col_w, words, "err" if state == "failed" else "dim", 1)

        cards = [profile, pack, config, status]
        # where each focus stop stands inside its card, so the page can scroll to it
        stops = {0: (0, 1), 1: (1, 1)}
        for k, i in enumerate(range(2, len(rows))):
            stops[i] = (2, 2 + k)
        placed: list = []
        base: dict = {}
        for i in range(0, len(cards), cols):
            row = cards[i:i + cols]
            if placed:
                placed.append(self._blank())
            height = max(len(card) for card in row)
            for x, card in enumerate(row):
                base[i + x] = len(placed)
            for y in range(height):
                segs = []
                for x, card in enumerate(row):
                    if x:
                        segs.append((" " * 4, "text"))
                    body = card[y] if y < len(card) else []
                    segs.extend(body)
                    room = self._col_w - self._wide(body)
                    if room > 0:
                        segs.append((" " * room, "text"))
                placed.append(segs)
        self._line_of = {stop: base.get(card, 0) + y for stop, (card, y) in stops.items()}
        self._line_of_page = self.page

        # the server's last words, across the whole screen: the room the cards leave, and a log line is
        # long, so they read better whole than in half a card
        placed.append(self._blank())
        room = h - len(placed) - 2
        shown = max(1, min(len(self.recent), room)) if self.recent else 1
        placed.append(self._section(w, "Recent activity",
                                    f"{min(len(self.recent), shown)} of {len(self.recent)}"
                                    if self.recent else "", micro=True))
        if not self.recent:
            placed.append(self._row(w, self._indented("no output yet", "dim", 1)))
        for entry in self.recent[-shown:][::-1]:
            stamp = time.strftime("%H:%M:%S", time.localtime(entry.get("t", 0)))
            level = {"warn": "warn", "err": "err"}.get(entry.get("lvl"), "dim")
            placed.append(self._row(w, [(" " * (self.GUT + 1), "text"), (stamp, "dim"), ("  ", "text"),
                                        (str(entry.get("msg", "")), level)]))
        return self._window(w, h, placed)

    def _settings_content(self, w: int, h: int) -> list:
        """A settings page: its heading, then the fields of its groups in a grid -- the label in the label
        column, the value beside it, Basalt's placeholder standing where the value is Basalt's own
        default. Two fields across from FIELD_COLS, as the page's .ctl-grid puts them, the model file's
        path on a row of its own; the focused field's hint sits under it, where the page puts it. A page
        longer than the screen scrolls, and keeps the focused row in sight."""
        rows = self.page_rows()
        warnings = self.warnings()
        placeholders = self.placeholders()
        fields = [row[1] for row in rows if row[0] == "field"]
        kept = forms.kept_entries(self.base or {}, self.fields)
        cols = 2 if w >= self.FIELD_COLS and len(fields) >= 4 else 1
        cell_w = (w - self.GUT - 4 * (cols - 1)) // cols
        label_w = min(self.LABEL_MAX, max([_cells(self._label_text(f)) for f in fields] or [10]) + 2,
                      max(self.LABEL_MIN, cell_w - 16))
        built: list = [self._page_head(w, PAGE_TITLES[self.page], PAGE_SUBS[self.page]), self._blank()]
        self._line_of, self._line_of_page = {}, self.page
        # what the page is made of, in its own order: the groups' fields, and what an imported file keeps
        # beyond them. A page of one group names no group: its fields follow its heading directly.
        blocks: list = []
        for kind, payload in rows:
            if kind == "header":
                blocks.append({"title": payload, "fields": []})
            elif kind == "kept":
                blocks.append({"kept": payload})
            else:
                if not blocks or "kept" in blocks[-1]:
                    blocks.append({"title": None, "fields": []})
                blocks[-1]["fields"].append(payload)
        grouped = len(PAGE_GROUPS[self.page]) > 1
        self._hint_stop = None
        stop = 0
        for block in blocks:
            if block.get("title") is not None and grouped:
                built.append(self._blank())
                built.append(self._section(w, block["title"], micro=True))
            if "kept" in block:
                if not kept:
                    built.append(self._row(w, self._indented("nothing beyond the form's own fields", "dim", 1)))
                for entry in kept:
                    built.append(self._row(w, self._indented(entry, "dim", 1)))
                continue
            page_fields = block["fields"]
            i = 0
            while i < len(page_fields):
                # a wide field -- the model file's path -- takes a row of its own; the rest go two across
                take = 1 if (cols == 1 or page_fields[i].get("wide")) else min(2, len(page_fields) - i)
                chosen = [(stop + i + j, page_fields[i + j]) for j in range(take)]
                # a wide field -- the model file's path -- and a page of one field take the screen's whole
                # width; two across, each takes its own column and no more
                span = w - self.GUT if (cols == 1 or page_fields[i].get("wide")) else cell_w
                segs: list = []
                for x, (index, field) in enumerate(chosen):
                    if x:
                        segs.append((" " * 4, "text"))
                    row = self._field_row(span, label_w, field, warnings, placeholders, index)
                    room = span - self._wide(row)
                    if room > 0:
                        row = row + [(" " * room, "text")]
                    segs.extend(row)
                    self._line_of[index] = len(built)
                built.append(segs)
                self._label_w_of_page = label_w
                for index, field in chosen:
                    hint = self._hint_of(w, index, field, warnings)
                    if hint:
                        built.extend(hint)
                        self._hint_stop, self._hint_rows = index, len(hint)
                i += take
            stop += len(page_fields)
        if self.page == "model" and (self.models or not kept):
            # the page's own card for the registry: what is registered, and the keys that act on it
            built.append(self._blank())
            built.append(self._section(w, "Registered models"))
            built += self._wrapped(w, "Store the pack you point at below under a name, with the settings "
                                      "this form now holds.", "dim", 1)
            for model in self.models:
                name = str(model.get("name", ""))
                mark = MARKS["bar"] if name == self.model_sel else " "
                chosen = name == self.model_sel
                segs = [(" " * self.GUT, "text"), (mark, "focus" if chosen else "text"), (" ", "text"),
                        (name, "sel::text" if chosen else "text")]
                built.append(self._row(w, segs, fill=self.GUT + 2 + _cells(name) + self.FILL_ROOM
                                       if chosen else 0))
            built.append(self._row(w, self._indented(
                f" {MARKS['sep']} ".join(("M pick", "R register", "F forget")), "dim", 1)))
        return self._window(w, h, built)

    def _field_row(self, width: int, label_w: int, field: dict, warnings: dict, placeholders: dict,
                   stop: int) -> list:
        """One field's row, `width` cells wide: the gutter, the focus bar, the label -- wearing the field's
        warning, so what Basalt will refuse stays visible without the focus -- then the value, or Basalt's
        placeholder in its place."""
        focused = self._focused(stop)
        value = self.values.get(field["key"], "")
        label = str(field["label"]) + (f" ({field['unit']})" if field.get("unit") else "")
        if field["type"] in ("select", "tri"):
            labels = {v: t for v, t in field["options"]}
            shown = labels.get(value, f"{value} (kept from the file)" if value else "")
            shown = shown or (field["options"][0][1] if field["options"] else "")
            value_style = "dim" if not value else "text"
        elif value:
            shown, value_style = value, "text"
        else:
            shown = placeholders.get(field["key"], "") or MARKS["dash"]
            value_style = "dim"
        warning = warnings.get(field["key"])
        label_style = warning[0] if warning else "label"
        if focused and f"sel::{label_style}" in STYLES:
            label_style = f"sel::{label_style}"
        value_room = max(0, width - self.GUT - 1 - label_w - 1)
        # the selection is a block of one shape on the page: the gutter, the bar, the label column and the
        # value column's far edge, so the fills down a column all have the same edge
        fill = (self.GUT + 1 + label_w + 1 + value_room + self.FILL_ROOM) if focused else 0
        segs = [(" " * self.GUT, "text"), (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                (_cut(label, label_w), label_style),
                (" " * max(1, label_w - _cells(label) + 1), "text"),
                (_cut(shown, value_room), value_style)]
        return self._row(width, segs, fill=fill)

    def _hint_of(self, w: int, stop: int, field: dict, warnings: dict, indent: int = 1) -> list:
        """The focused field's own words, under it and under its value: Basalt's hint, or the warning it
        wears when the field is one Basalt would refuse. A long one wraps, as the page's does."""
        if not self._focused(stop):
            return []
        warning = warnings.get(field["key"])
        text, style = (warning[1], warning[0]) if warning else (str(field.get("hint", "")), "dim")
        return self._wrapped(w, text, style, indent + self._label_w_of_page)

    @staticmethod
    def _label_text(field: dict) -> str:
        """A field's label as the screen writes it: its name, and its unit beside it."""
        return str(field["label"]) + (f" ({field['unit']})" if field.get("unit") else "")

    @staticmethod
    def _words(text: str, room: int) -> list:
        """Words folded to `room` cells: a sentence keeps every word it has and gains rows rather than
        losing its ending."""
        lines: list = []
        line = ""
        for word in str(text).split():
            if line and _cells(line) + 1 + _cells(word) > room:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}".strip()
        return lines + ([line] if line else [])

    def _folded(self, w: int, text: str, indent: int) -> list:
        """One sentence folded to the room it has, as plain lines: Basalt's hints are whole sentences and
        a log line is a whole line, and cutting either at the screen's edge cuts the part that mattered."""
        return self._words(text, max(20, w - self.GUT - indent - 1))

    def _fold_keys(self, inner: int, indent: int, segs: list, gap: int = 3) -> list:
        """Key hints laid out in rows of `inner` cells, indented `indent`: as many as a row holds, and the
        rest on a further row under the same indent. A box too narrow for its own keys must not grow past
        the screen -- and must not lose a key either."""
        rows: list = []
        row: list = []
        used = 0
        for text, style in segs:
            piece = (" " * gap if row else "") + text
            if row and used + _cells(piece) > inner - indent:
                rows.append(row)
                row, used, piece = [], 0, text
            row.append((piece, style))
            used += _cells(piece)
        rows.append(row)
        return [[(" " * indent, "text")] + r for r in rows]

    def _wrapped(self, w: int, text: str, style: str, indent: int) -> list:
        """One sentence, folded, each line indented to `indent` and wearing `style`."""
        return [self._row(w, self._indented(line, style, indent)) for line in self._folded(w, text, indent)]

    def _logs_content(self, w: int, h: int) -> list:
        """The log: the page's own grid -- the time, the source, the words -- newest last, following the
        server like a terminal until it is scrolled back, and the engine and the profiles pinned under it.
        A line longer than the screen is folded rather than cut: a log that hides its own ending is not a
        log. The words keep the line's colour, and a warning or an error says so in words too, so the
        screen never depends on colour alone."""
        sep = f" {MARKS['sep']} "
        follow = "following" if self.follow else "scrolled back"
        state_style = "accent" if self.follow else "dim"
        # what the head must keep is the page's name and the state the log is in: the line count gives way
        # to it, and the subtitle gives way to both, so the screen never stops saying which it is doing
        for left, right in (
                ([(" ", "text"), (PAGE_TITLES["logs"], "title"), ("   ", "text"),
                  (PAGE_SUBS["logs"], "dim")],
                 [(f"{len(self.log_lines)} lines   ", "dim"), (follow, state_style)]),
                ([(" ", "text"), (PAGE_TITLES["logs"], "title")],
                 [(f"{len(self.log_lines)} lines   ", "dim"), (follow, state_style)]),
                ([(" ", "text"), (PAGE_TITLES["logs"], "title")], [(follow, state_style)])):
            if self._wide(left) + 3 + self._wide(right) <= w - 1:
                break
        head = [self._row(w, left, right), self._blank()]
        indent = 1 + 8 + 2 + 12 + 2                       # the time, the gap and the source's column
        rows: list = []
        for entry in self.log_lines:
            stamp = time.strftime("%H:%M:%S", time.localtime(entry.get("t", 0)))
            level = entry.get("lvl")
            words = str(entry.get("msg", ""))
            style = {"warn": "warn", "err": "err"}.get(level, "dim")
            if level in ("warn", "err"):
                # the level in words as well as in colour: a screen must not carry it by colour alone
                words = f"{level}  {words}"
            src = _cut(str(entry.get("src", "")), 12)
            clock = [(" ", "text"), (stamp, "dim"), ("  ", "text"),
                     (src + " " * (12 - _cells(src)), "dim"), ("  ", "text")]
            folded = self._folded(w, words, indent)
            if folded:
                # the time and the source head the words' first line, as the page's grid puts them
                rows.append(self._row(w, clock + self._indented(folded[0], style, 0)[1:]))
                rows += [self._row(w, self._indented(line, style, indent)) for line in folded[1:]]
            else:
                rows.append(self._row(w, clock))
        room = max(1, h - len(head) - 1)
        if self.follow:
            # the top the follow keeps, so the first Up moves the view up one row from the bottom
            self.log_scroll = max(0, len(rows) - room)
            visible = rows[self.log_scroll:self.log_scroll + room]
        else:
            self.log_scroll = min(max(0, self.log_scroll), max(0, len(rows) - 1))
            visible = rows[self.log_scroll:self.log_scroll + room]
        if not visible:
            visible = [self._row(w, self._indented("No output yet.", "dim", 1))]
        built = head + visible
        meta = []
        if self.state.get("engine_bin"):
            meta.append(f"engine {self.state['engine_bin']}" +
                        ("" if self.state.get("engine_bin_found") else " (missing)"))
        if self.state.get("data_dir"):
            meta.append(f"profiles {self.state['data_dir']}")
        while len(built) < h - 1:
            built.append(self._blank())
        if meta:
            built.append(self._row(w, self._indented(sep.join(meta), "dim", 1)))
        return self._window(w, h, built)

    def _window(self, w: int, h: int, built: list) -> list:
        """The screen's window on a page: the rows that fit, and a marker each side when there are more
        out of sight, so a long page never hides that it has one. A marker takes a row of its own rather
        than standing over the row it points at.

        The scroll is adjusted here rather than after the fact, because this is the one place that knows
        the page's own length and the screen's room at once -- and because it must not depend on what the
        last render did: a page laid out twice has to say the same thing twice, or it creeps a row on every
        redraw. The focused row is kept clear of two markers' worth of room, whatever the markers turn out
        to be, so the answer does not change with them."""
        top = self.scroll.get(self.page, 0)
        total = len(built)
        line = self._line_of.get(self.focus.get(self.page, 0)) if self._line_of_page == self.page else None
        if line is not None and total > h:
            room = max(1, h - 2 - (self._hint_rows if self._hint_stop == self.focus.get(self.page) else 0))
            if line < top:
                top = line
            elif line >= top + room:
                top = line - room + 1
        top = min(max(0, top), max(0, total - h))
        above = 1 if top > 0 else 0
        # a marker below is asked for only once the rows it would cost are counted out: a page a row
        # longer than the screen keeps its last row and loses nothing, so it gets no marker either
        room = max(1, h - above)
        below = 1 if top + room < total else 0
        room = max(1, room - below)
        window = built[top:top + room]
        if above:
            window = [self._marker(w, f"{MARKS['up']} {top} above{MARKS['sep']}PgUp")] + window
        if below:
            window = window + [self._marker(w, f"{MARKS['down']} {total - top - room}"
                                              f" more{MARKS['sep']}PgDn")]
        self._win = (top, room)
        return window

    @staticmethod
    def _marker(w: int, text: str) -> list:
        return [(" " * Tui.GUT, "text"), (text, "dim")]

    # --- the overlays: Basalt's menu, its yes/no, and the help ------------------------------
    def _draw_overlay(self, lines: list, w: int, h: int) -> None:
        """The open overlay over the content: a picker, a yes/no, or the help, in a box of the screen's
        own ground with its corners drawn -- the page's own menu, in the terminal's own box."""
        ov = self.overlay
        if ov["kind"] == "help":
            box_w = min(w - 4, 62)
            inner = box_w - 2
            body: list = [[("The terminal's keys", "title")], [("", "text")]]
            for keys, what in (
                ("Tab / 1-6", "the pages"), ("Up / Down", "move between rows"),
                ("Enter", "edit a field, pick a row"), ("Left / Right", "cycle a select's options"),
                ("PgUp / PgDn", "move a page at a time"), ("Esc", "close, cancel, clear"),
                ("p s d", "profile: pick, save, delete"), ("i o", "import / export a config file"),
                ("M R F", "registered model: pick, register, forget"), ("g X", "start / stop the server"),
                ("m", "move the panel's port"), ("w", "the endpoint"), ("f", "the log follows again"),
                ("q", "quit (the server stays on)"),
            ):
                # the key column is fixed and the words fold under it, so a narrow screen reads every
                # key's own words instead of running out of its box
                left = [("  ", "text"), (f"{keys:<12}", "accent")]
                at = self._wide(left)
                folded = self._words(what, max(8, inner - at))
                body.append(left + [(folded[0], "dim")] if folded else left)
                body += [[(" " * at, "text"), (line, "dim")] for line in folded[1:]]
            self._box(lines, w, h, body, box_w)
            return
        if ov["kind"] == "confirm":
            # the question, folded to the box's own width: a confirmation that runs out of its box is
            # not one the reader can finish
            box_w = min(w - 4, 68)
            body = [[(line, "text")] for line in self._folded(box_w - 2, str(ov["text"]), 0)]
            body.append([("", "text")])
            body += self._fold_keys(box_w - 2, 2, [("y  yes", "accent"), ("n / Esc  no", "dim")])
            self._box(lines, w, h, body, box_w)
            return
        # the picker: the page's own dropdown, its rows and the keys that act on them
        items = ov["items"]
        inner = min(w - 6, 64)
        keys = self._fold_keys(inner, 2, [("Enter picks", "accent"), ("d deletes", "dim"),
                                          ("Esc cancels", "dim")])
        # the keys are what the picker is for, so they take their rows first and the list takes what is
        # left; on a short screen the count of what is out of sight is what gives up its row
        budget = h - 6                            # the box's two edges, and the margin it keeps above
        fixed = 3 + len(keys)                     # the title, the gap under it, the gap above the keys
        room = max(1, budget - fixed - 1)
        shown = items[:room]
        body = [[("  ", "text"), (str(ov["title"]), "head")], [("", "text")]]
        for i, item in enumerate(shown):
            label = item or "New settings (not saved)"
            focused = i == ov["cursor"]
            segs = [(" ", "text"), (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                    (" ", "text"), (label[:inner - 5], "sel::text" if focused else "text")]
            body.append(self._row(inner, segs, fill=inner - 1))
        if len(items) > len(shown) and budget - fixed - len(shown) >= 1:
            body.append([("  ", "text"), (f"{MARKS['down']} {len(items) - len(shown)} more", "dim")])
        body.append([("", "text")])
        body += keys
        self._box(lines, w, h, body, inner + 2)

    def _box(self, lines: list, w: int, h: int, body: list, box_w: int) -> None:
        """Write the overlay's rows over the content, centred, in a box of the screen's own ground: the
        corner, the sides, and the rows inside, padded so nothing of the page shows through. A body taller
        than the screen is trimmed to what the box holds and says how much went, so an overlay never hides
        that it has more; and no row inside it can reach past its own edge."""
        rows = max(1, max(3, h - 4) - 2)             # the rows the box can hold inside its corners
        if len(body) > rows:
            keep = max(1, rows - 1)
            body = body[:keep] + [[("  ", "text"),
                                   (f"{MARKS['down']} {len(body) - keep} more", "dim")]]
        box_h = len(body) + 2
        top = max(2, (h - box_h) // 2)
        left = max(0, (w - box_w) // 2)
        inner = max(1, box_w - 2)
        M = MARKS
        edges = [M["tl"] + M["rule"] * inner + M["tr"]]
        edges += [M["vbar"]] * (box_h - 2)
        edges += [M["bl"] + M["rule"] * inner + M["br"]]
        while len(lines) < top + box_h:
            lines.append([])
        for row in range(box_h):
            y = top + row
            while len(lines) <= y:
                lines.append([])
            if row == 0 or row == box_h - 1:
                lines[y] = [(" " * left, "text"), (edges[row], "rule")]
                continue
            content = self._clip(inner, body[row - 1]) if row - 1 < len(body) else [("", "text")]
            used = self._wide(content)
            if used < inner:
                last = content[-1][1] if content else "text"
                content = list(content) + [(" " * (inner - used), last if last.startswith("sel::") else "text")]
            lines[y] = [(" " * left, "text"), (M["vbar"], "rule")] + list(content) + [(M["vbar"], "rule")]


# --- the terminal: the only part that needs one -------------------------------------------------

# The terminal's own 16 colours, for the screens that have no 256-colour palette to spend: Basalt's
# tokens as near to them as that palette allows.
_ANSI16 = {"ground": 0, "surface": 0, "raised": 8, "line": 8, "fg": 15, "fg2": 7, "fg3": 8,
           "accent": 9, "ember": 9, "olivine": 10, "sulfur": 11, "garnet": 1, "ink": 0}


def _plain_attrs(curses) -> dict:
    """A screen with no colour to spend: the structure stays, and what the colour said leans on bold,
    dim and reverse. A selected row is reverse, which is all a monochrome screen has for it."""
    out: dict = {}
    for name, (fg, bg, bold) in STYLES.items():
        attr = 0
        if bold or fg in ("accent", "ember", "garnet"):
            attr |= curses.A_BOLD
        if fg == "fg3" and not bold:
            attr |= curses.A_DIM
        if bg in ("raised", "ember"):
            attr |= curses.A_REVERSE
        out[name] = attr
    return out


def _init_colors() -> dict:
    """The styles as curses attributes: Basalt's tokens at the 256-colour entry nearest them, the
    terminal's own 16 where it has no 256-colour palette, and bold and reverse where it has none."""
    import curses
    if not curses.has_colors():
        return _plain_attrs(curses)
    colours = _ANSI16 if curses.COLORS < 256 else IDX_OF
    curses.start_color()
    pairs: dict[str, int] = {}

    def pair(name: str) -> int:
        if name not in pairs:
            fg, bg, _bold = STYLES[name]
            curses.init_pair(len(pairs) + 1, colours[fg], colours[bg or "ground"])
            pairs[name] = len(pairs)
        return pairs[name] + 1

    attrs: dict = {}
    for name, (_fg, _bg, bold) in STYLES.items():
        attrs[name] = curses.color_pair(pair(name)) | (curses.A_BOLD if bold else 0)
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


def _character(scr, first: int) -> str | None:
    """A byte curses had no name for: the start of a UTF-8 character the screen did not assemble into one.
    getch() hands back bytes, so a model path or an alias in another script arrives as two to four of
    them; the bytes that follow complete the character -- a terminal sends them together -- and the
    character is what the form takes. A sequence cut short by a key of its own puts that key back, so
    nothing typed is ever eaten."""
    tail = 3 if first >= 0xF0 else 2 if first >= 0xE0 else 1
    body: list = []
    scr.timeout(20)
    try:
        for _ in range(tail):
            byte = scr.getch()
            if not 0x80 <= byte < 0xC0:                 # -1 on a timeout, or a key of its own
                if byte >= 0:
                    _push_back(scr, byte)
                return None
            body.append(byte)
    finally:
        scr.timeout(200)
    try:
        return bytes([first, *body]).decode("utf-8")
    except UnicodeDecodeError:
        for byte in reversed(body):                     # not a character after all: back to the screen
            _push_back(scr, byte)
        return None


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
    """One screenful of the frame. The screen's ground is Basalt's own --basalt-950, set as the window's
    background so every cell the frame does not name still wears it: the page's surfaces are the design,
    not an accident of the terminal's theme."""
    import curses
    h, w = scr.getmaxyx()
    ground = attrs.get("ground")
    if ground:
        scr.bkgdset(" ", ground)
    scr.erase()
    for y, segments in enumerate(tui.frame(w, h)):
        if y >= h:
            break
        x = 0
        for text, style in segments:
            # the screen's last column is written too, so a rule runs to its edge; curses refuses the
            # bottom-right cell of the screen and the refusal is caught below
            room = w - x
            if room <= 0:
                break
            chunk = text[:room]
            if chunk:
                try:
                    scr.addstr(y, x, chunk, attrs.get(style, 0))
                except curses.error:
                    pass
            x += len(chunk)
    # the cursor belongs to the open edit, and nowhere else
    at = tui.input_cursor(w, h)
    try:
        curses.curs_set(1 if at else 0)
    except curses.error:
        pass                      # a terminal that will not show the cursor still takes it where it belongs
    if at:
        try:
            scr.move(at[1], at[0])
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
        elif key >= 0xC0:
            sym = _character(scr, key)          # the start of a character curses could not name
            if sym is None:
                continue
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
