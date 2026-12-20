"""Basalt Controller -- the terminal: the model, the context, the parallel requests and the server.

Design: the screen is built around what a run needs and nothing else. The Main page carries the three
decisions -- which model, at what context, with how many requests in parallel -- each one row that
Left/Right changes and Enter lists or types, with the managed server's expert map and Start/Stop below. Everything else
lives on the Settings page: the rest of the form in its groups, the registry, the profiles, import and
export, and the panel's port; the Logs page follows the server's output like a terminal. The panel's field
definitions (/api/fields) remain the single source of the form, desktop/forms.py every mapping the window
does, and the contract is the window's: attaching to a panel that already runs on this PC, or starting one
as its daemon; quitting the terminal leaves the panel and the server it started on. The model and the frame
below are plain Python -- a test drives them without a display; only run() needs a terminal.

The Main page's e key opens a full-screen honeycomb expert map with Decode and Prefill speeds; e or Esc returns
to the compact preview. Defaults are preserved per model: picking a registered model loads its stored config exactly -- the
settings its dedicated run script uses. The terminal opens on the running server's config when one runs,
else on the model it last opened on (remembered in the panel's data dir, tui.json), else on the first
registered model, else on the machine's defaults.

Keys (also on the help page, ?):
  Tab / 1-3      Main, Settings, Logs     Up / Down    move between rows
  Enter          act on the focused row: pick a model, type a value, start, stop
  Left / Right   flip the model, step the context and the parallel requests, cycle a select
  s / x          start / stop the server, from any page
  PgUp / PgDn    move a page at a time    Esc          close, cancel, clear
  q              quit (the panel and its server stay on)     ?   this help
  Main page:     e full-screen expert map; Esc returns to the compact view
  Settings page: p/S/d profiles, M/R/F registered models, D detect folder, E/e engines, i/o import/export, m port
  Logs page:     Up/Down scroll; following resumes when the scrolling stops, f toggles

Look: the page's own, in the terminal's terms. serve/web/app.css states Basalt's tokens and PALETTE below
carries each one at the 256-colour entry nearest it; the marks are the ones every monospace font a terminal
runs carries, and no meaning rests on a mark alone -- a warning says "warn", the state says its word, and a
screen that is not UTF-8 draws plain ASCII instead. The screen's ground is Basalt's own, so its surfaces are
the design and not an accident of the terminal's theme.
"""
from __future__ import annotations

import json
import math
import queue
from bisect import bisect_left
import re
import threading
import time
import unicodedata
from pathlib import Path

from . import forms
from .api import Api, ApiError

POLL_S = 1.5                       # how often the panel's state and log are asked for
LOG_LINES_MAX = 400                # the log page keeps a bounded view, like the window's
LOG_RESUME_S = 3.0                 # the log follows again this long after the last scroll key
RECENT_MAX = 20                    # the overview's activity card reads the last few
INFO_DEBOUNCE_S = 0.35             # a typed model path is asked about once it rests
PROFILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
STATE_TEXT = {"stopped": "Stopped", "starting": "Starting", "loading": "Loading", "ready": "Ready",
              "stopping": "Stopping", "failed": "Failed", "offline": "Panel offline"}
RUNNING_STATES = ("starting", "loading", "ready", "stopping")

# --- the pages --------------------------------------------------------------------------------------
PAGES = ("main", "settings", "logs")
PAGE_TITLES = {"main": "Main", "settings": "Settings", "logs": "Logs"}
PAGE_SUBS = {
    "main": "The model, the context, the parallel requests, and the server",
    "settings": "Every other setting, the registry, the profiles and the panel",
    "logs": "The managed server's output, newest last",
}
# The main page's rows, in focus order: the three decisions, then the server's two actions.
MAIN_ROWS = ("model", "context", "parallel", "start", "stop")
# The form keys the main page carries; the settings page shows every field but these.
MAIN_FIELDS = ("model", "max-context", "max-running")
# The settings page's groups, in the order the page lists them.
SETTINGS_GROUPS = {"model": "Model & hardware", "sample": "Generation", "server": "Server",
                   "mem": "Memory and cache", "draft": "Drafting and prompt"}
# The context sizes Left/Right step through: the sizes the run scripts and the docs name, from the
# smallest a conversation is worth to the largest the KV cache is asked to hold.
CONTEXT_LADDER = (16384, 32768, 65536, 131072, 262144, 524288, 1048576)
PARALLEL_MAX = 64                  # Basalt's own bound on the request slots (RUNNING_MAX)
NEW_MODEL = "Point at a model file..."
DETECT_FOLDER = "Detect models in a folder..."
DETECT_FOLDER_ACTION = object()             # a picker payload, not a model name
PROFILE_NEW = "New settings (not saved)"
# The keys each page's footer line carries, and what the screen keeps when it is too narrow for all of
# them: the rank says what leaves first, and the page's own actions are what a narrow screen gives up.
PAGE_KEYS = {
    "main": [("Up/Down move", 6), ("Enter act", 6), ("Left/Right change", 5), ("s start", 5), ("x stop", 5),
             ("e full map", 4), ("Tab pages", 4), ("? help", 4), ("q quit", 3)],
    "settings": [("Up/Down move", 6), ("Enter edit", 6), ("p/S/d profiles", 5), ("M/R/F models", 5),
                 ("D detect", 4), ("E/e engines", 5), ("s start", 5), ("x stop", 5),
                 ("Left/Right cycle", 4), ("i/o import/export", 3), ("m port", 3), ("? help", 4)],
    "logs": [("Up/Down scroll", 5), ("f follow", 5), ("s start", 4), ("x stop", 4), ("? help", 4)],
}
# The help page's own rows: the key, and what it does, in the order a reader looks for them.
HELP = [
    ("Tab / 1-3", "the pages: Main, Settings, Logs"),
    ("Up / Down", "move between rows"),
    ("Enter", "act: pick a model, type a value, start, stop"),
    ("Left / Right", "flip the model, step the context and the requests, cycle a select"),
    ("s / x", "start / stop the server, from any page"),
    ("PgUp / PgDn", "move a page at a time, or a picker's list"),
    ("Esc", "close, cancel, clear"),
    ("?", "this help"),
    ("q", "quit (the panel and its server stay on)"),
    ("p / S / d", "Settings: profile pick, save as, delete"),
    ("M / R / F", "Settings: registered model pick, register, forget"),
    ("D", "Settings: detect new packs in a folder"),
    ("E / e", "Settings: default engine / this model's engine"),
    ("i / o", "Settings: import / export a config file"),
    ("m", "Settings: move the panel's port"),
    ("w", "the endpoint"),
    ("f", "Logs: the log follows again"),
    ("e", "Main: full-screen honeycomb map with Decode/Prefill speeds; Esc returns"),
]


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
    "t-vram": ("--t-vram", "#C2CAD0", 251),
    "t-peer": ("--t-peer", "#6E9CC9", 74),
    "t-cpu": ("--t-cpu", "#5E6A75", 242),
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
             "down": "↓", "up": "↑", "left": "←", "right": "→", "dash": "—", "mark": "■", "sep": "·",
             "expert0": "░", "expert1": "▒", "expert2": "▓", "expert3": "█"}
MARKS_ASCII = {"rule": "-", "vbar": "|", "tl": "+", "tr": "+", "bl": "+", "br": "+", "bar": ">",
               "dot": "*", "ring": "o", "full": "#", "empty": ".", "ok": "*", "warn": "!", "err": "x",
               "down": "v", "up": "^", "left": "<", "right": ">", "dash": "--", "mark": "#", "sep": ".",
               "expert0": ".", "expert1": ":", "expert2": "+", "expert3": "#"}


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
    "expert-vram": ("t-vram", None, False),
    "expert-vram-recent": ("t-vram", None, True),
    "expert-peer": ("t-peer", None, False),
    "expert-peer-recent": ("t-peer", None, True),
    "expert-cpu": ("t-cpu", None, False),
    "expert-cpu-recent": ("t-cpu", None, True),
    "expert-ssd": ("sulfur", None, False),
    "expert-ssd-recent": ("sulfur", None, True),
    "expert-miss": ("accent", None, True),
}
# The selected row keeps every segment's own colour and takes the fill behind it, as the page's selected
# row does (.mon-row[aria-selected]); so each style a row can wear has a variant on that fill.
for _name in ("text", "dim", "head", "title", "accent", "ok", "warn", "err", "mark", "label", "focus"):
    _fg, _bg, _bold = STYLES[_name]
    STYLES[f"sel::{_name}"] = (_fg, "raised", _bold)
del _name, _fg, _bg, _bold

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
    """(the words an edit of `room` cells shows, the caret's cell inside them).

    Choose the start in cell coordinates, not character coordinates. For a character under the caret,
    its whole width must fit; for a caret at the end, the insertion cell must fit too. Combining marks
    stay attached to their base rather than becoming a window's first visible character.
    """
    index = max(0, min(index, len(text)))
    room = max(1, room)
    offsets = [0]
    for ch in text:
        offsets.append(offsets[-1] + _cell_of(ch))
    at = offsets[index]
    zero_width = index < len(text) and _cell_of(text[index]) == 0
    base = index - 1
    if zero_width:
        while base >= 0 and _cell_of(text[base]) == 0:
            base -= 1
    if index < len(text) and not zero_width:
        width = _cell_of(text[index])
        if width > room:
            return "", 0
        desired = at - (room - width)
    else:
        desired = at - (room - 1)
    start = min(index, bisect_left(offsets, desired, 0, index + 1))
    if zero_width and base >= 0:
        start = min(start, base)
    else:
        while start < len(text) and _cell_of(text[start]) == 0:
            start += 1
    shown = _cut(text[start:], room)
    caret = at - offsets[start]
    if (index == len(text) or zero_width) and text and (not shown or caret >= room):
        # A final wide character can make the exact insertion cell impossible to fit. Keep a visible
        # tail when possible, and clamp only that otherwise-unrepresentable caret.
        first = max(0, base) if zero_width else max(0, index - 1)
        for candidate_start in range(first, -1, -1):
            while candidate_start < len(text) and _cell_of(text[candidate_start]) == 0:
                candidate_start += 1
            candidate = _cut(text[candidate_start:], room)
            actual = at - offsets[candidate_start]
            if candidate and actual <= room:
                start, shown, caret = candidate_start, candidate, min(actual, room - 1)
                break
    return shown, min(caret, room - 1)


def _int_or_none(text) -> int | None:
    """A whole number as the screen holds it, or None: the form's fields are strings until they parse."""
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def _num(text) -> str:
    """A whole number with thousands separators, for the screen; anything else as it stands."""
    n = _int_or_none(text)
    return f"{n:,}" if n is not None else str(text)


EXPERT_LETTERS = ("V", "P", "R", "S")
EXPERT_STYLES = ("vram", "peer", "cpu", "ssd")
EXPERT_MAX_COLS = 32                       # 64 terminal cells: a bounded column, not the whole screen
EXPERT_HONEYCOMB_MAX_COLS = 24             # 24 three-cell honeycomb cells: 72 columns including gaps
EXPERT_HONEYCOMB_CELL_ASPECT = 1.5         # a three-column terminal cell is about 1.5 rows tall
EXPERT_HONEYCOMB_TARGET_ASPECT = 1.6       # the browser's map is a balanced column, not a wide strip


def _finite_number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except (OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _unit_share(value) -> float | None:
    """A finite ratio in its meaningful range; malformed server values cannot draw negative or >100% shares."""
    number = _finite_number(value)
    return None if number is None else min(1.0, max(0.0, number))


def _expert_sample_indices(size: int, count: int) -> list[int]:
    """Evenly spaced sample indices, including the middle of each equal stretch."""
    if size <= 0 or count <= 0:
        return []
    count = min(size, count)
    if count == size:
        return list(range(size))
    return [((2 * i + 1) * size) // (2 * count) for i in range(count)]


def _expert_intensity(value) -> int:
    """The browser's recent-lookup brightness, quantized to four terminal glyphs.

    The engine reports lookups in its sampling window.  Keep the same exponential response as the
    browser (0.3 + 0.7 * (1 - exp(-v / 8))) rather than treating every nonzero count as equally hot.
    """
    recent = max(0.0, _finite_number(value) or 0.0)
    opacity = .3 + .7 * (1 - math.exp(-recent / 8))
    if opacity >= .75:
        return 3
    if opacity >= .60:
        return 2
    if opacity >= .45:
        return 1
    return 0


def _request_read_rate(request: dict) -> float | None:
    """The browser's meaningful prefill rate: newly read tokens per second, at least 512 tokens."""
    prompt = _finite_number(request.get("prompt_tokens")) or 0.0
    reused = _finite_number(request.get("reused")) or 0.0
    prompt_ms = _finite_number(request.get("prompt_ms"))
    read = prompt - reused
    if prompt_ms is None or prompt_ms <= 0 or read < 512:
        return None
    try:
        # Multiply first: prompt_ms / 1000 can underflow to zero for a positive subnormal value.
        rate = read * 1000 / prompt_ms
    except (OverflowError, ZeroDivisionError):
        return None
    return rate if math.isfinite(rate) else None


def _speed_figures(metrics: dict) -> dict:
    """Decode and prefill figures with the same live/last-request rules as the browser."""
    if not isinstance(metrics, dict):
        metrics = {}
    live = metrics.get("live") if isinstance(metrics.get("live"), dict) else {}
    requests = [r for r in (metrics.get("requests") if isinstance(metrics.get("requests"), list) else [])
                if isinstance(r, dict)]
    state = live.get("state")
    decode_live = _finite_number(live.get("tok_s")) if state == "generating" else None
    decode = decode_live
    decode_note = "live" if decode_live is not None else ""
    if decode is None:
        for request in requests:
            decode = _finite_number(request.get("decode_tok_s"))
            if decode is not None:
                decode_note = "last request"
                break
    prefill_live = _finite_number(live.get("prefill_tok_s_mean")) if state == "reading" else None
    prefill_is_live = prefill_live is not None and prefill_live > 0
    prefill = prefill_live if prefill_is_live else None
    prefill_note = "live" if prefill_is_live else ""
    if not prefill_is_live:
        for i, request in enumerate(requests):
            rate = _request_read_rate(request)
            if rate is not None:
                prefill = rate
                prefill_note = "last request" if i == 0 else "last read"
                break
    return {"decode": decode, "decode_live": decode_live is not None, "decode_note": decode_note,
            "prefill": prefill, "prefill_live": prefill_is_live, "prefill_note": prefill_note}


def _honeycomb_grid(total: int, available_cols: int, max_rows: int) -> tuple[int, int, int]:
    """Choose (columns, rows, shown) for a bounded, browser-like honeycomb grid.

    Prefer the most cells among layouts whose visual aspect ratio is roughly 1..2.5.  On a tiny
    terminal that rule can leave only a handful of cells, so density wins there rather than making
    the map disappear.  The aspect is approximate: terminal fonts are not square SVG hexagons.
    """
    total = max(1, int(total))
    available_cols = max(1, min(int(available_cols), total))
    max_rows = max(1, int(max_rows))
    candidates = []
    for cols in range(1, available_cols + 1):
        rows = min(max_rows, (total + cols - 1) // cols)
        shown = min(total, cols * rows)
        aspect = cols * EXPERT_HONEYCOMB_CELL_ASPECT / rows
        candidates.append((cols, rows, shown, aspect))
    balanced = [c for c in candidates if 1.0 <= c[3] <= 2.5]
    if balanced:
        balanced_shown = max(c[2] for c in balanced)
        if balanced_shown >= min(total, max(8, total // 4)):
            candidates = [c for c in balanced if c[2] == balanced_shown]
        else:
            shown = max(c[2] for c in candidates)
            candidates = [c for c in candidates if c[2] == shown]
    else:
        shown = max(c[2] for c in candidates)
        candidates = [c for c in candidates if c[2] == shown]
    best = min(candidates, key=lambda c: (abs(c[3] - EXPERT_HONEYCOMB_TARGET_ASPECT), -c[0]))
    return best[0], best[1], best[2]


def _expert_split(tier_ids: list[int], shares: list, count: int) -> list[int | None]:
    """Allocate cells by largest remainder; None means that no split was reported."""
    weights = [max(0.0, _finite_number(share) or 0.0) for share in shares]
    scale = max(weights, default=0.0)
    if scale <= 0:
        return [None] * count
    # Scale first: summing byte counts or other finite values can overflow even though their ratios are valid.
    weights = [weight / scale for weight in weights]
    total = sum(weights)
    exact = [weight / total * count for weight in weights]
    whole = [int(value) for value in exact]
    left = count - sum(whole)
    order = sorted(range(len(weights)), key=lambda i: exact[i] - whole[i], reverse=True)
    for i in order:
        if left <= 0:
            break
        whole[i] += 1
        left -= 1
    cells = [tier_ids[i] for i, number in enumerate(whole) for _ in range(number)]
    return cells + [None] * (count - len(cells))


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
        self.model_sel = ""                       # the registered model the form stands on; "" is none
        self.engine_override: str | None = None   # None: registry/default; "": explicitly the default
        self.default_engine = ""                  # the panel's fallback, not necessarily a running server's
        self.default_engine_found = False
        self.reg_defaults: dict[str, str] = {}    # the context and the requests the opened config carries
        self.state: dict = {"state": "stopped"}
        self.server_metrics: dict | None = None
        self._poll_metrics: dict | None = None
        self.data_dir = ""                        # the panel's data dir, from its first answer
        self.log_lines: list[dict] = []
        self.recent: list[dict] = []
        self.log_cursor = 0
        self.log_scroll = 0                       # the log page's top offset; follow parks it at the bottom
        self.follow = True
        self._log_scroll_at = 0.0                 # the last scroll key's moment; following resumes after it
        self.page = "main"
        self.expert_full = False                  # Main's e key: use the content area for the whole map
        self.focus: dict[str, int] = {p: 0 for p in PAGES}
        self.overlay: dict | None = None          # the open picker/confirm/help, or None
        self.input_mode: dict | None = None       # the open text edit: title, text, pos, on_done
        self.message: tuple | None = None         # (kind, text), until replaced or cleared
        self.port_warning = ""
        self.port_warn_dismissed = False
        self.busy = False
        self.quit_requested = False
        self.scroll: dict[str, int] = {p: 0 for p in PAGES}   # a long page's top row; 0 opens at the top
        self._touched = False                     # the user has edited the form since it opened
        self._opened = False                      # the first real state has been answered
        self._line_of: dict[int, int] = {}        # where the last render put each focus stop, for scrolling
        self._line_of_page = ""
        self._label_w_of_page = 0                 # the label column the last render used, for a hint's indent
        self._hint_stop: int | None = None        # the focus stop the last render put a hint under
        self._hint_rows = 0                       # and how many rows that hint took
        self.lock = threading.Lock()
        self.inbox: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._poll_state: dict | None = None
        self._pending: list[dict] = []
        self._info_path: str | None = None
        self._info_deadline = 0.0
        self._info_generation = 0
        self._profile_generation = 0
        self._profile_request = ""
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

    def _cancel_profile_load(self) -> None:
        """Invalidate a profile answer that could otherwise overwrite a newer form or selection."""
        self._profile_generation += 1
        self._profile_request = ""

    def _edit(self) -> None:
        """The form is the user's now: the opening's own pick must not land on top of it."""
        self._touched = True
        self._cancel_profile_load()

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
        """What every view opens with: the fields, the machine's defaults, the profiles and the registry.
        Which model the form stands on is decided by the panel's first answer: the running server's config,
        the remembered model, or the first registered one (_first_state)."""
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
        try:
            engine = self._asked("the default engine", lambda: self.api.engine())
        except ApiError:
            engine = None
        if isinstance(engine, dict):
            self.default_engine = str(engine.get("engine_bin") or "")
            self.default_engine_found = bool(engine.get("engine_bin_found"))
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
            r = self.api.logs(None if self.log_cursor == 0 else self.log_cursor)
            if isinstance(r, dict):
                got = r.get("lines")
                # a line the terminal cannot read is one line lost, not a screen it can no longer draw
                lines = [entry for entry in (got if isinstance(got, list) else [])
                         if isinstance(entry, dict)]
                last = r.get("last")
                if isinstance(last, int) and not isinstance(last, bool):
                    self.log_cursor = max(0, last)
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

    def _metrics_once(self, state: dict) -> dict | None:
        """One metrics answer; a stopped server or a lost connection simply means no map this round."""
        if state.get("state") != "ready":
            return None
        try:
            data = self.api.server_metrics()
        except ApiError:
            return None
        return data if isinstance(data, dict) else None

    def _metrics_loop(self) -> None:
        """Poll the managed server's metrics without holding up state and log polling."""
        while not self._stop.is_set():
            with self.lock:
                state = self.state
            try:
                metrics = self._metrics_once(state)
            except Exception:                   # one bad answer is one lost map, not a dead monitor thread
                metrics = None
            with self.lock:
                self._poll_metrics = metrics
            self._stop.wait(POLL_S)

    def tick(self) -> None:
        """One turn of the main loop: the poll's answers land, the workers' posts run, a rested model path is
        asked about."""
        with self.lock:
            if self._poll_state is not None:
                self.state = self._poll_state
                self._poll_state = None
            lines, self._pending = self._pending, []
            self.server_metrics = self._poll_metrics
        self.apply_state(self.state)
        if lines:
            self.append_log(lines)
        self.drain()
        self._check_info()
        self._resume_follow()

    def _resume_follow(self) -> None:
        """Reading backwards is a pause, and a terminal returns to the newest line when the reading stops:
        the log follows again LOG_RESUME_S after the last scroll key. The check lives here, on the loop's
        clock, so the frame itself stays what it laid out -- twice, saying the same thing twice."""
        if self.follow or not self._log_scroll_at:
            return
        if time.time() - self._log_scroll_at >= LOG_RESUME_S:
            self.follow = True
            self._log_scroll_at = 0.0
            self.log_scroll = max(0, len(self.log_lines))

    def apply_state(self, st: dict) -> None:
        if st.get("state") != "ready":
            self.server_metrics = None
            with self.lock:
                self._poll_metrics = None
        rc = st.get("running_config")
        self.running_json = json.dumps(rc, sort_keys=True) if rc else None
        self.port_warning = str(st.get("port_warning") or "")
        cp = st.get("controller_port")
        if isinstance(cp, int) and cp > 0:
            self.panel_port = cp
        if st.get("data_dir"):
            self.data_dir = str(st["data_dir"])
        if "default_engine_bin" in st:
            self.default_engine = str(st.get("default_engine_bin") or "")
            self.default_engine_found = bool(st.get("default_engine_bin_found"))
        # the form opens once, on the panel's first real answer -- the placeholder and a panel that is
        # offline carry neither key, and a user who edits before the answer lands keeps their own form
        if not self._opened and ("controller_port" in st or "data_dir" in st):
            self._opened = True
            if not self._touched:
                self._first_state(st)

    def _first_state(self, st: dict) -> None:
        """What the form stands on when it opens. A running server's own config is the truth of the
        moment, so it comes first; else the model the terminal last opened on, remembered in the data
        dir; else the first registered model -- whose stored settings are the ones its run script uses;
        else the machine's defaults, which the form already holds."""
        entry = None
        rc = st.get("running_config")
        if isinstance(rc, dict):
            models = rc.get("models")
            if isinstance(models, list) and models and isinstance(models[0], dict):
                entry = models[0]
        if entry is not None and (str(entry.get("model") or "").strip()
                                  or str(entry.get("alias") or "").strip()):
            self._apply_config(rc)
            path = str(entry.get("model") or "")
            for m in self.models:
                cfg = m.get("config") if isinstance(m, dict) else None
                packed = (cfg.get("models") or [{}]) if isinstance(cfg, dict) else []
                if (path and isinstance(packed[0], dict)
                        and str(packed[0].get("model") or "") == path):
                    self.model_sel = str(m.get("name") or "")
                    self.engine_override = str(m["engine_bin"]) if m.get("engine_bin") else None
                    self.reg_defaults = {}
                    self._capture_defaults(cfg)
                    break
            else:
                self._capture_defaults(rc)
            self._schedule_info()
            self._say("ok", "the form opens on the running server's settings")
            return
        names = self._registered_names()
        remembered = self._read_memory()
        name = remembered if remembered in names else (names[0] if names else "")
        if name:
            self._load_model_config(name, announce=True, remember=False)

    def append_log(self, lines: list[dict]) -> None:
        self.log_lines.extend(lines)
        del self.log_lines[:-LOG_LINES_MAX]
        self.recent.extend(lines)
        del self.recent[:-RECENT_MAX]

    # --- the model's memory: which model the terminal opened on last ----------------------
    def _memory_path(self) -> Path | None:
        if not self.data_dir:
            return None
        try:
            return Path(self.data_dir) / "tui.json"
        except (TypeError, ValueError, OSError):
            return None

    def _read_memory(self) -> str:
        """The model the terminal last opened on, by its registered name; "" when there is no memory.
        A memory that cannot be read is no memory, never an error: the opening falls back to its own."""
        path = self._memory_path()
        if path is None:
            return ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        name = data.get("model") if isinstance(data, dict) else None
        return str(name) if isinstance(name, str) else ""

    def _write_memory(self, name: str) -> None:
        """Best effort: the memory is a convenience, and a data dir that will not take a file must not
        end the terminal."""
        path = self._memory_path()
        if path is None or not name:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": name}) + "\n", encoding="utf-8")
        except OSError:
            pass

    # --- the form -------------------------------------------------------------------
    def _apply_config(self, cfg) -> None:
        self._cancel_profile_load()
        self.base = cfg
        # A profile, import or running config is a new form, not an edit of the previously selected registry entry.
        self.model_sel = ""
        self.engine_override = None
        self.reg_defaults = {}
        for f in self.fields:
            self.values[f["key"]] = forms.read_value(cfg, f)
        self._schedule_info()

    def _capture_defaults(self, cfg) -> None:
        """The context and the parallel requests the config this form opened on carries: what the main
        page's notes call the model's own default -- the registered settings, or the running server's."""
        self.reg_defaults = {}
        for key in ("max-context", "max-running"):
            f = self._field_of(key)
            if not f:
                continue
            value = forms.read_value(cfg, f).strip()
            if value:
                self.reg_defaults[key] = value

    def _schedule_info(self) -> None:
        """The model file's own words follow the typed path, once it rests."""
        self._info_generation += 1
        self.model_info = None                       # never leave the previous pack's words on the new path
        self._info_path = self.values.get("model", "").strip()
        self._info_deadline = time.time() + INFO_DEBOUNCE_S if self._info_path else 0.0

    def _check_info(self) -> None:
        if not self._info_path or self._info_deadline == 0.0 or time.time() < self._info_deadline:
            return
        path, self._info_path, self._info_deadline = self._info_path, None, 0.0
        generation = self._info_generation
        self._spawn(lambda: self._info_work(path, generation))

    def _info_work(self, path: str, generation: int) -> None:
        try:
            info = self.api.model_info(path)
        except ApiError as e:
            info = {"error": str(e)}
        self._post(lambda: self._info_done(path, info, generation))

    def _info_done(self, path: str, info: dict, generation: int | None = None) -> None:
        if generation is not None and generation != self._info_generation:
            return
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

    def _field_of(self, key: str) -> dict | None:
        return next((f for f in self.fields if f["key"] == key), None)

    # --- the model row: pick, flip, point, register, forget --------------------------------
    def _registered_names(self) -> list:
        """The registered models the screen can name, in the registry's own order. A model whose settings
        the panel could not shape stays listed -- picking it says so in words -- because a model the
        registry carries is one the screen must not hide."""
        return [str(m["name"]) for m in self.models
                if isinstance(m, dict) and str(m.get("name") or "")]

    def _model_by_name(self, name: str) -> dict | None:
        return next((m for m in self.models
                     if isinstance(m, dict) and str(m.get("name") or "") == name), None)

    def _pick_model(self) -> None:
        items = [(name, name) for name in self._registered_names()]
        items.append((DETECT_FOLDER, DETECT_FOLDER_ACTION))
        items.append((NEW_MODEL, None))
        self._picker("registered models", items, self._load_model_choice)

    def _load_model_choice(self, i: int) -> None:
        items = self.overlay_items()
        if not 0 <= i < len(items):
            self.overlay = None
            return
        payload = items[i][1]
        self.overlay = None
        if payload is DETECT_FOLDER_ACTION:
            return self._detect_folder()
        if payload is None:
            return self._point_at_model()
        self._load_model_config(str(payload))

    def _load_model_config(self, name: str, announce: bool = True, remember: bool = True) -> None:
        """The registered model's stored config, exactly as it was registered: the settings its run
        script uses. The form takes them whole, so a start is the run script's run."""
        m = self._model_by_name(name)
        cfg = m.get("config") if isinstance(m, dict) else None
        if not isinstance(cfg, dict):
            return self._say("err", f"the registered model {name} has no settings to load")
        self._apply_config(json.loads(json.dumps(cfg)))
        self.model_sel = name
        self.engine_override = str(m["engine_bin"]) if m.get("engine_bin") else None
        self._capture_defaults(cfg)
        self._schedule_info()
        if remember:
            self._write_memory(name)
        if announce:
            self._say("ok", f"{name}: its registered settings are loaded")

    def _cycle_model(self, delta: int) -> None:
        """Flip through the registered models, wrapping: the quick way between the packs this PC runs."""
        names = self._registered_names()
        if not names:
            return self._say("err", "none registered yet: Enter on the Model row points at a model file")
        cur = self.model_sel if self.model_sel in names else ""
        i = names.index(cur) if cur else (-1 if delta > 0 else 0)
        self._load_model_config(names[(i + delta) % len(names)])

    def _point_at_model(self) -> None:
        self._prompt("model file (.basalt) to point at", self.values.get("model", "").strip(),
                     self._pointed_at)

    def _pointed_at(self, path: str) -> None:
        path = path.strip()
        if not path:
            return self._say("err", "name the model file to point at")
        self.values["model"] = path
        self.model_sel = ""
        self.engine_override = None
        self.reg_defaults = {}
        self._edit()
        self._schedule_info()
        self._say("ok", f"{forms.basename(path)}: not registered -- M picks it again, and the Settings "
                        "page's R stores it under a name")

    def _detect_folder(self) -> None:
        self._prompt("folder to scan for .basalt models", "",
                     lambda t: self._spawn(lambda: self._detect_folder_work(t)))

    def _detect_folder_work(self, folder: str) -> None:
        folder = folder.strip()
        if not folder:
            self._post(lambda: self._say("err", "name the folder to scan"))
            return
        cfg, errors = self._build()
        if errors:
            self._post(lambda: self._say("err", "; ".join(errors)))
            return
        try:
            result = self.api.detect_models(folder, cfg)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._detect_folder_done(result))

    def _detect_folder_done(self, result) -> None:
        if not isinstance(result, dict):
            return self._say("err", "the panel did not answer with a model detection result")
        models = result.get("models")
        if isinstance(models, list):
            self.models = models
        registered = result.get("registered") or []
        skipped = result.get("skipped") or []
        errors = result.get("errors") or []
        message = f"detected {len(registered)} new model(s)"
        if skipped:
            message += f"; kept {len(skipped)} existing registration(s)"
        if errors:
            self._say("warn", message + "; " + "; ".join(str(e) for e in errors))
        elif not registered and not skipped:
            self._say("warn", "no .basalt models found in that folder")
        else:
            self._say("ok", message + "; M picks one, R saves its defaults")

    def _choose_default_engine(self) -> None:
        current = self.default_engine or str(self.state.get("default_engine_bin") or "")
        self._prompt("default Basalt engine (empty: built-in)", current,
                     lambda t: self._spawn(lambda: self._default_engine_work(t)))

    def _default_engine_work(self, raw: str) -> None:
        try:
            result = self.api.set_engine(raw.strip())
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return
        self._post(lambda: self._default_engine_done(result))

    def _default_engine_done(self, result) -> None:
        if not isinstance(result, dict) or not isinstance(result.get("engine_bin"), str):
            return self._say("err", "the panel did not answer with the default engine")
        self.default_engine = result["engine_bin"]
        self.default_engine_found = bool(result.get("engine_bin_found"))
        self.state["default_engine_bin"] = self.default_engine
        self.state["default_engine_bin_found"] = self.default_engine_found
        if self.state.get("state") not in RUNNING_STATES:
            self.state["engine_bin"] = self.default_engine
            self.state["engine_bin_found"] = self.default_engine_found
        self._say("ok", f"default engine: {self.default_engine}" if self.default_engine
                  else "default engine reset to the built-in path")

    def _choose_model_engine(self) -> None:
        current = self.engine_override or ""
        self._prompt("model engine (empty: the default)", current, self._set_model_engine)

    def _set_model_engine(self, raw: str) -> None:
        self.engine_override = raw.strip()
        self._edit()
        self._say("ok", f"model engine: {self.engine_override or 'default'}; Start uses it and R saves it")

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
            result = self.api.register_model(name, cfg, self.engine_override)
        except ApiError as e:
            message = "; ".join(e.errors)
            self._post(lambda: self._say("err", message))
            return

        def done():
            self.model_sel = name
            entries = result.get("models") if isinstance(result, dict) else result
            stored = next((m for m in (entries or []) if isinstance(m, dict) and m.get("name") == name), {})
            self.engine_override = str(stored["engine_bin"]) if stored.get("engine_bin") else None
            self._capture_defaults(cfg)
            self._write_memory(name)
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
                self.engine_override = None
                self.reg_defaults = {}
            self._say("ok", f"forgot {name}")
        self._post(done)

    # --- the context and the parallel requests ---------------------------------------------
    def _step_context(self, delta: int) -> None:
        """Step the context through the ladder of sizes the docs and the run scripts name: Right takes
        the next one above, Left the next one below, and a value off the ladder steps to the boundary
        it stands at."""
        cur = _int_or_none(self.values.get("max-context", ""))
        if delta > 0:
            nxt = next((v for v in CONTEXT_LADDER if cur is None or v > cur), None)
        else:
            below = [v for v in CONTEXT_LADDER if cur is not None and v < cur]
            nxt = below[-1] if below else None
        if nxt is None:
            return
        self.values["max-context"] = str(nxt)
        self._edit()

    def _prompt_context(self) -> None:
        self._prompt("context in tokens (empty: the model's own)",
                     self.values.get("max-context", "").strip(), self._set_context)

    def _set_context(self, text: str) -> None:
        text = text.strip()
        if text:
            n = _int_or_none(text)
            if n is None or n < 1:
                return self._say("err", "the context is a whole number of tokens, 1 or more")
        self.values["max-context"] = text
        self._edit()

    def _step_parallel(self, delta: int) -> None:
        """Step the parallel requests by one, within Basalt's own 1..64. An empty field stands for the
        model's most; stepping it materialises the conservative 1, which is what every run script on
        this PC starts with."""
        cur = _int_or_none(self.values.get("max-running", "")) or 1
        if delta > 0:
            if cur >= PARALLEL_MAX:
                return
            nxt = cur + 1
        else:
            if cur <= 1:
                return
            nxt = cur - 1
        self.values["max-running"] = str(nxt)
        self._edit()

    def _prompt_parallel(self) -> None:
        self._prompt(f"parallel requests, 1..{PARALLEL_MAX} (empty: the model's most)",
                     self.values.get("max-running", "").strip(), self._set_parallel)

    def _set_parallel(self, text: str) -> None:
        text = text.strip()
        if text:
            n = _int_or_none(text)
            if n is None or not 1 <= n <= PARALLEL_MAX:
                return self._say("err", f"the parallel requests are a whole number 1..{PARALLEL_MAX}")
        self.values["max-running"] = text
        self._edit()

    # --- prompts and confirmations ----------------------------------------------------
    def _prompt(self, title: str, initial: str, on_done) -> None:
        self.input_mode = {"title": title, "text": initial, "pos": len(initial), "on_done": on_done}

    def _confirm(self, text: str, on_yes) -> None:
        self.overlay = {"kind": "confirm", "text": text, "on_yes": on_yes}

    def _picker(self, title: str, items: list, on_pick, allow_delete: bool = False) -> None:
        self.overlay = {"kind": "picker", "title": title, "items": list(items), "cursor": 0,
                        "on_pick": on_pick, "allow_delete": allow_delete}

    def overlay_items(self) -> list:
        ov = self.overlay or {}
        return ov.get("items", [])

    # --- profiles ---------------------------------------------------------------------
    def _pick_profile(self) -> None:
        # an answer the panel did not shape as a named profile is left out of the list rather than
        # ending the terminal: a picker offers what it can name
        items = [(PROFILE_NEW, "")]
        items += [(str(p["name"]), str(p["name"])) for p in self.profiles
                  if isinstance(p, dict) and str(p.get("name") or "")]
        self._picker("profiles", items, self._load_profile_choice, allow_delete=True)

    def _load_profile_choice(self, i: int) -> None:
        items = self.overlay_items()
        payload = items[i][1] if 0 <= i < len(items) else ""
        self.overlay = None
        name = str(payload or "")
        self._cancel_profile_load()
        generation = self._profile_generation
        self._profile_request = name
        if not name:
            self.profile_sel = ""
            self.name_entry = ""
            self.saved_json = None
            self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
            self._say("ok", "new settings (not saved)")
            return
        self._spawn(lambda: self._load_profile_work(name, generation))

    def _load_profile_work(self, name: str, generation: int) -> None:
        try:
            cfg = self.api.load_profile(name)
        except ApiError as e:
            message = str(e)
            self._post(lambda: self._profile_load_error(name, generation, message))
            return
        self._post(lambda: self._profile_loaded(name, cfg, generation))

    def _profile_load_error(self, name: str, generation: int, message: str) -> None:
        if generation == self._profile_generation and self._profile_request == name:
            self._say("err", message)

    def _profile_loaded(self, name: str, cfg, generation: int | None = None) -> None:
        if generation is not None and (generation != self._profile_generation
                                       or self._profile_request != name):
            return
        if not isinstance(cfg, dict):
            # the panel answered with something that is not a config: say so rather than hand it to the form
            return self._say("err", f"profile {name} did not answer with a config")
        self.profile_sel = name
        self.name_entry = name
        self._apply_config(cfg)
        self.saved_json = self._canonical(cfg)
        self._edit()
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
        self._edit()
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
            return self._say("err", "no model file: Enter on the Model row picks a registered one or "
                                    "points at a file")
        self.busy = True
        name = self.model_sel or self.profile_sel or self.values.get("alias", "").strip()
        self._spawn(lambda: self._start_work(cfg, name))

    def _start_work(self, cfg, name: str) -> None:
        try:
            r = self.api.start(cfg, name, self.engine_override)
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
        The main page's rows are its five; the settings page lists every field but the main page's three,
        with the group titles between them and the imported file's kept keys last."""
        page = page or self.page
        if page == "main" and self.expert_full:
            return []
        if page == "main":
            return [("row", name) for name in MAIN_ROWS]
        if page == "logs":
            return []
        rows: list = []
        for group, title in SETTINGS_GROUPS.items():
            rows.append(("header", title))
            for f in self.fields:
                if f["group"] == group and f["key"] not in MAIN_FIELDS:
                    rows.append(("field", f))
        rows.append(("header", "Kept from the imported file"))
        rows.append(("kept", None))
        return rows

    def _focus_rows(self) -> list:
        """The focusable rows of the current page (headers and the kept block are not focus stops)."""
        return [r for r in self.page_rows() if r[0] in ("row", "field")]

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
        self.expert_full = False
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
            if self.page == "main" and self.expert_full:
                self.expert_full = False
                self.scroll["main"] = 0
                return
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
        if sym == "shift-tab":
            return self._show_page(PAGES[(PAGES.index(self.page) - 1) % len(PAGES)])
        if sym in "123":
            return self._show_page(PAGES[int(sym) - 1])
        # the server's two actions answer from any page: they are what the screen is for
        if sym == "s":
            return self._start()
        if sym == "x":
            return self._stop_server()
        if sym == "w":
            return self._show_endpoint()
        if sym in ("pgup", "pgdn"):
            # a page at a time when the focus moves -- and inside a picker, its list: the way to a model
            # on a terminal whose arrows do not arrive
            delta = -10 if sym == "pgup" else 10
            if self.page == "logs":
                self._log_pause()
                self.log_scroll = max(0, self.log_scroll + delta * max(1, self._content_h))
            elif self.page == "main" and self.expert_full:
                self.scroll["main"] = max(0, self.scroll["main"] + delta * max(1, self._content_h // 2))
            else:
                self._move_focus(delta)
            return
        if self.page == "main":
            return self._main_key(sym)
        if self.page == "settings":
            return self._settings_key(sym)
        return self._logs_key(sym)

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

    def _main_key(self, sym: str) -> None:
        """The main page: Up/Down move between the rows, Enter acts on the focused one, and Left/Right
        change what the row holds -- the model flips through the registry, the context and the parallel
        requests step, and the server's two buttons only act.  e opens the map full-screen."""
        if self.expert_full:
            if sym == "e":
                self.expert_full = False
                self.scroll["main"] = 0
            elif sym in ("up", "down"):
                self.scroll["main"] = max(0, self.scroll["main"] + (-1 if sym == "up" else 1))
            return
        if sym == "e":
            self.expert_full = True
            self.scroll["main"] = 0
            return
        if sym in ("up", "down"):
            return self._move_focus(-1 if sym == "up" else 1)
        rows = self._focus_rows()
        if not rows:
            return
        row = rows[min(self.focus[self.page], len(rows) - 1)][1]
        if sym == "enter":
            if row == "model":
                return self._pick_model()
            if row == "context":
                return self._prompt_context()
            if row == "parallel":
                return self._prompt_parallel()
            if row == "start":
                return self._start()
            return self._stop_server()
        if sym in ("left", "right"):
            delta = 1 if sym == "right" else -1
            if row == "model":
                return self._cycle_model(delta)
            if row == "context":
                return self._step_context(delta)
            if row == "parallel":
                return self._step_parallel(delta)

    def _settings_key(self, sym: str) -> None:
        if sym in ("p", "S", "d", "M", "R", "F", "D", "E", "e", "i", "o", "m"):
            return {"p": self._pick_profile, "S": self._save, "d": self._delete_profile,
                    "M": self._pick_model, "R": self._register, "F": self._forget_model,
                    "D": self._detect_folder, "E": self._choose_default_engine,
                    "e": self._choose_model_engine, "i": self._import, "o": self._export,
                    "m": self._move_port}[sym]()
        if sym in ("up", "down"):
            return self._move_focus(-1 if sym == "up" else 1)
        if sym not in ("enter", "left", "right"):
            return
        f = self._focused_field()
        if f is None:
            return
        if sym == "enter":
            if f["type"] in ("select", "tri"):
                values, labels = self._option_values(f)
                self._picker(f["label"], list(zip(labels, values)),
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
        end, as the window does: the form never loses a value it was given. A field that offers no choices
        at all -- a port, a temperature -- has nothing to cycle and answers with none, rather than raising
        on a key that is perfectly ordinary to press."""
        options = f.get("options") or ()
        values, extra = forms.combo_extras(options, self.values.get(f["key"], ""))
        labels = {v: t for v, t in options}
        return values, [labels.get(v, f"{v} (kept from the file)") for v in values]

    def _set_field(self, f: dict, value: str) -> None:
        self.values[f["key"]] = str(value)
        self._edit()
        if f["key"] == "model":
            self.model_sel = ""
            self.engine_override = None
            self.reg_defaults = {}
            self._schedule_info()

    def _log_pause(self) -> None:
        """The reading backwards the user asked for: following rests, and the moment of the last scroll
        key is kept so the log can follow again when the scrolling stops."""
        self.follow = False
        self._log_scroll_at = time.time()

    def _logs_key(self, sym: str) -> None:
        if sym in ("up", "down"):
            self._log_pause()
            if sym == "up":
                self.log_scroll = max(0, self.log_scroll - 1)
            else:
                limit = max(0, len(self.log_lines) - 1)
                self.log_scroll = min(self.log_scroll + 1, limit)
        elif sym == "f":
            self.follow = not self.follow
            if self.follow:
                self.log_scroll = max(0, len(self.log_lines))
                self._log_scroll_at = 0.0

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
            elif sym == "up" and items:
                ov["cursor"] = max(0, ov["cursor"] - 1)
            elif sym == "down" and items:
                ov["cursor"] = max(0, min(len(items) - 1, ov["cursor"] + 1))
            elif sym == "enter" and items:
                ov["on_pick"](ov["cursor"])
            elif sym == "pgdn" and items:
                ov["cursor"] = min(len(items) - 1, ov["cursor"] + 10)
            elif sym == "pgup" and items:
                ov["cursor"] = max(0, ov["cursor"] - 10)
            elif sym == "d" and ov.get("allow_delete") and items:
                name = str(items[ov["cursor"]][1] or "") if 0 <= ov["cursor"] < len(items) else ""
                if name:
                    self._confirm(f"Delete the profile {name}? (y/n)",
                                  lambda: self._spawn(lambda: self._delete_profile_work(name)))
            return

    # --- the frame: what the terminal shows, as lines of (text, style) segments -------------
    #
    # Basalt's page in a terminal: the header's brand and its state pill, the page navigation under it,
    # the page's own content, and the line of keys at the bottom. Every colour is a token of
    # serve/web/app.css and every mark a glyph the usual monospace fonts carry; the layout spends the
    # screen the way the page does -- the important thing first, related things together, and no box
    # inside another box.

    GUT = 2                              # the screen's gutter, as --gut is the page's
    FIELD_COLS = 116                     # from this width the settings' fields stand two across
    LABEL_MIN, LABEL_MAX = 14, 28        # the label column's bounds on the settings page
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
        # the banners take the rows the page and the keys leave them, and the page keeps PAGE_MIN of them:
        # a message longer than the screen can spare says how much of it is out of sight, and Esc gives the
        # page its rows back rather than costing the keys their place
        banners = self._banner_lines(w, max(1, h - len(head) - len(bottom) - self.PAGE_MIN))
        self._content_h = max(1, h - len(head) - len(banners) - len(bottom))
        # one layout: the page scrolls under its own focus while it is laid out, so there is no second
        # pass to make and nothing here depends on the render before it
        content = self._content_lines(w, self._content_h)
        # the content is cut to the room it was given and padded to it, so the footer never moves: a page
        # longer than the screen has its rows out of sight with a marker saying so, and a short one leaves
        # its air above the keys. Esc clears a banner and gives the page its rows back.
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
            # must not be: the row ends where the screen ends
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
        screen too narrow for all of them keeps them on a further row rather than dropping a page."""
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
        if more > 0:
            # Reserve the tail while folding, not by cutting the last visible row afterwards. Otherwise
            # the row says how many whole rows are hidden but silently loses characters from the row shown.
            # The omitted count grows as the tail gets wider, so this reaches a stable fold in a few steps.
            omitted = more
            for _ in range(32):
                tail = f"{MARKS['sep']} {omitted} more"
                narrow = max(1, room - _cells(tail) - 1)
                folded = self._words(text, narrow) or [""]
                new_omitted = max(0, len(folded) - max(1, take))
                if new_omitted == omitted:
                    break
                omitted = new_omitted
            body = folded[:max(1, take)]
            omitted = max(0, len(folded) - len(body))
            tail = f"{MARKS['sep']} {omitted} more" if omitted else ""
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

    # --- the bottom: the open edit, and the keys -------------------------------------------
    def _bottom_lines(self, w: int) -> list:
        """What sits under the content: the open edit when there is one, then the footer -- its hairline
        and the line of keys the screen answers to."""
        bottom: list = []
        if self.input_mode is not None:
            bottom += self._input_lines(w)
        bottom.append([(MARKS["rule"] * max(0, w), "rule")])
        bottom.append(self._hint_line(w))
        return bottom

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
        if self.page == "main" and self.expert_full:
            keys = [("e compact", 5), ("Esc Main", 5), ("s start", 4), ("x stop", 4), ("? help", 4)]
        else:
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
        if self.page == "main":
            return self._main_content(w, h)
        if self.page == "logs":
            return self._logs_content(w, h)
        return self._settings_content(w, h)

    def _page_head(self, w: int, title: str, sub: str) -> list:
        """A page's heading and its own words beside it, as the page's .page-head does."""
        return self._row(w, [(" " * self.GUT, "text"), (title, "title"), ("   ", "text"), (sub, "dim")])

    def _section(self, w: int, title: str, note: str = "", micro: bool = False) -> list:
        """A card's heading, in the two the page uses: the card's own -- sentence case, the page's ink --
        and the micro-label over a group of rows, uppercased and dim. Its note sits at the right edge."""
        text = str(title).upper() if micro else str(title)
        style = "head" if micro else "card"
        return self._row(w, [(" " * self.GUT, "text"), (text, style)],
                         [(note, "dim")] if note else None)

    def _blank(self) -> list:
        return []

    def _speed_lines(self, w: int) -> list:
        """The browser's two headline speeds, in the full-screen header's existing row."""
        figures = _speed_figures(self.server_metrics if isinstance(self.server_metrics, dict) else {})
        decode = "-" if figures["decode"] is None else f"{figures['decode']:,.1f} tok/s"
        prefill = "-" if figures["prefill"] is None else f"{figures['prefill']:,.0f} tok/s"
        decode_note = f" ({figures['decode_note']})" if figures["decode_note"] else ""
        prefill_note = f" ({figures['prefill_note']})" if figures["prefill_note"] else ""
        plain = f"Full screen · Decode {decode}{decode_note} · Prefill {prefill}{prefill_note}"
        segments = [(" " * self.GUT, "text"), ("Full screen · ", "head"), ("Decode ", "dim"),
                    (decode, "accent" if figures["decode_live"] else "text"), (decode_note, "dim"),
                    (" · Prefill ", "dim"), (prefill, "accent" if figures["prefill_live"] else "text"),
                    (prefill_note, "dim")]
        if self._wide(segments) <= w:
            return [self._row(w, segments)]
        return self._wrapped(w, plain, "dim", 3)

    def _expert_content(self, w: int, max_rows: int = 6, honeycomb: bool = False) -> list:
        """The web console's expert/weight map, reduced to terminal cells.

        The server already samples the map and decays its recent-lookup counts. We only choose a
        terminal-sized even sample; no activity is invented when the engine has not reported one.
        """
        metrics = self.server_metrics
        if not isinstance(metrics, dict):
            if self.state.get("state") == "ready":
                return [self._section(w, "Experts"),
                        self._row(w, self._indented("waiting for server metrics", "dim", 1))]
            return []
        eng = metrics.get("engine") if isinstance(metrics.get("engine"), dict) else {}
        requests = metrics.get("requests") if isinstance(metrics.get("requests"), list) else []
        request = requests[0] if requests and isinstance(requests[0], dict) else {}
        host_weight = _finite_number(eng.get("host_weight_bytes"))
        # The browser treats the numeric field's presence as dense, including zero: a dense
        # model can keep every weight on the GPU and report host_weight_bytes=0.
        dense = host_weight is not None
        raw_map = metrics.get("experts_map")
        has_map = (not dense and isinstance(raw_map, dict) and isinstance(raw_map.get("tier"), list)
                   and bool(raw_map["tier"]))
        spill = eng.get("spill") if isinstance(eng.get("spill"), dict) else {}
        spill_bytes = max(0.0, _finite_number(spill.get("bytes")) or 0.0)
        expert_slots = _finite_number(eng.get("expert_slots"))
        expert_total = _finite_number(eng.get("expert_total"))
        resident = (not spill and expert_slots is not None and expert_total is not None
                    and expert_total > 0 and expert_slots >= expert_total)
        hit = 1.0 if resident else _unit_share(request.get("hit_rate"))
        peer = _unit_share(request.get("pcie_share")) or 0.0
        ssd_share = (_unit_share(request.get("ssd_share")) or 0.0) if spill else 0.0
        # Two terminal cells per expert in the compact view.  The full-screen prototype uses
        # three (letter, intensity, gap) and offsets alternate rows by one terminal column.
        # A terminal cannot draw the browser's SVG hexagons, but it can keep a bounded grid.
        max_rows = max(1, int(max_rows))
        cell_width = 3 if honeycomb else 2
        stagger = 1 if honeycomb else 0
        max_cols = EXPERT_HONEYCOMB_MAX_COLS if honeycomb else EXPERT_MAX_COLS
        available_cols = min(max_cols, max(2, (w - 2 * (self.GUT + 3) - stagger) // cell_width))
        cols = available_cols

        if dense:
            title = "Weights"
            gpu = _finite_number(eng.get("gpu_weight_bytes"))
            ram = sum(max(0.0, _finite_number(eng.get(key)) or 0.0)
                      for key in ("host_weight_bytes", "host_embedding_bytes", "host_vision_bytes"))
            tier_ids, shares = [0, 2, 3], [gpu or 0.0, ram, spill_bytes]
            headline = f"{gpu / 1024 ** 3:.1f} GiB VRAM" if gpu is not None else "Weights"
            details = []
            if ram > 0:
                details.append(f"{ram / 1024 ** 3:.1f} GiB RAM")
            if spill_bytes > 0:
                details.append(f"{spill_bytes / 1024 ** 3:.1f} GiB SSD")
            if not details:
                details.append("all weights on the GPU")
            fallback_note = "Each cell is an equal share of the weights' bytes"
        else:
            title = "Experts"
            if hit is None and not has_map:
                return [self._section(w, title),
                        self._row(w, self._indented("no expert lookup data yet", "dim", 1))]
            cpu = max(0.0, (1.0 - (hit or 0.0)) * (1.0 - peer) - ssd_share) if hit is not None else 0.0
            tier_ids = [0, 1, 2]
            shares = [(hit or 0.0) * (1.0 - peer), peer, cpu]
            if spill:
                tier_ids.append(3)
                shares.append(ssd_share)
            vram_share = (hit or 0.0) * (1.0 - peer)
            headline = f"{vram_share * 100:.1f}% VRAM" if hit is not None else title
            details = []
            if hit is not None and not honeycomb:
                details.extend([f"Over PCIe {peer * 100:.1f}%", f"CPU {cpu * 100:.1f}%"])
            if honeycomb and expert_slots is not None and expert_total is not None and expert_total > 0:
                details.append(f"{int(expert_slots):,} of {int(expert_total):,} experts held in VRAM slots")
            if spill:
                spill_text = f"SSD {ssd_share * 100:.1f}%"
                spill_experts = _finite_number(spill.get("experts"))
                if spill_experts is not None:
                    spill_text += f" · {int(spill_experts):,} experts on SSD"
                if spill_bytes > 0:
                    spill_text += f" · {spill_bytes / 1024 ** 3:.1f} GiB"
                details.append(spill_text)
            fallback_note = "Each cell is an equal share of the last request's lookups"

        if has_map:
            raw_tiers = raw_map["tier"]
            total_number = _finite_number(raw_map.get("total"))
            total = int(total_number) if total_number is not None and total_number > 0 else len(raw_tiers)
            tiers = []
            for value in raw_tiers:
                number = _finite_number(value)
                tier = int(number) if number is not None else 2
                tiers.append(tier if 0 <= tier <= 3 else 2)
            raw_recent = raw_map.get("recent")
            recent = ([max(0.0, _finite_number(value) or 0.0) for value in raw_recent]
                      if isinstance(raw_recent, list) and len(raw_recent) == len(tiers) else [None] * len(tiers))
            raw_routed = raw_map.get("routed")
            routed = ([max(0.0, _finite_number(value) or 0.0) for value in raw_routed]
                      if isinstance(raw_routed, list) and len(raw_routed) == len(tiers) else [0.0] * len(tiers))
            if honeycomb:
                cols, _rows, count = _honeycomb_grid(len(tiers), available_cols, max_rows)
            else:
                cols = min(cols, len(tiers))
                natural_rows = max(1, (len(tiers) + cols - 1) // cols)
                rows = min(max_rows, natural_rows)
                count = min(len(tiers), cols * rows)
            indices = _expert_sample_indices(len(tiers), count)
            cells = [(tiers[i], recent[i], routed[i]) for i in indices]
            note = f"{len(tiers):,} of {total:,} experts sampled"
            if count < len(tiers):
                note += f" · showing {count:,}"
        else:
            if honeycomb:
                target = min(640, available_cols * max_rows)
                cols, _rows, count = _honeycomb_grid(target, available_cols, max_rows)
            else:
                count = min(640, cols * max_rows)
            split = _expert_split(tier_ids, shares, count)
            if all(tier is None for tier in split):
                return [self._section(w, title), self._row(w, self._indented("no location data yet", "dim", 1))]
            cells = [(tier, None, 0.0) for tier in split if tier is not None]
            note = f"{fallback_note} (1/{count})"

        map_width = cols * cell_width + stagger
        map_left = max(self.GUT + 3, (w - map_width) // 2)
        lines = [self._section(w, title, headline)]
        if details:
            lines.extend(self._wrapped(w, " · ".join(details), "dim", 3))
        legend = "V VRAM · P peer · R RAM · S SSD"
        if not dense and honeycomb and hit is not None:
            legend = (f"V VRAM {vram_share * 100:.1f}% · Over PCIe {peer * 100:.1f}% · "
                      f"CPU {cpu * 100:.1f}%")
            if spill:
                legend += f" · SSD {ssd_share * 100:.1f}%"
        elif has_map and not honeycomb:
            legend += " · bright: recent · ! RAM/SSD read"
        lines.extend(self._wrapped(w, legend, "dim", 3))
        for row, start in enumerate(range(0, len(cells), cols)):
            segments = []
            row_cells = cells[start:start + cols]
            for column, (tier, recent_value, routed_value) in enumerate(row_cells):
                letter = EXPERT_LETTERS[tier]
                miss = tier >= 2 and routed_value > 0
                level = _expert_intensity(recent_value) if has_map else 3
                style = f"expert-{EXPERT_STYLES[tier]}" + ("-recent" if level >= 2 else "")
                # The letter always retains the tier even when the activity marker changes style.
                # A miss is an accent '!', not a loss of the expert's location colour.
                segments.append((letter, style))
                if miss:
                    segments.append(("!", "expert-miss"))
                else:
                    marker = MARKS[f"expert{level}"] if has_map else MARKS["full"]
                    segments.append((marker, style))
                if honeycomb and column + 1 < len(row_cells):
                    segments.append((" ", "text"))
            row_left = map_left + (row % 2 if honeycomb else 0)
            lines.append(self._row(w, [(" " * row_left, "text")] + segments))
        if honeycomb and has_map:
            lines.extend(self._wrapped(w, "Bright: recent · ! from RAM/SSD", "dim", map_left))
        lines.extend(self._wrapped(w, note, "dim", 3))
        return lines

    # --- the main page: the three decisions and the server ---------------------------------
    def _main_content(self, w: int, h: int) -> list:
        """The main page: the model, the context and the parallel requests -- each one a labelled row whose
        value carries what Left/Right and Enter act on -- then the expert map, the server's Start and Stop,
        the note and the state. The focus bar stands beside the focused row's label."""
        built: list = []
        self._line_of, self._line_of_page = {}, self.page
        if self.expert_full:
            # The full view spends the content area on the map, not on the three form rows.  It has
            # its own scrolling because Up/Down and PgUp/PgDn still belong to the map in this mode.
            expert = self._expert_content(w, max_rows=max(1, h - 6), honeycomb=True)
            if not expert:
                expert = [self._section(w, "Experts"),
                          self._row(w, self._indented("server metrics are not available while stopped", "dim", 1))]
            built = self._speed_lines(w)
            built.extend(expert)
            return self._window(w, h, built)
        v = self.values
        info = self.model_info or {}
        running = self.state.get("state", "stopped") in RUNNING_STATES
        sep = f" {MARKS['sep']} "

        def label_row(stop: int, label: str, keys: str) -> list:
            self._line_of[stop] = len(built)
            focused = self._focused(stop)
            left = [(" " * self.GUT, "text"),
                    (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                    (label, "accent" if focused else "head")]
            return self._row(w, left, [(keys, "dim")] if keys else None)

        def value_row(segs: list) -> list:
            return self._row(w, [(" " * (self.GUT + 3), "text")] + segs)

        # --- the model: the registered name, the path under it, and what the pack carries
        built.append(label_row(0, "MODEL", f"{MARKS['left']}/{MARKS['right']} flip{sep}Enter lists"))
        model = v.get("model", "").strip()
        name = self.model_sel or (forms.basename(model) if model else "")
        if name:
            built.append(value_row([(name, "title")]))
        else:
            built.append(value_row([("no model file yet", "dim")]))
        if model:
            built.append(value_row([(f"{MARKS['dash']} ", "dim"),
                                    (_cut(model, max(10, w - self.GUT - 7)), "dim")]))
        if info.get("error"):
            built.append(value_row([(str(info["error"]), "err")]))
        else:
            chips: list = []
            if info.get("arch"):
                chips.append(str(info["arch"]))
            size = info.get("size")
            if isinstance(size, (int, float)) and size > 0:
                chips.append(f"{size / 1024 ** 3:.1f} GiB")
            kv = v.get("kv", "").strip()
            if kv:
                chips.append(f"{kv} KV")
            vis = v.get("vision", "").strip()
            if vis and vis.lower() != "off":
                chips.append(f"vision {vis}")
            elif (info.get("vision") or {}).get("projector"):
                chips.append("vision projector")
            if chips:
                built.append(value_row([(sep.join(chips), "dim")]))
        built.append(self._blank())

        # --- the context: what it is, and the model's own default beside it when it differs
        built.append(label_row(1, "CONTEXT", f"{MARKS['left']}/{MARKS['right']} steps{sep}Enter types"))
        ctx = v.get("max-context", "").strip()
        if ctx:
            segs = [(f"{_num(ctx)} tokens", "text")]
            reg = self.reg_defaults.get("max-context", "")
            if reg and reg != ctx:
                segs.append((f"{sep}the model's own: {reg}", "dim"))
            built.append(value_row(segs))
        else:
            built.append(value_row([("the model's own default", "dim")]))
        built.append(self._blank())

        # --- the parallel requests: how many at once, and the model's own default likewise
        built.append(label_row(2, "PARALLEL REQUESTS",
                               f"{MARKS['left']}/{MARKS['right']} steps{sep}Enter types"))
        par = v.get("max-running", "").strip()
        if par:
            n = _int_or_none(par)
            words = "request" if n == 1 else "requests"
            segs = [(f"{_num(par)} {words} at a time", "text")]
            regp = self.reg_defaults.get("max-running", "")
            if regp and regp != par:
                segs.append((f"{sep}the model's own: {regp}", "dim"))
            built.append(value_row(segs))
        else:
            built.append(value_row([("the model's most", "dim")]))
        built.append(self._blank())

        # --- the managed server's expert/weight map, when it has metrics to show
        # Keep the map headings, note and blank, Start and Stop, and the state row in reserve.  The
        # decisions above may already include a path or chips, so use their actual height rather
        # than assuming an empty form; a tall screen still keeps a compact preview.
        map_reserve = 8
        expert = self._expert_content(w, max_rows=max(1, min(16, h - len(built) - map_reserve)))
        if expert:
            built.extend(expert)
            built.append(self._blank())

        # --- the server's two actions: the one that can act wears its own colour
        self._line_of[3] = len(built)
        built.append(self._button_row(w, 3, "Start", "s", "ember" if not running else "button-off"))
        self._line_of[4] = len(built)
        built.append(self._button_row(w, 4, "Stop", "x", "danger" if running else "button-off"))

        note = self.notes()
        if note:
            built.append(value_row([(f"{MARKS['warn']} {note}", "strip-note")]))
        state = self.state.get("state", "stopped")
        mark = STATE_PILL.get(state, ("pill", "ring"))[1]
        words = self.state_line()
        if self.state.get("endpoint"):
            words += f"{sep}{str(self.state['endpoint']).rstrip('/')}v1"
        built.append(value_row([(f"{MARKS[mark]} {words}", STATE_STYLE.get(state, "dim"))]))
        return self._window(w, h, built)

    def _button_row(self, w: int, stop: int, label: str, key: str, style: str) -> list:
        """One of the server's two actions as a focusable row: its word in its own colour, and the key
        that acts on it from any page."""
        focused = self._focused(stop)
        left = [(" " * self.GUT, "text"), (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                (f" {label} ", style)]
        return self._row(w, left, [(f" {key} ", "dim")])

    # --- the settings page: every other setting, the registry, the profiles -------------------
    def _settings_content(self, w: int, h: int) -> list:
        """The settings page: the fields the main page does not carry, in their groups -- the label in the
        label column, the value beside it, Basalt's placeholder standing where the value is Basalt's own
        default -- then what an imported file keeps beyond them, then the registry and the profiles with
        the keys that act on them. Two fields across from FIELD_COLS, as the page's .ctl-grid puts them;
        the focused field's hint sits under it. A page longer than the screen scrolls, and keeps the
        focused row in sight."""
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
        # beyond them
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
        self._hint_stop = None
        stop = 0
        for block in blocks:
            if block.get("title") is not None:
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
                # a wide field takes a row of its own; the rest go two across
                take = 1 if (cols == 1 or page_fields[i].get("wide")) else min(2, len(page_fields) - i)
                chosen = [(stop + i + j, page_fields[i + j]) for j in range(take)]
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
        built.append(self._blank())
        built.append(self._section(w, "Registered models & profiles"))
        default_engine = self.default_engine or str(self.state.get("default_engine_bin") or "")
        built.append(self._row(w, self._indented(
            f"default engine: {default_engine or 'built-in'}", "dim", 1)))
        built.append(self._row(w, self._indented(
            f"model engine: {self.engine_override or 'default'}", "dim", 1)))
        built.append(self._row(w, self._indented(
            " D detect folder   E default engine   e model engine", "dim", 1)))
        names = self._registered_names()
        if names:
            for name in names:
                chosen = name == self.model_sel
                mark = MARKS["bar"] if chosen else " "
                segs = [(" " * self.GUT, "text"), (mark, "focus" if chosen else "text"), (" ", "text"),
                        (name, "sel::text" if chosen else "text")]
                built.append(self._row(w, segs, fill=self.GUT + 2 + _cells(name) + self.FILL_ROOM
                                       if chosen else 0))
        else:
            built.append(self._row(w, self._indented("none registered: D detects a folder, or R stores the "
                                                     "current settings under a name", "dim", 1)))
        profile_names = [str(p["name"]) for p in self.profiles
                         if isinstance(p, dict) and str(p.get("name") or "")]
        built.append(self._row(w, self._indented(
            ("profiles: " + f" {MARKS['sep']} ".join(profile_names)) if profile_names
            else "no profiles saved", "dim", 1)))
        built.append(self._row(w, self._indented(
            f" {(' ' + MARKS['sep'] + ' ').join(('M pick', 'R register', 'F forget', 'D detect', 'E/e engines',
                                               'p profile', 'S save', 'd delete', 'i import', 'o export'))} ",
            "dim", 1)))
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
        """Words folded to `room` cells without dropping an overlong word's ending.

        Whitespace still separates ordinary words. A word wider than the row is split at character
        boundaries, so a URL, path, or log token gains rows just like a sentence does.
        """
        room = max(1, room)
        lines: list = []
        line = ""
        for word in str(text).split():
            if _cells(word) > room:
                if line:
                    lines.append(line)
                    line = ""
                chunks: list[str] = []
                chunk = ""
                used = 0
                for ch in word:
                    want = _cell_of(ch)
                    if chunk and used + want > room:
                        chunks.append(chunk)
                        chunk, used = "", 0
                    # A one-cell row cannot contain a wide character whole. Keep it as its own chunk rather
                    # than looping forever; the normal layout's minimum room is much wider than this.
                    chunk += ch
                    used += want
                if chunk:
                    chunks.append(chunk)
                lines.extend(chunks[:-1])
                line = chunks[-1] if chunks else ""
            elif line and _cells(line) + 1 + _cells(word) > room:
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
            for keys, what in HELP:
                # the key column is fixed and the words fold under it, so a narrow screen reads every
                # key's own words instead of running out of its box
                left = [("  ", "text"), (f"{keys:<12}", "accent"), (" ", "text")]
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
            question = self._folded(box_w - 2, str(ov["text"]), 0)
            keys = self._fold_keys(box_w - 2, 2, [("y  yes", "accent"), ("n / Esc  no", "dim")])
            # Keep the answer keys in the box. A long question gets a "more" row, rather than pushing
            # the keys out through the generic body trimmer on a short screen.
            rows = max(1, max(3, h - 4) - 2)
            question_room = max(1, rows - len(keys) - 2)
            if len(question) > question_room:
                remaining = len(question) - question_room + 1
                question = question[:max(0, question_room - 1)]
                question.append(f"{MARKS['down']} {remaining} more")
            body = [[(line, "text")] for line in question]
            body.append([("", "text")])
            body += keys
            self._box(lines, w, h, body, box_w)
            return
        # the picker: the page's own dropdown, its rows and the keys that act on them
        items = ov["items"]
        inner = min(w - 6, 64)
        key_items = [("Enter picks", "accent")]
        if ov.get("allow_delete"):
            key_items.append(("d deletes", "dim"))
        key_items.append(("Esc cancels", "dim"))
        keys = self._fold_keys(inner, 2, key_items)
        # the keys are what the picker is for, so they take their rows first and the list takes what is
        # left; on a short screen the count of what is out of sight is what gives up its row
        budget = h - 6                            # the box's two edges, and the margin it keeps above
        fixed = 3 + len(keys)                     # the title, the gap under it, the gap above the keys
        room = max(1, budget - fixed - 1)
        cursor = min(max(0, ov.get("cursor", 0)), max(0, len(items) - 1))
        ov["cursor"] = cursor
        start = max(0, min(cursor - room + 1, len(items) - room)) if len(items) > room else 0
        shown = items[start:start + room]
        body = [[("  ", "text"), (str(ov["title"]), "head")], [("", "text")]]
        for offset, item in enumerate(shown):
            i = start + offset
            label = str(item[0]) if isinstance(item, tuple) else str(item)
            focused = i == cursor
            segs = [(" ", "text"), (MARKS["bar"] if focused else " ", "focus" if focused else "text"),
                    (" ", "text"), (_cut(label, inner - 5), "sel::text" if focused else "text")]
            body.append(self._row(inner, segs, fill=inner - 1))
        end = start + len(shown)
        if (start or end < len(items)) and budget - fixed - len(shown) >= 1:
            notes = []
            if start:
                notes.append(f"{MARKS['up']} {start} above")
            if end < len(items):
                notes.append(f"{MARKS['down']} {len(items) - end} more")
            body.append([("  ", "text"), (f" {MARKS['sep']} ".join(notes), "dim")])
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


# The final byte of a cursor key's sequence: what a terminal sends after the ESC [ or ESC O and any
# parameters it carries. Terminals that name the modifiers or run a key protocol send the arrow with
# parameters between -- ESC [ 1;1B, ESC [ 1;5B, ESC [ 27;2;5B -- so the screen reads the sequence by
# its grammar -- parameters and intermediates until the final byte -- and not by three fixed bytes.
ARROW_FINALS = {ord("A"): "up", ord("B"): "down", ord("C"): "right", ord("D"): "left",
                ord("H"): "home", ord("F"): "end"}
CSI_MAX_BYTES = 16                           # no cursor sequence is longer; a stream that is is not one

# How long a moment ahead means: a terminal that sends its escape sequences whole has them in the
# buffer together, but a client that writes a sequence a byte at a time -- or a link that splits it --
# leaves the bytes of one key a few milliseconds apart, and a window too tight for those reads a lone
# Esc into an arrow and loses the arrow. A hundred milliseconds is generous for a sequence a finger
# pressed at one instant, and costs a lone Esc nothing the hand can feel.
READ_AHEAD_MS = 100


def _push_back(scr, key: int) -> None:
    """One key back to the screen's input: a window has no ungetch of its own and the module's needs the
    screen initscr made, so a test stands a recorder in through the window's own attribute."""
    import curses
    ungetch = getattr(scr, "ungetch", None)
    (ungetch or curses.ungetch)(key)


def _decode(scr, key: int) -> str | None:
    """One getch() value as the model's key name, or None for a key the screen has no use for.

    Three kinds of value arrive, and the ranges tell them apart: a lone Esc (27) may head an arrow the
    screen's terminfo did not decode, so it is read a moment ahead; a UTF-8 start byte (0xC0..0xFF) is
    assembled from the bytes that follow; everything else is a key curses names itself -- and the cursor
    keys are numbered above every byte (258 and up), so they must never be mistaken for the start of a
    character, however the terminal sent them."""
    if key == 27:
        return _peek_arrow(scr)
    if 0xC0 <= key <= 0xFF:
        return _character(scr, key)
    return _symbol(key)


def _peek_arrow(scr) -> str | None:
    """An Esc the screen's terminfo did not decode: the bytes that follow are read a moment ahead, and a
    cursor key in either of its two forms is returned -- by its grammar, so a sequence that carries
    parameters (ESC [ 1;1B and its kin) is read as the arrow it is. Anything that is not a cursor key
    goes back to the screen as its own keys, byte for byte in order, and the Esc stands: a cancel must
    never eat what was typed after it."""
    import curses
    scr.timeout(READ_AHEAD_MS)
    taken: list = []
    sym: str | None = None
    try:
        second = scr.getch()
        if second != -1:
            taken.append(second)
            if second == 91:                        # ESC [ : parameters and intermediates, then a final
                while len(taken) < CSI_MAX_BYTES:
                    byte = scr.getch()
                    if byte == -1:
                        break
                    taken.append(byte)
                    if 0x20 <= byte < 0x40:         # a parameter (0x30..0x3F) or an intermediate (0x20..0x2F)
                        continue
                    sym = ARROW_FINALS.get(byte)    # the final byte: 0x40..0x7E
                    break
            elif second == 79:                      # ESC O : SS3, one final byte
                byte = scr.getch()
                if byte != -1:
                    taken.append(byte)
                    sym = ARROW_FINALS.get(byte)
    finally:
        if sym is None:
            for byte in reversed(taken):            # not a cursor key: every byte goes back as its own
                _push_back(scr, byte)
        scr.timeout(200)
    return sym if sym is not None else "esc"


def _character(scr, first: int) -> str | None:
    """A byte curses had no name for: the start of a UTF-8 character the screen did not assemble into one.
    getch() hands back bytes, so a model path or an alias in another script arrives as two to four of
    them; the bytes that follow complete the character -- a terminal sends them together -- and the
    character is what the form takes. A sequence cut short by a key of its own puts that key back, so
    nothing typed is ever eaten."""
    tail = 3 if first >= 0xF0 else 2 if first >= 0xE0 else 1
    taken: list = []

    def restore() -> None:
        # ungetch is a stack: restore the bytes in their original order, including a key that interrupted
        # the sequence and any continuation bytes already consumed.
        for byte in reversed(taken):
            _push_back(scr, byte)

    scr.timeout(READ_AHEAD_MS)
    try:
        for _ in range(tail):
            byte = scr.getch()
            if not 0x80 <= byte < 0xC0:                 # -1 on a timeout, or a key of its own
                if byte >= 0:
                    taken.append(byte)
                restore()
                return None
            taken.append(byte)
    finally:
        scr.timeout(200)
    try:
        return bytes([first, *taken]).decode("utf-8")
    except UnicodeDecodeError:
        restore()                                       # not a character after all: back to the screen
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
            chunk = _cut(text, room)
            if chunk:
                try:
                    scr.addstr(y, x, chunk, attrs.get(style, 0))
                except curses.error:
                    pass
                x += _cells(chunk)
            elif text:
                # Do not draw a later segment over the cell where an unrenderable wide character belongs.
                break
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
        sym = _decode(scr, key)
        if sym is None:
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
    threading.Thread(target=tui._metrics_loop, daemon=True, name="tui-metrics").start()
    try:
        curses.wrapper(_loop, tui)
    except KeyboardInterrupt:
        pass
    finally:
        tui.shutdown()
    return 0
