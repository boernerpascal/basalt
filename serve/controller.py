"""The local control panel: a page on this PC only that configures a model pack, saves it as a profile and starts
and stops `basalt serve`.

    bin/basalt controller [--python PY] [--port 8080] [--data-dir DIR] [--engine-bin BIN] [--open]
    python -m serve.controller [--port 8080] ...

The panel never runs a shell command, never uploads a model and never touches a process it did not start: it reads
the config file the user names, resolves relative paths the way Basalt does, validates the result with Basalt's own
parser, and starts `bin/basalt serve --config FILE` as a child process. The managed server stops with the
controller (a graceful stop first; serve/engine/lifeline.py ends it from the kernel's side however the controller
ends). It listens on a loopback address only, answers no cross-origin page, and holds no API key: a config with an
api-key is refused by Basalt's own parser, and an authenticated server is started outside the panel.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import io
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if sys.version_info < (3, 12):
    print("[controller] error: Python 3.12 or newer is required", file=sys.stderr)
    raise SystemExit(2)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT  # noqa: E402
from serve.config import CONFIG_PATHS, build_parser, load_config_file, parse_settings  # noqa: E402
from serve.engine import lifeline  # noqa: E402
from serve.engine.modelfile import sampling_defaults  # noqa: E402
from serve.engine.vision import check_gpu  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.paths import data_dir_of  # noqa: E402,F401  (also the window's rule for finding a panel of this PC)
from serve.security import (LOOPBACK_NAMES, host_allowed, host_name, host_names_for, loopback_peer, peer_of,  # noqa: E402
                            url_host)
from serve.util.logbuf import LogBuffer  # noqa: E402
from model_file import ModelFile  # noqa: E402

DEFAULT_PORT = 8080                  # the panel's own port; the server the panel starts takes its port from the config
STOP_GRACE_S = 60.0                  # a graceful stop of the managed server; past it the process is ended
HEALTH_EVERY_S = 1.0                 # how often the panel asks the managed server's /health
IDLE_S = float(os.environ.get("BASALT_CTL_IDLE_S", "120"))   # a daemon panel this quiet, with no server, ends
BODY_MAX = 64 << 10                  # the largest request body the panel reads (Basalt's control routes use the same)
IMPORT_MAX = 1 << 20                 # the largest config file an import or a profile read accepts
WINDOWS = os.name == "nt"
PROFILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
STATES = ("stopped", "starting", "loading", "ready", "stopping", "failed")

# The form's fields, as the web page and the native window both read them: the config key (as Basalt writes it),
# the section it lives in, the section of the page, and the control. `ph` is the placeholder, which says the
# default Basalt or the pack keeps when the field is left empty; never a value. An empty field is an omitted
# option, so Basalt keeps its own defaults.
FIELD_DEFS: list[dict] = [
    {"key": "model", "where": "entry", "type": "text", "group": "model", "wide": True, "label": "Model file (.basalt)",
     "ph": "/path/to/pack.basalt", "hint": "A local path. The panel reads the pack in place; it never uploads or copies it."},
    {"key": "alias", "where": "entry", "type": "text", "group": "model", "label": "Alias",
     "hint": "The model name the API reports. Empty: the name stored in the model file."},
    {"key": "gpu", "where": "entry", "type": "text", "group": "model", "label": "GPU", "ph": "0",
     "hint": "Cards as nvidia-smi numbers them: 0, a list like 0,1 (the first is the main card), or all."},
    {"key": "gpu-mode", "where": "entry", "type": "select", "group": "model", "label": "GPU mode",
     "options": [["", "default"], ["peer", "peer"], ["split", "split"], ["tensor", "tensor"], ["pool", "pool"]],
     "hint": "What two or more cards do together. Required when gpu names two or more; an error with one."},
    {"key": "gpu-share", "where": "entry", "type": "text", "group": "model", "label": "GPU shares", "ph": "by the mode",
     "hint": "Relative shares, one positive number per card. Empty: by the mode."},
    {"key": "max-context", "where": "engine", "type": "int", "group": "model", "label": "Max context", "unit": "tokens",
     "ph": "8192", "hint": "The longest context; every slot reaches it. The KV cache grows with it."},
    {"key": "max-running", "where": "entry", "type": "int", "group": "model", "label": "Max running requests",
     "ph": "the model's most", "hint": "1..64. The rest wait in arrival order. A model of one slot refuses it."},
    {"key": "kv", "where": "engine", "type": "select", "group": "model", "label": "KV format",
     "options": [["", "default (the model's)"], ["fp16", "fp16"], ["fp8", "fp8"], ["int8", "int8"], ["nvfp4", "nvfp4"],
                 ["q4_0", "q4_0"], ["k8v4", "k8v4"], ["k8v5", "k8v5"]],
     "hint": "Each model takes its own values; Basalt refuses the others at start, and the panel shows that error."},
    {"key": "vision", "where": "entry", "type": "select", "group": "model", "label": "Vision",
     "options": [["", "default (off)"], ["off", "off"], ["dynamic", "dynamic"], ["cpu", "cpu"]],
     "hint": "off (the default), dynamic, cpu or a GPU number. Needs a model file with a vision projector."},
    {"key": "temperature", "where": "entry", "type": "float", "group": "sample", "label": "Temperature",
     "hint": "0 is greedy; higher is more random. Empty: the model file's, else the engine's."},
    {"key": "top-p", "where": "entry", "type": "float", "group": "sample", "label": "Top-p",
     "hint": "Nucleus cutoff, 0 < value <= 1 (1 = off)."},
    {"key": "top-k", "where": "entry", "type": "int", "group": "sample", "label": "Top-k",
     "hint": "Keep the K likeliest tokens (0 or -1 = off: every token)."},
    {"key": "min-p", "where": "entry", "type": "float", "group": "sample", "label": "Min-p",
     "hint": "Drop tokens less likely than this times the likeliest, 0..1 (0 = off)."},
    {"key": "presence-penalty", "where": "entry", "type": "float", "group": "sample", "label": "Presence penalty",
     "hint": "Flat penalty on a token seen in the window (0 = off)."},
    {"key": "frequency-penalty", "where": "entry", "type": "float", "group": "sample", "label": "Frequency penalty",
     "hint": "Penalty growing with how often a token was seen (0 = off)."},
    {"key": "repetition-penalty", "where": "entry", "type": "float", "group": "sample", "label": "Repetition penalty",
     "hint": "Multiplicative penalty on seen tokens, > 0 (1 = off)."},
    {"key": "penalty-last-n", "where": "entry", "type": "int", "group": "sample", "label": "Penalty window",
     "unit": "tokens", "ph": "64", "hint": "How far back the penalties look, 0..4096."},
    {"key": "reasoning-effort", "where": "entry", "type": "select", "group": "sample", "label": "Reasoning effort",
     "options": [["", "default (the template's)"], ["none", "none"], ["low", "low"], ["medium", "medium"],
                 ["high", "high"], ["xhigh", "xhigh"], ["max", "max"]],
     "hint": "The default for requests that name no effort. Unset, the model's template decides."},
    {"key": "reasoning-budget-tokens", "where": "entry", "type": "int", "group": "sample", "label": "Reasoning budget",
     "unit": "tokens", "ph": "0", "hint": "The default thinking budget for requests that name none (0 = none)."},
    {"key": "thinking-loop-tokens", "where": "entry", "type": "int", "group": "sample", "label": "Thinking-loop limit",
     "unit": "tokens", "ph": "256", "hint": "End the thinking when one token repeats this many times in a row (0 = never)."},
    {"key": "host", "where": "server", "type": "text", "group": "server", "label": "Host", "ph": "127.0.0.1",
     "hint": "The server's listen address: 127.0.0.1 is this PC only."},
    {"key": "port", "where": "server", "type": "int", "group": "server", "label": "Port", "ph": "8080",
     "hint": "The server's TCP port. The panel's own port is separate."},
    {"key": "vram-reserve-mib", "where": "engine", "type": "int", "group": "mem", "label": "VRAM reserve", "unit": "MiB",
     "ph": "700", "hint": "VRAM kept free on the main card. The floor is 256 on Windows and WSL2, 128 on Linux; models differ."},
    {"key": "ram-reserve-mib", "where": "engine", "type": "int", "group": "mem", "label": "RAM reserve", "unit": "MiB",
     "ph": "2048", "hint": "RAM left free for the rest of the system. 0 turns the guard off."},
    {"key": "resident-experts", "where": "engine", "type": "tri", "group": "mem", "label": "Resident experts",
     "options": [["", "default"], ["true", "on"], ["false", "off"]],
     "hint": "Keep experts the GPU does not hold in page-locked RAM. The models that take it: those with a resident tier."},
    {"key": "resident-budget-gib", "where": "engine", "type": "float", "group": "mem", "label": "Resident budget",
     "unit": "GiB", "hint": "At most this many GiB of experts in RAM. Empty: automatic."},
    {"key": "conversation-cache-mib", "where": "engine", "type": "int", "group": "mem", "label": "Conversation cache",
     "unit": "MiB", "ph": "0", "hint": "RAM budget for parked conversations (0 = off)."},
    {"key": "conversation-cache-slots", "where": "engine", "type": "int", "group": "mem", "label": "Cache conversations",
     "ph": "4", "hint": "Most parked conversations."},
    {"key": "conversation-cache-min-free-mib", "where": "engine", "type": "int", "group": "mem", "label": "Cache min free",
     "unit": "MiB", "ph": "2560", "hint": "Physical RAM kept free when parking."},
    {"key": "conversation-cache-min-tokens", "where": "engine", "type": "int", "group": "mem",
     "label": "Cache min tokens", "ph": "0", "hint": "Park only conversations of at least this many tokens."},
    {"key": "conversation-cache-disk-mib", "where": "engine", "type": "int", "group": "mem", "label": "Disk cache",
     "unit": "MiB", "ph": "0", "hint": "Disk budget for parked conversations (0 = off)."},
    {"key": "spec", "where": "engine", "type": "int", "group": "draft", "label": "Spec", "unit": "tokens",
     "hint": "Verify drafting windows of at most N tokens; 0 or 1 turns it off. The default is the model's."},
    {"key": "prefill", "where": "engine", "type": "text", "group": "draft", "label": "Prefill", "ph": "auto",
     "hint": "Prompt chunk size: auto, auto:N or a token count. A model without the flag skips it."},
    {"key": "prompt-cache", "where": "engine", "type": "int", "group": "draft", "label": "Prompt cache", "ph": "6",
     "hint": "Conversation checkpoints a conversation keeps (0 = off)."},
    {"key": "checkpoint-pool-mib", "where": "engine", "type": "int", "group": "draft", "label": "Checkpoint pool",
     "unit": "MiB", "ph": "4096", "hint": "Page-locked RAM the checkpoints of every slot share."},
]


def _gpu_numbers() -> list[int]:
    """The GPU numbers a vision sidecar can use, or [] when nvidia-smi is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    numbers = []
    for line in out.stdout.splitlines():
        try:
            number = int(line.strip())
        except ValueError:
            continue
        if number >= 0 and number not in numbers:
            numbers.append(number)
    return numbers


def form_fields() -> list[dict]:
    """The form definitions, with the currently visible GPUs offered as vision choices.

    GPU numbers remain valid imported values even when nvidia-smi cannot see them: the clients append
    such a value to the select instead of discarding it.
    """
    fields = [dict(f) for f in FIELD_DEFS]
    numbers = _gpu_numbers()
    if numbers:
        vision = next(f for f in fields if f["key"] == "vision")
        vision["options"] = [*vision["options"], *[[str(n), f"GPU {n}"] for n in numbers]]
    return fields


def say(text: str) -> None:
    try:
        print(f"[controller] {text}", flush=True)
    except (OSError, ValueError):
        # a GUI window that started this panel closed its read end of stdout and lived on: the panel is its
        # daemon now, nobody reads stdout, and a broken pipe must not end it
        try:
            sys.stdout.close()
        except Exception:                                   # noqa: BLE001 - nothing useful left to do
            pass
        sys.stdout = open(os.devnull, "w")


def open_browser(host: str, port: int) -> None:
    """Open the controller in the browser once it listens; the port is the one the panel actually listens on."""
    import webbrowser
    webbrowser.open(f"http://{url_host(host)}:{port}/")


def panel_addr_path(data_dir: Path) -> Path:
    """The file the panel leaves its listening address in, so a later window of this PC finds a daemon panel
    that moved away from the port it asked for instead of starting a second one beside it."""
    return data_dir / "panel.json"


def write_panel_addr(data_dir: Path, host: str, port: int) -> None:
    """Record where this panel listens. Best effort: a data dir that cannot be written loses the discovery
    and nothing else."""
    try:
        panel_addr_path(data_dir).write_text(json.dumps({"host": host, "port": port, "pid": os.getpid()}) + "\n",
                                             encoding="utf-8")
    except OSError:
        pass


def clear_panel_addr(data_dir: Path) -> None:
    """Remove the address file when this process wrote it; a file a later panel wrote is left alone."""
    path = panel_addr_path(data_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and data.get("pid") == os.getpid():
        try:
            path.unlink()
        except OSError:
            pass


def engine_bin_of(arg: str | None) -> str:
    """The Basalt executable the panel starts: --engine-bin, else bin/basalt beside serve/ (with Windows' suffix)."""
    if arg:
        return str(Path(arg).expanduser())
    return str(ROOT / "bin" / ("basalt.exe" if WINDOWS else "basalt"))


def engine_bin_remember_path(data_dir: Path) -> Path:
    """The file the engine choice survives in: --engine-bin outlives the daemon it was given to, so a later start
    -- with or without the flag -- runs the same Basalt again."""
    return data_dir / "engine-bin.json"


def remember_engine_bin(data_dir: Path, engine_bin: str) -> None:
    """Record the chosen engine binary. Best effort: a data dir that cannot be written loses the memory and
    nothing else."""
    try:
        engine_bin_remember_path(data_dir).write_text(json.dumps({"engine_bin": engine_bin}) + "\n",
                                                      encoding="utf-8")
    except OSError:
        pass


def remembered_engine_bin(data_dir: Path) -> str | None:
    """The engine binary a past --engine-bin chose, or None when nothing was remembered or the file is
    unreadable."""
    try:
        data = json.loads(engine_bin_remember_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    v = data.get("engine_bin") if isinstance(data, dict) else None
    return v if isinstance(v, str) and v.strip() else None


def resolve_engine_bin(arg: str | None, data_dir: Path) -> str:
    """The Basalt executable the panel starts: --engine-bin, else the one a past start chose, else bin/basalt
    beside serve/ (with Windows' suffix)."""
    if arg:
        return engine_bin_of(arg)
    return remembered_engine_bin(data_dir) or engine_bin_of(None)


def profile_path(data_dir: Path, name) -> Path:
    """The profile file of `name` under `data_dir`; ValueError for a name that is not a plain file name."""
    if not isinstance(name, str) or not PROFILE_NAME.fullmatch(name) or name.split(".")[0].upper() in RESERVED_NAMES:
        raise ValueError(f"{name!r} is not a profile name: 1..64 letters, digits, dots, dashes or underscores, "
                         "starting with a letter or digit")
    return data_dir / "profiles" / f"{name}.json"


def _config_port(asked) -> int | None:
    """The config's server port as an int (Basalt's own 8080 when the config omits it), or None when the value is not
    one this panel can check. Basalt's own parser refuses an out-of-range port first; this is only a safety net."""
    if asked is None or asked == "":
        return 8080
    if isinstance(asked, bool):
        return None
    if isinstance(asked, int):
        port = asked
    elif isinstance(asked, str) and asked.strip().isdigit():
        port = int(asked.strip())
    else:
        return None
    if not 1 <= port <= 65535:
        return None
    return port


def resolve_form_paths(cfg, base: Path | None = None) -> list[str]:
    """The form's config made portable: relative model/tokenizer/image-dir paths made absolute against the panel's
    cwd (the same rule the panel's own file checks use), so the run config written under runs/ and the saved
    profile resolve exactly the way Basalt resolves them. Absolute paths are untouched."""
    if not isinstance(cfg, dict):
        return []
    return resolve_paths(cfg, base or Path.cwd())


def resolve_paths(cfg: dict, base: Path) -> list[str]:
    """The config's path entries (model, tokenizer, image-dir) made absolute against `base`, Basalt's own rule for a
    config file's directory; the notes say what changed. A path is left as written when it is already absolute."""
    notes = []
    models = cfg.get("models")
    sections: list[tuple[str, dict]] = [("server", cfg.get("server") or {})]
    if isinstance(models, list):
        sections += [(f"models[{i}]", e) for i, e in enumerate(models) if isinstance(e, dict)]
    for where, section in sections:
        if not isinstance(section, dict):
            continue
        for key in list(section):
            name = str(key).strip().lower().replace("_", "-").removeprefix("--")
            if name not in CONFIG_PATHS:
                continue
            value = section[key]
            items = value if isinstance(value, list) else [value]
            out = []
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    out.append(item)
                    continue
                expanded = os.path.expanduser(item)
                if os.path.isabs(expanded):
                    out.append(expanded)
                    continue
                real = str((base / expanded))
                out.append(real)
                notes.append(f"{where}.{key}: {item} -> {real} (relative paths are resolved against {base})")
            section[key] = out if isinstance(value, list) else out[0]
    return notes


def read_json_file(path: str | Path, limit: int = IMPORT_MAX) -> dict:
    """A JSON object from `path`; ValueError with an actionable message for a missing, large, unreadable or
    non-object file."""
    p = Path(path).expanduser()
    try:
        size = p.stat().st_size
    except OSError as e:
        raise ValueError(f"cannot read {p}: {e.strerror or e}") from None
    if size > limit:
        raise ValueError(f"{p} is {size} bytes; a config file is small (the limit is {limit})")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as e:
        raise ValueError(f"cannot read {p}: {e}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{p}: not valid JSON: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: expected a JSON object like {{\"version\": 2, \"server\": {{...}}, \"models\": [...]}}")
    return raw


def write_json_file(path: Path, obj: dict, *, overwrite: bool = False) -> None:
    """`obj` as UTF-8 JSON to `path`, its parents made; FileExistsError unless `overwrite`. The write goes to a
    temporary sibling and replaces `path`, so a kill mid-write leaves the old file or none, never a torn one."""
    if path.exists() and not overwrite:
        raise FileExistsError(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmpname = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmpname, path)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmpname)


_parser = None


def config_parser():
    global _parser
    if _parser is None:
        _parser = build_parser()
    return _parser


def validate_config(cfg, runs_dir: Path) -> list[str]:
    """Basalt's own checks on a config the panel would write and start, as messages: the parser's (read_config, then
    load_config_file and the parse the server runs over each entry, so every option value, range and block rule
    Basalt applies), the GPU rules the server checks at start, and the model files' presence. Empty when the config
    can start."""
    if not isinstance(cfg, dict):
        return ["send the config as a JSON object"]
    errors: list[str] = []
    check = runs_dir / f".check-{os.getpid()}-{threading.get_ident()}.json"
    try:
        write_json_file(check, cfg, overwrite=True)
        ap = config_parser()
        parsed = load_config_file(str(check), ap)
        spoken = io.StringIO()
        try:
            with contextlib.redirect_stderr(spoken):
                for entry in parsed.models:
                    parse_settings(ap, [], parsed.server_argv, entry.argv, [*entry.shared_words, *entry.own_words])
        except SystemExit as e:                           # argparse answered on stderr in Basalt's own words
            lines = [x for x in spoken.getvalue().splitlines() if "error: " in x]
            errors.append(lines[-1].split("error: ", 1)[1] if lines else f"Basalt refused the config (exit {e.code})")
    except ValueError as e:
        errors.append(str(e))
    except OSError as e:
        errors.append(f"cannot check the config: {e}")
    finally:
        check.unlink(missing_ok=True)
    if not errors:
        entries = cfg.get("models") or []
        entry = entries[0] if entries and isinstance(entries[0], dict) else {}
        try:
            check_gpu(entry.get("gpu"), entry.get("gpu-mode"), entry.get("gpu-share"))
        except ValueError as e:
            errors.append(str(e))
        # the server reads no model file under --mock-engine with a config; the panel does not refuse one either
        mock = bool((cfg.get("server") or {}).get("mock-engine")) if isinstance(cfg.get("server"), dict) else False
        for i, e in enumerate(entries if isinstance(entries, list) else []):
            if mock:
                break
            model = e.get("model") if isinstance(e, dict) else None
            if not isinstance(model, str) or not model:
                continue
            where = f"models[{i}]"
            if os.path.isdir(model):
                errors.append(f"{where}: {model} is a directory, not a model file")
            elif not os.path.exists(model):
                errors.append(f"{where}: file not found: {model}")
            else:
                try:
                    with open(model, "rb"):
                        pass
                except OSError as e:
                    errors.append(f"{where}: can't read {model}: {e.strerror or e}")
    return errors


def port_free(host: str, port) -> bool:
    """Whether (host, port) can be bound now. A port that answers is someone else's: the panel never touches it."""
    try:
        number = int(port)
    except (TypeError, ValueError):
        return False
    if not 1 <= number <= 65535:
        return False
    family = socket.AF_INET6 if ":" in str(host) else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            s.bind((host or "", number))
        return True
    except OSError:
        return False


def bind_panel(host: str, port: int, make_server, span: int = 100):
    """(server, the port it listens on, the warning): the panel's socket on `port`, or on the next free port above
    it when `port` is taken. A taken port is not a reason to stay closed -- the page is where the conflict gets
    named -- so the move happens and the warning says what took the port and what to do about it."""
    for cand in range(port, port + span):
        try:
            httpd = make_server((host, cand))
        except OSError:
            continue
        warning = "" if cand == port else (
            f"port {port} is already in use -- another program holds it, quite possibly a Basalt server that is "
            f"running; the panel listens on {cand} instead. End that program to use {port}, or choose a different "
            f"port for the panel with its header control.")
        return httpd, cand, warning
    raise OSError(errno.EADDRINUSE, "no free port above it", (host, port))


def model_info(path_str) -> dict:
    """What the panel's form needs from a model file, read from its header alone: name, architecture, whether it has a
    vision projector and which vision modes its model family takes, and its sampling defaults. Errors are the
    message; nothing outside the named file is read."""
    out: dict = {"path": str(path_str), "exists": False, "is_dir": False, "error": None}
    try:
        p = Path(str(path_str)).expanduser()
        out["exists"] = p.exists()
        out["is_dir"] = p.is_dir()
        if out["is_dir"]:
            out["error"] = f"{p} is a directory, not a model file"
            return out
        if not out["exists"]:
            out["error"] = f"file not found: {p}"
            return out
        out["size"] = p.stat().st_size
        mf = ModelFile(str(p))
        meta = json.loads(mf.read("meta"))
        if not isinstance(meta, dict):
            raise ValueError("the meta section is not a JSON object")
        gguf = meta.get("gguf_kv")
        if gguf is None:
            gguf = {}
        if not isinstance(gguf, dict):
            raise ValueError("the meta section's gguf_kv is not a JSON object")
        arch = gguf.get("general.architecture")
        try:
            dialect = dialect_for(arch)
        except ValueError:
            # an architecture newer than this tree's server: a registered model's own engine runs it, so the file
            # is fine, and only what the panel would say of its vision is unknown (None: no warning either way)
            dialect = None
        out.update(name=meta.get("name") or None, arch=arch,
                   vision=None if dialect is None else {"projector": "vision/mmproj" in mf.sections,
                                                        "engine_only": dialect.in_engine_vision},
                   sampling=sampling_defaults(meta))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError, struct.error) as e:
        out["error"] = str(e) or f"cannot read {path_str}: {type(e).__name__}"
    return out


class ManagedServer:
    """The `basalt serve` process the panel started: its state, its bounded log and the stop sequence. Only this
    class's own child is ever signalled; a process that merely holds the server's port is left alone."""

    def __init__(self, logs: LogBuffer, engine_bin: str):
        self.logs = logs
        self.engine_bin = engine_bin
        self.run_engine_bin = ""               # the engine the last start ran (a registered model's own, or the panel's)
        self.lock = threading.RLock()          # start() holds it across busy(), which takes it too
        self.proc: subprocess.Popen | None = None
        self.state = "stopped"
        self.exit_code: int | None = None
        self.error = ""
        self.cfg: dict | None = None          # the config the running server was started with
        self.name = ""
        self.host = "127.0.0.1"
        self.port = 0
        self.load: dict = {}
        self.started_at = 0.0
        self._loaded_seen = False
        self._stop_requested = False
        self._stopping = False

    # --- state -------------------------------------------------------------------
    def snapshot(self) -> dict:
        with self.lock:
            proc, state = self.proc, self.state
            alive = proc is not None and proc.poll() is None
            return {"state": state, "pid": proc.pid if alive else None, "name": self.name,
                    "host": self.host, "port": self.port, "exit_code": self.exit_code, "error": self.error,
                    "load": dict(self.load), "started_at": self.started_at, "running_config": self.cfg,
                    "run_engine_bin": self.run_engine_bin}

    def busy(self) -> bool:
        with self.lock:
            return self.state in ("starting", "loading", "ready", "stopping")

    # --- start -------------------------------------------------------------------
    def start(self, cfg: dict, name: str, run_path: Path, *, spawn_argv=None, engine_bin: str | None = None) -> None:
        """Validate nothing here (the controller did); write the run config and spawn it with `engine_bin` (default:
        the panel's engine). OSError names what is missing. `spawn_argv` replaces the command (the tests stand a fake
        server in for `basalt serve`)."""
        with self.lock:
            if self.busy():
                raise RuntimeError(f"the server is {self.state}")
            write_json_file(run_path, cfg, overwrite=True)
            server = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
            self.host = str(server.get("host") or "127.0.0.1")
            asked = server.get("port")
            self.port = _config_port(asked)
            if self.port is None:
                raise ValueError(f"the server's port is not a whole number 1..65535: {asked!r}")
            self.cfg, self.name = cfg, name
            self.state, self.error, self.exit_code = "starting", "", None
            self.load, self._loaded_seen, self._stop_requested, self._stopping = {}, False, False, False
            self.started_at = time.time()
            self.run_engine_bin = engine_bin or self.engine_bin
            argv = serve_argv(self.run_engine_bin, run_path, spawn_argv)
            scoped = spawn_argv is None and bool(scope_prefix())
            # a scoped child is systemd-run: on the panel's death it must get TERM, which it forwards to the
            # scope, so the server ends the clean way instead of being left running in its scope
            try:
                self.proc = _popen_piped(argv, death=signal.SIGTERM if scoped else None)
            except OSError as e:
                # the spawn failed: nothing runs, and the state must not stay "starting" -- that would make
                # the panel busy forever, refuse a stop and a second start alike
                self.proc = None
                self.state, self.error = "failed", f"cannot start the server: {e}"
                raise
        threading.Thread(target=self._pump, daemon=True, name="server-output").start()
        threading.Thread(target=self._monitor, daemon=True, name="server-monitor").start()

    def _pump(self) -> None:
        """The child's output into the bounded log; it never blocks the child and never echoes to the panel's own
        stdout (a full pipe there would stall this reader and, with it, the child)."""
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        stream = proc.stdout
        try:
            for raw in iter(stream.readline, b""):
                self.logs.add("server", raw.decode("utf-8", "replace"))
        except (OSError, ValueError):
            pass

    def _probe(self, host: str, port: int) -> dict | None:
        url = f"http://{url_host(host)}:{port}/health"
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:               # the server answers, still starting up
            try:
                return json.loads(e.read().decode("utf-8", "replace"))
            except (OSError, ValueError):
                return {"status": "starting"}
        except (OSError, ValueError):
            return None

    def metrics(self) -> dict | None:
        """The running server's UI metrics, or None while it is not ready to answer them."""
        with self.lock:
            proc = self.proc
            if self.state != "ready" or proc is None or proc.poll() is not None or not self.port:
                return None
            host, port = self.host, self.port
        url = f"http://{url_host(host)}:{port}/metrics"
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                data = json.loads(response.read().decode("utf-8", "replace"))
        except (OSError, ValueError, urllib.error.HTTPError):
            return None
        return data if isinstance(data, dict) else None

    def _monitor(self) -> None:
        """The process's real state, from the process and its /health: starting until the page answers, loading
        while the first weights load, ready once; a child that ends on its own failed, one the panel stopped did
        not. A monitor whose process a later start has replaced goes quiet."""
        proc = self.proc
        while proc is not None:
            rc = proc.poll()
            if rc is not None:
                with self.lock:
                    if self.proc is not proc:
                        return
                    if self._stop_requested:
                        self.state = "stopped"
                    else:
                        self.state = "failed"
                        self.error = f"the server ended on its own (exit status {rc})"
                    self.exit_code = rc
                return
            with self.lock:
                if self.proc is not proc:
                    return
                host, port = self.host, self.port
            data = self._probe(host, port)
            if data is not None:
                with self.lock:
                    if self.proc is not proc:
                        return
                    if data.get("status") == "starting":
                        self.state = "starting"
                    elif self._loaded_seen or data.get("loaded"):
                        self._loaded_seen = True
                        self.state = "ready"
                    else:
                        self.state = "loading"
                        self.load = {"percent": data.get("percent"), "model": data.get("model")}
            time.sleep(HEALTH_EVERY_S)

    # --- stop --------------------------------------------------------------------
    def _signal_stop(self, grace: float) -> None:
        """End the child: its own graceful path first (SIGTERM, or a console Ctrl+C where that exists), then the
        process ended. The engine dies with the server either way (serve/engine/lifeline.py)."""
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if os.name == "nt":
                try:
                    proc.send_signal(signal.CTRL_C_EVENT)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                    return
                except subprocess.TimeoutExpired:
                    pass
                proc.terminate()
            else:
                proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=grace)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
                proc.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                pass

    def stop(self) -> str:
        """Ask the running server to stop, in the background: "stopping" at once, the state follows in _monitor.
        RuntimeError when nothing runs or a stop is already under way."""
        with self.lock:
            if self.proc is None or (self.state in ("stopped", "failed") and self.proc.poll() is not None):
                raise RuntimeError("the server is not running")
            if self._stopping or self._stop_requested:
                raise RuntimeError("the server is stopping")
            self._stopping = True
            self._stop_requested = True
            self.state = "stopping"
        threading.Thread(target=self._stop_worker, daemon=True, name="server-stop").start()
        return "stopping"

    def _stop_worker(self) -> None:
        try:
            self._signal_stop(STOP_GRACE_S)
        finally:
            with self.lock:
                self._stopping = False
                if self.proc is not None and self.proc.poll() is None:
                    self.state = "failed"
                    self.error = "the server did not end"
                else:
                    if self.proc is not None:
                        self.exit_code = self.proc.poll()
                    if self.state == "stopping":
                        self.state = "stopped"

    def stop_sync(self, grace: float = STOP_GRACE_S) -> None:
        """The controller's own exit: the same stop, waited for."""
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                return
            self._stop_requested = True
            self.state = "stopping"
        self._signal_stop(grace)
        with self.lock:
            if self.state == "stopping":
                self.state = "stopped"


def _popen_piped(argv: list[str], death: int | None = None) -> subprocess.Popen:
    """lifeline.popen with the child's output on pipes: the panel shows it, the terminal does not have to."""
    return lifeline.popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, death_signal=death)


def scope_prefix() -> list[str]:
    """The managed server's own systemd user scope on Linux: systemd-oomd then kills the server under memory
    pressure instead of whatever desktop the panel lives in. Empty elsewhere -- no such scope to be had."""
    if sys.platform != "linux" or not os.environ.get("XDG_RUNTIME_DIR") or shutil.which("systemd-run") is None:
        return []
    _reset_failed_scope(f"basalt-managed-{os.getpid()}.scope")
    return ["systemd-run", "--user", "--scope", "--quiet", f"--unit=basalt-managed-{os.getpid()}"]


def _reset_failed_scope(unit: str) -> None:
    """A scope that ended in failure -- an oom-kill, a crash -- stays loaded in systemd under its name, and a
    transient unit whose name is already loaded refuses every later start with it. The panel's scope carries its
    own pid, so one failed server would block every start this panel makes after it; the unit is reset before
    its name is used again. Best effort: a unit systemd does not know is not an error."""
    try:
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass


def stale_scope_units(units: str, mine: int) -> list[str]:
    """The basalt-managed scopes to stop: those a controller process that is already gone left behind. A scope
    whose owner still lives is that panel's running server and is never touched."""
    out = []
    if sys.platform != "linux":
        return out
    for line in units.splitlines():
        parts = line.split()
        unit = parts[0] if parts else ""
        stem = unit.removesuffix(".scope")
        if not stem.startswith("basalt-managed-"):
            continue
        owner = stem[len("basalt-managed-"):]
        if owner.isdigit() and int(owner) != mine and not os.path.exists(f"/proc/{owner}"):
            out.append(unit)
    return out


def sweep_stale_scopes() -> None:
    """A scope dies with the controller that started it (its systemd-run child); a controller killed outright
    can leave one behind, so stop the scopes of controllers that are already gone. Best effort."""
    try:
        out = subprocess.run(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend",
                              "basalt-managed-*.scope"], capture_output=True, text=True, timeout=5)
        for unit in stale_scope_units(out.stdout, os.getpid()):
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


def serve_argv(engine_bin: str, run_path: Path, spawn_argv: list[str] | None) -> list[str]:
    """The command the managed server runs: the tests' stand-in replaces it outright, the real one gets the
    panel's scope when this platform has one."""
    argv = spawn_argv or [engine_bin, "serve", "--config", str(run_path)]
    argv = [str(run_path) if a == "{config}" else a for a in argv]
    if spawn_argv is None:
        argv = scope_prefix() + argv
    return argv


class Controller:
    """What the page talks to: the profiles under the data dir, the managed server and its log."""

    def __init__(self, host: str, port: int, data_dir: Path, engine_bin: str, daemon: bool = False):
        self.host, self.port = host, port
        self.data_dir = data_dir
        self.engine_bin = engine_bin
        self.daemon = daemon
        self._last_poll = time.time()
        (data_dir / "profiles").mkdir(parents=True, exist_ok=True)
        (data_dir / "runs").mkdir(parents=True, exist_ok=True)
        self.logs = LogBuffer()
        self.managed = ManagedServer(self.logs, engine_bin)
        self.host_names = host_names_for(host)
        self.httpd: Server | None = None
        self.handler = make_handler(self)
        self.port_warning = ""
        self._stop = threading.Event()
        self._swap = threading.Lock()
        self._http_thread: threading.Thread | None = None

    # --- the panel's own listening socket -----------------------------------------
    def serve(self) -> str:
        """Listen and serve until shutdown(); the loop thread survives a port move. A taken port moves the panel
        to the next free one instead of keeping it closed, and the warning says so; returns it, empty when the
        panel got the port it asked for."""
        sweep_stale_scopes()
        self.seed_models()
        self.httpd, self.port, self.port_warning = bind_panel(self.host, self.port,
                                                              lambda addr: Server(addr, self.handler))
        write_panel_addr(self.data_dir, self.host, self.port)
        self._http_thread = threading.Thread(target=self._serve_loop, daemon=True, name="panel-http")
        self._http_thread.start()
        if self.daemon:
            threading.Thread(target=self._idle_watch, daemon=True, name="panel-idle").start()
        return self.port_warning

    def _idle(self) -> bool:
        """A daemon panel ends when it has no server to manage and nothing has asked for the state for a while.
        A server that ended on its own (failed) is no server to manage either."""
        return self.managed.state in ("stopped", "failed") and time.time() - self._last_poll > IDLE_S

    def _idle_watch(self):
        while not self._stop.wait(5.0):
            if self._idle():
                self.shutdown()
                return

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            httpd = self.httpd
            if httpd is None:
                return
            httpd.serve_forever(poll_interval=0.2)      # returns on shutdown(), a move or the stop

    def wait(self) -> None:
        while not self._stop.wait(0.2):
            pass

    def rebind_port(self, port: int) -> bool:
        """Move the panel's own socket to `port` (the page then reopens there): False when it is taken or the
        panel is stopping. The move happens before the answer goes out, so a "moved" is a move that happened;
        the old listening socket closes once the new one listens, and the connection answering keeps working."""
        if self._stop.is_set() or not port_free(self.host, port):
            return False
        with self._swap:
            if self._stop.is_set():
                return False
            try:
                fresh = Server((self.host, port), self.handler)
            except OSError:
                return False                           # taken between the check above and this bind
            old, self.httpd = self.httpd, fresh
            self.port = port
            self.port_warning = ""                      # the move answered it
            write_panel_addr(self.data_dir, self.host, port)
        old.shutdown()
        old.server_close()
        return True

    def shutdown(self) -> None:
        self._stop.set()
        with self._swap:
            httpd, self.httpd = self.httpd, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if self._http_thread is not None:
            self._http_thread.join(timeout=5)
        clear_panel_addr(self.data_dir)

    # --- what the page asks for ----------------------------------------------------

    def run_path(self, name: str) -> Path:
        return self.data_dir / "runs" / f"{name}.json"

    def load_defaults(self) -> tuple[dict | None, str]:
        """The settings the form opens with when no saved profile is being edited: the data directory's
        defaults.json, a v2 config like any other -- the machine's own, never shipped. Its relative paths
        resolve against the data dir, the rule Basalt applies to a config file's own directory. (config, error)."""
        path = self.data_dir / "defaults.json"
        if not path.exists():
            return None, ""
        try:
            cfg = read_json_file(path)
            # Use the same structural and option checks as a profile load. File presence is a start-time
            # check: a missing pack still has to be editable in the form.
            load_config_file(str(path), config_parser())
        except ValueError as e:
            return None, str(e)
        resolve_paths(cfg, self.data_dir)
        return cfg, ""

    def engine_info(self) -> dict:
        """The panel's default engine, independently of the engine a running server happens to use."""
        return {"engine_bin": self.engine_bin, "engine_bin_found": os.path.isfile(self.engine_bin)}

    def set_engine_bin(self, value) -> dict:
        """Choose the engine used when a model has no override of its own. Empty restores the built-in path."""
        if not isinstance(value, str):
            raise ValueError("engine_bin is a path to a Basalt binary, or \"\" for the built-in engine")
        raw = value.strip()
        path = os.path.abspath(os.path.expanduser(raw)) if raw else engine_bin_of(None)
        if raw and not os.path.isfile(path):
            raise ValueError(f"the engine binary is missing: {path}")
        remember_engine_bin(self.data_dir, path)
        self.engine_bin = path
        self.managed.engine_bin = path
        return self.engine_info()

    def state(self) -> dict:
        snap = self.managed.snapshot()
        host, port = snap["host"], snap["port"]
        alive = snap["state"] in ("starting", "loading", "ready", "stopping")
        # the engine shown is the one the server runs on (a registered model may name its own), else the panel's
        engine = snap.get("run_engine_bin") if alive and snap.get("run_engine_bin") else self.engine_bin
        return {**snap,
                # the endpoint belongs to a server that is or is becoming up: after a stop or a failure it is
                # gone, and a page must not keep offering it
                "endpoint": f"http://{url_host(host)}:{port}/" if alive and port else None,
                "engine_bin": engine, "engine_bin_found": os.path.isfile(engine),
                "default_engine_bin": self.engine_bin,
                "default_engine_bin_found": os.path.isfile(self.engine_bin),
                "data_dir": str(self.data_dir), "controller_port": self.port,
                "port_warning": self.port_warning}

    def profiles(self) -> list[dict]:
        out = []
        directory = self.data_dir / "profiles"
        for f in sorted(directory.glob("*.json")) if directory.is_dir() else []:
            item = {"name": f.stem}
            try:
                cfg = read_json_file(f)
                models = cfg.get("models")
                entry = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
                server = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
                item.update(model=entry.get("model"), alias=entry.get("alias"), host=server.get("host", "127.0.0.1"),
                            port=server.get("port", 8080))
            except ValueError as e:
                item["error"] = str(e)
            try:
                item["mtime"] = f.stat().st_mtime
            except OSError:
                pass
            out.append(item)
        return out

    def load_profile(self, name) -> dict:
        path = profile_path(self.data_dir, name)
        cfg = read_json_file(path)
        # Basalt's own checks on the file: a profile whose shape Basalt would refuse is refused here too,
        # never silently repaired into a config the form would then write back changed
        load_config_file(str(path), config_parser())
        resolve_paths(cfg, path.parent)                           # relative paths resolve against the file's dir
        return cfg

    def save_profile(self, name, cfg) -> Path:
        path = profile_path(self.data_dir, name)
        if isinstance(cfg, dict):
            cfg = json.loads(json.dumps(cfg))
            resolve_form_paths(cfg)                    # the profile stands by itself: paths absolute
        write_json_file(path, cfg, overwrite=True)
        return path

    def delete_profile(self, name) -> Path:
        path = profile_path(self.data_dir, name)
        if not path.exists():
            raise FileNotFoundError(str(path))
        path.unlink()
        return path

    # --- registered models: the dropdown on the starting page -------------------------

    def models_path(self) -> Path:
        return self.data_dir / "models.json"

    def load_models(self) -> list[dict]:
        """Registered models: a display name and the v2 config each carries, so picking one in the dropdown
        loads its pack path and settings into the form, and optionally the engine binary that runs its pack (an
        architecture the panel's own engine lacks, such as one on a branch). A malformed entry is skipped, never
        fatal."""
        try:
            data = read_json_file(self.models_path())
        except (OSError, ValueError):
            return []
        out = []
        for e in data.get("models", []) if isinstance(data, dict) else []:
            if isinstance(e, dict) and str(e.get("name") or "").strip() and isinstance(e.get("config"), dict):
                item = {"name": str(e["name"]).strip(), "config": e["config"]}
                engine = e.get("engine_bin")
                if isinstance(engine, str) and engine.strip():
                    item["engine_bin"] = engine.strip()
                out.append(item)
        return out

    def save_models(self, entries: list[dict]) -> None:
        write_json_file(self.models_path(), {"models": entries}, overwrite=True)

    def seed_models(self) -> None:
        """A machine whose defaults.json describes one pack gets that pack in the dropdown, so the starting
        page is never empty. What is registered is never overwritten; a registry emptied of every model
        seeds again from the defaults."""
        if self.load_models():
            return
        cfg, _ = self.load_defaults()
        if not isinstance(cfg, dict):
            return
        models = cfg.get("models")
        first = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
        self.save_models([{"name": str(first.get("alias") or "default"), "config": cfg}])

    def _prepare_registration(self, cfg, engine_bin: str | None):
        """Validate one registry config and normalize its optional engine. The caller decides how to store it."""
        if engine_bin is not None and not isinstance(engine_bin, str):
            raise ValueError("engine_bin is a path to a Basalt binary, or \"\" for the panel's own")
        if isinstance(cfg, dict):
            cfg = json.loads(json.dumps(cfg))
            resolve_form_paths(cfg)                    # the registry stands by itself: paths absolute
        errors = validate_config(cfg, self.data_dir / "runs")
        engine = engine_bin.strip() if isinstance(engine_bin, str) else None
        if engine:
            engine = os.path.abspath(os.path.expanduser(engine))
            if not os.path.isfile(engine):
                errors.append(f"the engine binary is missing: {engine}")
        return cfg, engine, errors

    def register_model(self, name: str, cfg, engine_bin: str | None = None) -> list[dict]:
        """Register (or replace) `name` with `cfg`. `engine_bin` names the engine binary that runs this model's
        pack: None keeps what the entry had (saving the form's settings again does not drop it), "" clears it
        (the panel's default engine runs it)."""
        name = str(name or "").strip()
        if not name:
            raise ValueError("a registered model needs a name")
        cfg, engine, errors = self._prepare_registration(cfg, engine_bin)
        if errors:
            raise ValueError("\n".join(errors))
        entries = self.load_models()
        for i, e in enumerate(entries):
            if e["name"] == name:
                kept = e.get("engine_bin", "") if engine is None else engine
                entries[i] = {"name": name, "config": cfg, **({"engine_bin": kept} if kept else {})}
                break
        else:
            entries.append({"name": name, "config": cfg, **({"engine_bin": engine} if engine else {})})
        self.save_models(entries)
        return entries

    @staticmethod
    def _detected_config(template: dict, path: Path, name: str) -> dict:
        """One model's registry config from the form's template, with its own pack and unique alias."""
        cfg = json.loads(json.dumps(template))
        models = cfg.get("models")
        first = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
        first = json.loads(json.dumps(first))
        first["model"] = str(path)
        first["alias"] = name
        cfg["version"] = 2
        # A registry entry runs one pack. Do not carry the other entries of a multi-model form into every new pack.
        cfg["models"] = [first]
        return cfg

    def detect_models(self, folder, template: dict) -> dict:
        """Register new `.basalt` packs directly inside `folder`, using `template` for their settings.

        Existing packs are identified by path and left untouched, including their engine overrides. A pack with an
        unreadable header is reported and skipped; a config the panel cannot validate aborts the scan before any
        registry write. New entries deliberately have no engine override, so they follow the panel's default.
        """
        if not isinstance(folder, str) or not folder.strip():
            raise ValueError("name the folder to scan for .basalt models")
        if not isinstance(template, dict):
            raise ValueError("send the current settings as a config template")
        directory = Path(folder.strip()).expanduser()
        if not directory.is_dir():
            raise ValueError(f"not a folder: {directory}")
        directory = directory.resolve()
        entries = self.load_models()
        existing_paths = {}
        used_names = set()
        for entry in entries:
            used_names.add(entry["name"])
            models = entry["config"].get("models")
            first = models[0] if isinstance(models, list) and models and isinstance(models[0], dict) else {}
            model = first.get("model")
            if isinstance(model, str) and model:
                existing_paths[os.path.realpath(os.path.expanduser(model))] = entry["name"]
        candidates = []
        skipped = []
        errors = []
        seen = set()
        try:
            files = sorted((p for p in directory.iterdir()
                            if p.is_file() and p.suffix.lower() == ".basalt"),
                           key=lambda p: p.name.lower())
        except OSError as e:
            raise ValueError(f"cannot scan {directory}: {e.strerror or e}") from None
        for path in files:
            real = os.path.realpath(str(path))
            if real in seen:
                continue
            seen.add(real)
            if real in existing_paths:
                skipped.append(existing_paths[real])
                continue
            info = model_info(str(path))
            if info.get("error"):
                errors.append(f"{path}: {info['error']}")
                continue
            base_name = str(info.get("name") or path.stem).strip() or path.stem
            name = base_name
            number = 2
            while name in used_names:
                name = f"{base_name} ({number})"
                number += 1
            cfg = self._detected_config(template, path, name)
            cfg, _engine, config_errors = self._prepare_registration(cfg, "")
            if config_errors:
                raise ValueError("\n".join(f"{path.name}: {error}" for error in config_errors))
            used_names.add(name)
            candidates.append({"name": name, "config": cfg})
        if candidates:
            entries.extend(candidates)
            self.save_models(entries)
        return {"folder": str(directory), "models": self.load_models(),
                "registered": [entry["name"] for entry in candidates], "skipped": skipped, "errors": errors}

    def engine_for(self, cfg, engine_bin: str | None = None) -> str:
        """The engine binary that runs `cfg`: an explicit override, the one a registered model names for the same
        pack file (its first model entry's), else the panel's default. The pack, not the name, decides, so every
        client starts a registered model on its engine whatever name they send."""
        if engine_bin is not None:
            if not isinstance(engine_bin, str):
                raise ValueError("engine_bin is a path to a Basalt binary, or \"\" for the panel's default")
            if not engine_bin.strip():
                return self.engine_bin
            return os.path.abspath(os.path.expanduser(engine_bin.strip()))
        entries = cfg.get("models") if isinstance(cfg, dict) else None
        first = entries[0] if isinstance(entries, list) and entries and isinstance(entries[0], dict) else {}
        model = first.get("model")
        if not isinstance(model, str) or not model:
            return self.engine_bin
        want = os.path.realpath(os.path.expanduser(model))
        for e in self.load_models():
            if not e.get("engine_bin"):
                continue
            reg = e["config"].get("models")
            reg_first = reg[0] if isinstance(reg, list) and reg and isinstance(reg[0], dict) else {}
            path = reg_first.get("model")
            if isinstance(path, str) and path and os.path.realpath(os.path.expanduser(path)) == want:
                return e["engine_bin"]
        return self.engine_bin

    def forget_model(self, name: str) -> list[dict]:
        name = str(name or "").strip()
        entries = self.load_models()
        kept = [e for e in entries if e["name"] != name]
        if len(kept) == len(entries):
            raise FileNotFoundError(name)
        self.save_models(kept)
        return kept

    def start(self, cfg, name: str, *, spawn_argv=None, engine_bin: str | None = None) -> None:
        """Resolve the paths the form typed, validate, then start the managed server on the config. ValueError carries
        the panel's messages (Basalt's own where they exist); RuntimeError the state's. `engine_bin` is an optional
        per-run override; None uses the registry's pack override and then the panel's default."""
        if isinstance(cfg, dict):
            cfg = json.loads(json.dumps(cfg))          # take our own copy: the run config is written from it
            resolve_form_paths(cfg)                    # absolute paths, the rule Basalt will apply
        errors = validate_config(cfg, self.data_dir / "runs")
        engine = self.engine_for(cfg, engine_bin) if not errors else self.engine_bin
        if not errors:
            server = cfg.get("server") if isinstance(cfg.get("server"), dict) else {}
            host = str(server.get("host") or "127.0.0.1")
            asked = server.get("port")
            port = _config_port(asked)
            if port is None:
                errors.append(f"the server's port is not a whole number 1..65535: {asked!r}")
            elif port == self.port:
                errors.append(f"port {port} is the panel's own port; give the server another port in the config, "
                              "or move the panel with the port control in its header")
            elif not port_free(host if host not in ("0.0.0.0", "") else "", port):
                errors.append(f"port {port} on {host} is already in use; it is not necessarily Basalt, and the "
                              "controller does not touch a process it did not start (change the port in the config)")
            if not os.path.isfile(engine) and spawn_argv is None:
                if isinstance(engine_bin, str) and engine_bin.strip():
                    detail = "the model's selected engine: build it, or choose another"
                elif engine == self.engine_bin:
                    detail = "build Basalt first, or pass --engine-bin to the controller"
                else:
                    detail = "the registered model's own engine: build it, or register the model again with another"
                errors.append(f"the engine binary is missing: {engine} ({detail})")
        if errors:
            raise ValueError("\n".join(errors))
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", name or "current")[:64] or "current"
        self.managed.start(cfg, safe, self.run_path(safe), spawn_argv=spawn_argv, engine_bin=engine)

    def stop(self) -> str:
        return self.managed.stop()


def make_handler(ctrl: Controller):
    """The panel's routes: the page and its static files, then the JSON API. Every answer carries no-store, no
    framing and no CORS; every mutation needs a loopback peer, a JSON body and this page's own origin."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "basalt-controller"

        def log_message(self, fmt, *args):
            pass                                        # the page's state carries the news; no request log

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
                             "font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            super().end_headers()

        def _json(self, code, obj, headers=None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path, ctype: str, cache: str = "no-cache") -> None:
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _is_json(self) -> bool:
            return (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() == "application/json"

        def _guard(self, mutate: bool) -> bool:
            """Host first (a rebinding page carries its own site's name), then, for a mutation, a loopback peer, a
            JSON body and this page's own origin: no other web page, whatever its host, reaches the API."""
            host = self.headers.get("Host") or ""
            if not host_allowed(host, ctrl.host_names):
                self._json(403, {"error": {"message": f"the controller answers to this PC only (Host {host!r})"}})
                return False
            if not mutate:
                return True
            if not loopback_peer(peer_of(self.client_address)):
                self._json(403, {"error": {"message": "the controller is a local control surface: this PC only"}})
                return False
            if not self._is_json():
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = (self.headers.get("Origin") or "").strip().rstrip("/")
            if origin and origin.lower() != f"http://{host.strip().lower()}":
                self._json(403, {"error": {"message": f"{origin} may not control the server from another page"}})
                return False
            return True

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > BODY_MAX:
                raise ValueError(f"the body is over {BODY_MAX} bytes")
            raw = self.rfile.read(length) if length else b""
            obj = json.loads(raw or b"{}")
            if not isinstance(obj, dict):
                raise ValueError("send a JSON object")
            return obj

        def do_GET(self):
            path, query = _split(self.path)
            if not self._guard(False):
                return
            try:
                if path == "":
                    return self._file(ROOT / "serve" / "web" / "controller.html", "text/html; charset=utf-8")
                if path.startswith("/web/"):
                    return self._static(path[len("/web/"):], {".css": "text/css; charset=utf-8",
                                                              ".js": "text/javascript; charset=utf-8",
                                                              ".svg": "image/svg+xml", ".png": "image/png",
                                                              ".webmanifest": "application/manifest+json"})
                if path.startswith("/fonts/"):
                    return self._static(path[len("/fonts/"):], {".woff2": "font/woff2"}, cache="max-age=86400",
                                        base=ROOT / "serve" / "web" / "fonts")
                if path == "/api/state":
                    ctrl._last_poll = time.time()
                    return self._json(200, ctrl.state())
                if path == "/api/metrics":
                    data = ctrl.managed.metrics()
                    if data is None:
                        return self._json(503, {"error": {"message": "the managed server has no metrics yet"}})
                    return self._json(200, data)
                if path == "/api/profiles":
                    return self._json(200, {"profiles": ctrl.profiles()})
                if path == "/api/models":
                    return self._json(200, {"models": ctrl.load_models()})
                if path == "/api/engine":
                    return self._json(200, ctrl.engine_info())
                if path == "/api/defaults":
                    cfg, error = ctrl.load_defaults()
                    return self._json(200, {"config": cfg, "error": error or None})
                if path == "/api/fields":
                    return self._json(200, {"fields": form_fields()})
                if path == "/api/profile":
                    name = _query(query).get("name", [""])[0]
                    try:
                        return self._json(200, {"config": ctrl.load_profile(name)})
                    except ValueError as e:
                        return self._json(404, {"error": {"message": str(e)}})
                if path == "/api/logs":
                    q = _query(query)
                    try:
                        after = int(q["after"][0]) if "after" in q else None
                        limit = min(500, max(0, int(q.get("limit", ["200"])[0] or 200)))
                    except (ValueError, TypeError):
                        return self._json(400, {"error": {"message": "after and limit are whole numbers"}})
                    lines, last = ctrl.logs.since(after, limit)
                    return self._json(200, {"lines": lines, "last": last})
                if path == "/api/model-info":
                    target = _query(query).get("path", [""])[0]
                    if not target.strip():
                        return self._json(400, {"error": {"message": "name the model file with ?path="}})
                    return self._json(200, model_info(target))
                return self._json(404, {"error": {"message": "not found"}})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:                                    # the panel goes on; the page sees the error
                ctrl.logs.add("controller", f"error: {type(e).__name__}: {e}")
                self._json(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

        def _static(self, name: str, types: dict, cache: str = "no-cache", base: Path | None = None):
            if "/" in name or "\\" in name or name.startswith("."):
                return self._json(404, {"error": {"message": "not found"}})
            f = (base or ROOT / "serve" / "web") / name
            ext = os.path.splitext(name)[1]
            if ext not in types or not f.is_file():
                return self._json(404, {"error": {"message": "not found"}})
            return self._file(f, types[ext], cache)

        def do_POST(self):
            path, _ = _split(self.path)
            if not self._guard(True):
                return
            try:
                req = self._body()
                if path == "/api/profiles":
                    name, cfg = req.get("name"), req.get("config")
                    errors = validate_config(cfg, ctrl.data_dir / "runs") if isinstance(cfg, dict) \
                        else ["send {\"name\": ..., \"config\": {...}}"]
                    if errors:
                        return self._json(400, {"errors": errors})
                    try:
                        path_saved = ctrl.save_profile(name, cfg)
                    except ValueError as e:
                        return self._json(400, {"errors": [str(e)]})
                    return self._json(200, {"saved": str(path_saved)})
                if path == "/api/models/detect":
                    try:
                        return self._json(200, ctrl.detect_models(req.get("path"), req.get("config")))
                    except ValueError as e:
                        return self._json(400, {"errors": [str(e)]})
                if path == "/api/models":
                    try:
                        return self._json(200, {"models": ctrl.register_model(req.get("name"), req.get("config"),
                                                                              req.get("engine_bin"))})
                    except ValueError as e:
                        return self._json(400, {"errors": [str(e)]})
                if path == "/api/engine":
                    if "engine_bin" not in req:
                        return self._json(400, {"errors": ["send {\"engine_bin\": \"path\"}"]})
                    try:
                        return self._json(200, ctrl.set_engine_bin(req.get("engine_bin")))
                    except ValueError as e:
                        return self._json(400, {"errors": [str(e)]})
                if path == "/api/start":
                    cfg = req.get("config")
                    try:
                        ctrl.start(cfg, str(req.get("name") or ""), engine_bin=req.get("engine_bin"))
                    except ValueError as e:
                        return self._json(400, {"errors": str(e).split("\n")})
                    except RuntimeError as e:
                        return self._json(409, {"error": {"message": str(e)}})
                    except OSError as e:
                        return self._json(400, {"errors": [f"cannot start the server: {e}"]})
                    return self._json(200, {"status": ctrl.state()})
                if path == "/api/stop":
                    try:
                        return self._json(200, {"status": ctrl.stop()})
                    except RuntimeError as e:
                        return self._json(409, {"error": {"message": str(e)}})
                if path == "/api/panel-port":
                    port = req.get("port")
                    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                        return self._json(400, {"errors": ["the panel's port is a whole number 1..65535"]})
                    if port == ctrl.port:
                        return self._json(200, {"port": port, "moved": False})
                    if not port_free(ctrl.host, port):
                        return self._json(409, {"error": {"message": f"port {port} on {ctrl.host} is already in use"}})
                    # the move happens before the answer: a "moved" is a move that happened, and the page
                    # never reopens onto a port the panel failed to take
                    if not ctrl.rebind_port(port):
                        return self._json(409, {"error": {"message": f"port {port} on {ctrl.host} was taken before "
                                                                      "the panel could move; try another"}})
                    return self._json(200, {"port": port, "moved": True})
                if path == "/api/config/import":
                    target = req.get("path")
                    if not isinstance(target, str) or not target.strip():
                        return self._json(400, {"errors": ["name the config file to import with \"path\""]})
                    p = Path(target.strip()).expanduser()
                    cfg = read_json_file(p)
                    base = p.resolve().parent
                    notes = resolve_paths(cfg, base)
                    errors = validate_config(cfg, ctrl.data_dir / "runs")
                    if errors:
                        return self._json(400, {"errors": errors})
                    return self._json(200, {"config": cfg, "notes": notes})
                if path == "/api/config/export":
                    cfg, target = req.get("config"), req.get("path")
                    if not isinstance(cfg, dict):
                        return self._json(400, {"errors": ["send {\"path\": ..., \"config\": {...}}"]})
                    cfg = json.loads(json.dumps(cfg))
                    resolve_form_paths(cfg)               # the export stands by itself: paths absolute, the rule
                    errors = validate_config(cfg, ctrl.data_dir / "runs")   # Basalt applies to a config file
                    if errors:
                        return self._json(400, {"errors": errors})
                    if not isinstance(target, str) or not target.strip().lower().endswith(".json"):
                        return self._json(400, {"errors": ["the export path must end in .json"]})
                    out = Path(target.strip()).expanduser()
                    try:
                        write_json_file(out, cfg, overwrite=bool(req.get("overwrite")))
                    except FileExistsError:
                        return self._json(409, {"error": {"message": f"{out} exists; send \"overwrite\": true to "
                                                                     "replace it"}})
                    except OSError as e:
                        return self._json(400, {"errors": [f"cannot write {out}: {e}"]})
                    return self._json(200, {"exported": str(out)})
                return self._json(404, {"error": {"message": "not found"}})
            except ValueError as e:
                return self._json(400, {"errors": [str(e)]})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                ctrl.logs.add("controller", f"error: {type(e).__name__}: {e}")
                self._json(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

        def do_DELETE(self):
            path, query = _split(self.path)
            if not self._guard(True):
                return
            try:
                if path == "/api/profiles":
                    name = _query(query).get("name", [""])[0]
                    try:
                        ctrl.delete_profile(name)
                    except ValueError as e:
                        return self._json(400, {"errors": [str(e)]})
                    except FileNotFoundError:
                        return self._json(404, {"error": {"message": f"no profile {name!r}"}})
                    return self._json(200, {"deleted": name})
                if path == "/api/models":
                    name = _query(query).get("name", [""])[0]
                    try:
                        return self._json(200, {"models": ctrl.forget_model(name)})
                    except FileNotFoundError:
                        return self._json(404, {"error": {"message": f"no registered model {name!r}"}})
                return self._json(404, {"error": {"message": "not found"}})
            except ValueError as e:
                return self._json(400, {"errors": [str(e)]})

    return Handler


def _split(target: str) -> tuple[str, str]:
    path, _, query = target.partition("?")
    return path.rstrip("/"), query


def _query(query: str) -> dict:
    return parse_qs(query)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"              # as the model server's: Windows keeps SO_EXCLUSIVEADDRUSE

    def server_bind(self):
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def build_parser_ap() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="basalt controller", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--host", default="127.0.0.1", metavar="ADDR",
                    help="the loopback address to listen on (127.0.0.1, localhost or ::1; the panel is a local "
                         "control surface and binds no other address)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, metavar="PORT",
                    help=f"the panel's own TCP port (default {DEFAULT_PORT}); the server it starts takes its own "
                         "port from the config")
    ap.add_argument("--data-dir", metavar="DIR",
                    help="where profiles and run configs live (default: this PC's per-user data folder, "
                         "~/.local/share/basalt/controller on Linux, %%LOCALAPPDATA%%\\Basalt\\controller on Windows)")
    ap.add_argument("--engine-bin", metavar="BIN",
                    help="the Basalt executable to start; the choice is remembered in the data dir for later "
                         "starts (default: bin/basalt beside serve/)")
    ap.add_argument("--open", action="store_true", help="open the panel in the browser once it listens")
    ap.add_argument("--daemon", action="store_true",
                    help="stay on as a background panel a GUI window started: it ends by itself once its server "
                         "is stopped and nothing has asked for the state for a while")
    return ap


def main(argv=None) -> int:
    a = build_parser_ap().parse_args(argv)
    name = host_name(a.host)
    if name not in LOOPBACK_NAMES or a.host in ("0.0.0.0", "::"):
        print(f"[controller] error: --host {a.host} is not a loopback address: the controller is a local control "
              "surface and listens on this PC only (127.0.0.1, localhost or ::1)", file=sys.stderr)
        return 2
    data_dir = data_dir_of(a.data_dir)
    engine_bin = resolve_engine_bin(a.engine_bin, data_dir)
    if a.engine_bin:
        remember_engine_bin(data_dir, os.path.abspath(engine_bin))
    ctrl = Controller(a.host, a.port, data_dir, engine_bin, daemon=a.daemon)
    try:
        warning = ctrl.serve()
    except OSError as e:
        print(f"[controller] error: cannot listen on {a.host}: {e.strerror or e} "
              "(every port above the one asked for is taken, or pass --port)", file=sys.stderr)
        return 2
    if warning:
        say(f"warning: {warning}")
    say(f"listening on http://{url_host(a.host)}:{ctrl.port}/")
    say(f"profiles: {data_dir / 'profiles'}")
    if os.path.exists(engine_bin):
        say(f"engine: {engine_bin}")
    else:
        say(f"warning: the engine binary is missing ({engine_bin}); build Basalt first (docs/building.md) "
            "or pass --engine-bin")
    say("the server it starts stops with the controller")
    if a.open:
        open_browser(a.host, ctrl.port)

    def on_signal(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (ValueError, OSError, AttributeError):
        pass
    import atexit
    atexit.register(ctrl.managed.stop_sync)
    try:
        ctrl.wait()
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.shutdown()
        ctrl.managed.stop_sync()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())