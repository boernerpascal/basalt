"""The native window's form logic: the same field mapping the web page does, in plain Python so it is testable
without a display. The widgets hold strings; an empty string is an omitted option, so Basalt keeps its defaults."""
from __future__ import annotations

import copy
import json

BIG_CONTEXT = 131072                    # above this, the KV cache and a long conversation are worth a word
SECTION_NAMES = {"entry": "models[0]", "engine": "engine", "server": "server"}


def sections(cfg: dict) -> dict:
    """(entry, engine, server) of a config, making the shapes the form needs."""
    models = cfg.get("models")
    if not isinstance(models, list) or not models or not isinstance(models[0], dict):
        cfg["models"] = [{}]
        models = cfg["models"]
    if not isinstance(cfg.get("engine"), dict):
        cfg["engine"] = {}
    if not isinstance(cfg.get("server"), dict):
        cfg["server"] = {}
    return {"entry": cfg["models"][0], "engine": cfg["engine"], "server": cfg["server"]}


def read_value(cfg: dict, field: dict) -> str:
    """A field's value as the form shows it: the model entry's own key wins over the shared engine's, Basalt's
    precedence. Absent everywhere: "" (omitted)."""
    s = sections(cfg)
    key = field["key"]
    v = s["entry"].get(key) if field["where"] == "entry" else s["entry"].get(key, s[field["where"]].get(key))
    if v is None:
        return ""
    if field["type"] == "tri":
        return "true" if v is True else ("false" if v is False else str(v))
    if isinstance(v, bool):
        return str(v).lower()
    return str(v)


def build_config(base, fields, values: dict):
    """(config, errors): base with every form field cleared from every section and the values set at their
    canonical one, so a stale copy of a key cannot win over the form."""
    cfg = copy.deepcopy(base) if base else {"version": 2, "models": [{}]}
    if "version" not in cfg:
        cfg["version"] = 2
    s = sections(cfg)
    errors = []
    for f in fields:
        for section in s.values():
            section.pop(f["key"], None)
        raw = str(values.get(f["key"]) or "").strip()
        if not raw:
            continue
        if f["type"] == "int":
            try:
                v = int(raw)
            except ValueError:
                errors.append(f"{f['label']}: expected a whole number, not {raw}")
                continue
        elif f["type"] == "float":
            try:
                v = float(raw)
            except ValueError:
                errors.append(f"{f['label']}: expected a number, not {raw}")
                continue
        elif f["type"] == "tri":
            v = raw == "true"
        else:
            v = raw
        s[f["where"]][f["key"]] = v
    return cfg, errors


def kept_entries(base, fields) -> list[str]:
    """The settings base keeps but the form does not edit: listed, never touched."""
    known = {f["key"] for f in fields}
    out = []
    for where, section in sections(base).items():
        for k, v in section.items():
            if k not in known:
                out.append(f"{SECTION_NAMES[where]}.{k} = {json.dumps(v)}")
    for i in range(1, len(base.get("models") or [])):
        out.append(f"models[{i}]: kept untouched; the form edits the first model only")
    for k, v in base.items():
        if k not in ("version", "models", "engine", "server"):
            out.append(f"{k} = {json.dumps(v)}")
    return out


def combo_extras(options: list[list], value: str) -> tuple[list[str], bool]:
    """(the values a select/tri combo holds, whether the value is an extra one appended at the end). A value the
    option list does not offer stays offered, as the web page does: an imported setting keeps its place and its
    text, and the form never loses it on the way back to the config."""
    values = [v for v, _t in options]
    if value and value not in values:
        return [*values, value], True
    return values, False


def profile_rows(profiles: list[dict]) -> tuple[list[str], list[str]]:
    """(the rows the combo shows, the profile name each row stands for): the first row is the unnamed settings.
    A row's label carries the model and the port for the eye; the API and the run config take the name."""
    labels = ["New settings (not saved)"]
    names = [""]
    for p in profiles:
        tail = p.get("alias") or (p.get("model") or "no model").rsplit("/", 1)[-1]
        labels.append(f"{p['name']} — {tail}:{p.get('port', 8080)}")
        names.append(str(p.get("name") or ""))
    return labels, names


def placeholders(fields, model_info) -> dict:
    """What each field's placeholder says: the engine's default, or the pack's own sampling where it has one."""
    pack = (model_info or {}).get("sampling") or {}
    by_key = {"temperature": "temperature", "top-p": "top_p", "top-k": "top_k", "min-p": "min_p",
              "repetition-penalty": "repetition_penalty", "penalty-last-n": "penalty_last_n"}
    name = (model_info or {}).get("name")
    out = {}
    for f in fields:
        ph = f.get("ph")
        pk = by_key.get(f["key"])
        if pk and pack.get(pk) is not None:
            ph = f"the model's: {pack[pk]}"
        elif f["key"] == "alias" and name:
            ph = name
        if ph:
            out[f["key"]] = ph
    return out


def _number(values: dict, key: str):
    try:
        return int(str(values.get(key) or "").strip())
    except ValueError:
        return None


def field_warnings(values: dict, model_info, panel_port) -> dict:
    """Per-field hint overrides as (class, text): what Basalt will refuse, and what is worth a word before it
    runs. Empty when every hint is the field's own."""
    out: dict = {}
    info = model_info or {}
    model = str(values.get("model") or "").strip()
    if info.get("error"):
        out["model"] = ("err", info["error"])
    elif model and info.get("exists"):
        bits = [b for b in (info.get("arch"),
                            f"{info['size'] / 1024 ** 3:.1f} GiB" if info.get("size") else None) if b]
        out["model"] = ("ok", f"{info.get('name') or 'model file'}" + (f" · {' · '.join(bits)}" if bits else ""))
    vision = str(values.get("vision") or "").strip().lower()
    vis = info.get("vision") or {}
    if model and vision and vision != "off":
        if not vis.get("projector"):
            out["vision"] = ("err", "this model file has no vision projector; Basalt refuses vision at start")
        elif vis.get("engine_only") and vision != "dynamic":
            out["vision"] = ("warn", "this model family reads images with dynamic only")
    ctx = _number(values, "max-context")
    if ctx is not None and ctx > BIG_CONTEXT:
        out["max-context"] = ("warn", f"A context of {ctx} tokens is large: the KV cache grows with it and one "
                                      "long conversation can hold most of the pool. Basalt's memory floors still apply.")
    gpu = str(values.get("gpu") or "").strip()
    mode = str(values.get("gpu-mode") or "").strip()
    cards = -1 if gpu == "all" else (len([x for x in gpu.split(",") if x]) if gpu else 1)
    if cards != 1 and not mode:
        what = "every card" if cards < 0 else f"{cards} cards"
        out["gpu-mode"] = ("err", f"gpu names {what}: Basalt needs a gpu-mode "
                                  "(peer, split, tensor or pool)")
    host = str(values.get("host") or "").strip()
    if host and host not in ("127.0.0.1", "localhost", "::1"):
        out["host"] = ("warn", "This listens beyond this PC: the server warns that it is open to the network "
                               "without an API key, and the panel does not set one.")
    port = _number(values, "port")
    if port is not None and port == panel_port:
        out["port"] = ("err", f"That is the panel's own port ({panel_port}); give the server another, or move the "
                              "panel with the port control")
    return out