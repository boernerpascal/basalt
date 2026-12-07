"""Where the panel keeps its data: one rule, read by the panel and by the window that starts it, so a window
can find the daemon panel of this PC without asking."""
from __future__ import annotations

import os
from pathlib import Path

WINDOWS = os.name == "nt"


def data_dir_of(arg: str | None) -> Path:
    """Where profiles, the registered models and the panel's address live: --data-dir, else this PC's per-user
    data folder."""
    if arg:
        return Path(arg).expanduser().resolve()
    if WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Basalt" / "controller"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "basalt" / "controller"
