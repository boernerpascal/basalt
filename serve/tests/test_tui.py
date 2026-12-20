"""The terminal UI's parts that need no display: the model over the panel's own API, the frame it builds and the
keys that drive both. The pty smoke test at the end drives the real curses loop when the platform has one."""
from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import struct
import subprocess
import sys
import tempfile
import termios
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from desktop import tui as dtui  # noqa: E402
from desktop.api import Api, ApiError  # noqa: E402
from serve.tests.test_controller import Panel, make_cfg  # noqa: E402


def sync_tui(panel: Panel) -> dtui.Tui:
    """A Tui over the panel whose workers run where they are posted: the tests drive it turn by turn."""
    t = dtui.Tui(Api(f"http://127.0.0.1:{panel.port}"), panel.port)
    t._spawn = lambda fn: fn()          # the tests are the thread pool
    t.bootstrap()
    return t


def frame_text(t: dtui.Tui, w: int = 100, h: int = 30) -> str:
    return "\n".join("".join(text for text, _ in line) for line in t.frame(w, h))


def act(t: dtui.Tui, sym: str) -> None:
    """One key, then everything the workers posted."""
    t.key(sym)
    t.drain()


def focus_field(t: dtui.Tui, page: str, key: str) -> None:
    """Put the focus on a field row of a page, as its own Up/Down would."""
    t._show_page(page)
    rows = t._focus_rows()
    t.focus[page] = next(i for i, (kind, f) in enumerate(rows) if kind == "field" and f["key"] == key)


def first_state(t: dtui.Tui, panel: Panel, **extra) -> None:
    """The panel's first real answer: the state that carries the data dir and opens the form."""
    t.apply_state({"state": "stopped", "controller_port": panel.port,
                   "data_dir": str(panel.ctl.data_dir), **extra})


def _char_at(text: str, cell: int) -> str:
    """The character a terminal's grid puts at `cell` cells into `text`. A combining mark takes no cell of
    its own: it belongs to the character before it, so the caret beside it stands on the next one."""
    used = 0
    for ch in text:
        wide = dtui._cell_of(ch)
        if wide and used == cell:
            return ch
        used += wide
    return ""


class Bootstrap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)

    def test_it_opens_with_the_panels_fields_and_no_settings(self):
        t = sync_tui(self.panel)
        self.assertTrue(t.fields)
        self.assertEqual(t.fields[0]["key"], "model")
        self.assertEqual(t.base, {"version": 2, "models": [{}], "engine": {}, "server": {}})
        self.assertEqual(t.values["model"], "")
        self.assertEqual(t.notes(), "")
        self.assertEqual(t.page, "main")

    def test_the_machines_defaults_open_the_form(self):
        (self.panel.ctl.data_dir / "defaults.json").write_text(
            json.dumps(make_cfg(str(self.dir / "m.basalt"), 8080, alias="qwen4")))
        t = sync_tui(self.panel)
        self.assertEqual(t.values["alias"], "qwen4")
        self.assertEqual(t.values["model"], str(self.dir / "m.basalt"))

    def test_a_broken_defaults_file_is_said_aloud(self):
        (self.panel.ctl.data_dir / "defaults.json").write_text("{broken")
        t = sync_tui(self.panel)
        self.assertIsNotNone(t.message)
        self.assertEqual(t.message[0], "warn")
        self.assertIn("defaults file could not be read", t.message[1])


class Opening(unittest.TestCase):
    """Which model the form stands on when it opens: the running server's config, the remembered model,
    the first registered one, or the machine's defaults -- and the registered settings are the run
    script's own, loaded whole."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.panel.ctl.register_model("First Pack", make_cfg(
            str(self.dir / "m.basalt"), 8080, alias="first", **{"max-context": 262144, "max-running": 2}))
        self.panel.ctl.register_model("Second Pack", make_cfg(
            str(self.dir / "m.basalt"), 8080, alias="second", **{"max-context": 524288}))

    def open_tui(self) -> dtui.Tui:
        t = sync_tui(self.panel)
        t.models = t.api.models()["models"]
        first_state(t, self.panel)
        return t

    def test_it_opens_on_the_first_registered_model_with_its_settings(self):
        t = self.open_tui()
        self.assertEqual(t.model_sel, "First Pack")
        self.assertEqual(t.values["alias"], "first")
        self.assertEqual(t.values["max-context"], "262144")     # the registered settings, whole
        self.assertEqual(t.values["max-running"], "2")
        self.assertEqual(t.reg_defaults, {"max-context": "262144", "max-running": "2"})
        self.assertEqual(t.message, ("ok", "First Pack: its registered settings are loaded"))

    def test_the_remembered_model_opens(self):
        (self.panel.ctl.data_dir / "tui.json").write_text(json.dumps({"model": "Second Pack"}))
        t = self.open_tui()
        self.assertEqual(t.model_sel, "Second Pack")
        self.assertEqual(t.values["alias"], "second")

    def test_an_unknown_memory_falls_back_to_the_first_registered(self):
        (self.panel.ctl.data_dir / "tui.json").write_text(json.dumps({"model": "Gone"}))
        t = self.open_tui()
        self.assertEqual(t.model_sel, "First Pack")

    def test_a_memory_that_is_not_a_shape_is_no_memory(self):
        (self.panel.ctl.data_dir / "tui.json").write_text("[not, a, memory]")
        t = self.open_tui()
        self.assertEqual(t.model_sel, "First Pack")

    def test_a_running_servers_config_opens_the_form(self):
        rc = make_cfg(str(self.dir / "m.basalt"), 8080, alias="running")
        t = sync_tui(self.panel)
        t.models = t.api.models()["models"]
        first_state(t, self.panel, running_config=rc, state="ready", pid=5)
        self.assertEqual(t.values["alias"], "running")
        self.assertEqual(t.message[0], "ok")
        self.assertIn("running server", t.message[1])

    def test_a_running_server_names_the_registered_model_it_runs(self):
        rc = make_cfg(str(self.dir / "m.basalt"), 8080, alias="first", **{"max-context": 262144})
        t = sync_tui(self.panel)
        t.models = t.api.models()["models"]
        first_state(t, self.panel, running_config=rc)
        self.assertEqual(t.model_sel, "First Pack")

    def test_an_edit_before_the_first_answer_keeps_the_users_form(self):
        t = sync_tui(self.panel)
        t.models = t.api.models()["models"]
        t.values["alias"] = "mine"
        t._edit()
        first_state(t, self.panel)
        self.assertEqual(t.values["alias"], "mine")
        self.assertEqual(t.model_sel, "")

    def test_picking_a_model_remembers_it(self):
        t = self.open_tui()
        self.assertEqual(t._read_memory(), "")               # the opening itself does not write
        t.focus["main"] = 0
        act(t, "enter")                                      # the picker
        act(t, "down")
        act(t, "enter")                                      # Second Pack
        self.assertEqual(t.model_sel, "Second Pack")
        self.assertEqual(t._read_memory(), "Second Pack")

    def test_flipping_models_keeps_the_registered_settings_whole(self):
        t = self.open_tui()
        t.focus["main"] = 0
        act(t, "right")
        self.assertEqual(t.model_sel, "Second Pack")
        self.assertEqual(t.values["max-context"], "524288")
        act(t, "right")                                      # wraps
        self.assertEqual(t.model_sel, "First Pack")
        self.assertEqual(t.values["max-context"], "262144")


class Frame(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_every_page_renders(self):
        for page in dtui.PAGES:
            self.t._show_page(page)
            text = frame_text(self.t)
            self.assertTrue(text.strip(), page)
        self.assertIn("Basalt", frame_text(self.t))

    def test_the_main_page_carries_the_three_decisions_and_the_server(self):
        text = frame_text(self.t)
        self.assertIn("MODEL", text)
        self.assertIn("CONTEXT", text)
        self.assertIn("PARALLEL REQUESTS", text)
        self.assertIn(" Start ", text)
        self.assertIn(" Stop ", text)
        self.assertIn("Stopped", text)

    def test_the_settings_page_carries_every_other_field(self):
        self.t._show_page("settings")
        text = frame_text(self.t, 100, 80)          # the page is long: read it whole
        self.assertIn("Temperature", text)
        self.assertIn("Host", text)
        self.assertIn("Port", text)
        self.assertIn("VRAM reserve", text)
        self.assertIn("Spec", text)
        # the main page's three are not repeated here
        self.assertNotIn("Max context", text)
        self.assertNotIn("Max running requests", text)
        self.assertNotIn("Model file", text)

    def test_the_logs_page_says_it_has_no_output_yet(self):
        self.t._show_page("logs")
        self.assertIn("No output yet", frame_text(self.t))

    def test_a_small_terminal_says_so(self):
        self.assertIn("too small", frame_text(self.t, w=20, h=8))

    def test_the_focused_fields_warning_shows(self):
        """The GPU warning Basalt's own check_gpu carries is visible on the focused field's line."""
        focus_field(self.t, "settings", "gpu-mode")
        self.t.values["gpu"] = "0,1"
        self.assertIn("Basalt needs a gpu-mode", frame_text(self.t))
        self.t.values["gpu"] = "all"
        self.assertNotIn("Basalt needs a gpu-mode", frame_text(self.t))

    def test_the_log_page_shows_the_lines_and_follows(self):
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "server", "lvl": "info", "msg": "hello"},
                          {"t": time.time(), "src": "server", "lvl": "warn", "msg": "careful"}])
        text = frame_text(self.t)
        self.assertIn("hello", text)
        self.assertIn("careful", text)


class MainPage(unittest.TestCase):
    """The main page's own keys: the rows, the picker, the flip, the steps and the server's two actions."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        (self.dir / "other.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)
        self.t.models = []

    def focus_row(self, name: str) -> None:
        self.t.focus["main"] = dtui.MAIN_ROWS.index(name)

    def test_the_rows_are_the_three_decisions_then_the_two_actions(self):
        rows = self.t._focus_rows()
        self.assertEqual([payload for _kind, payload in rows], list(dtui.MAIN_ROWS))
        self.t.focus["main"] = 0
        self.t.key("down")
        self.assertEqual(self.t.focus["main"], 1)
        self.t.key("down")
        self.t.key("down")
        self.t.key("down")
        self.t.key("down")
        self.assertEqual(self.t.focus["main"], 4, "the focus stops at the last row")
        self.t.key("up")
        self.assertEqual(self.t.focus["main"], 3)

    def test_the_picker_lists_the_registry_and_the_way_to_point_at_a_file(self):
        self.t.models = [{"name": "a", "config": {}}, {"name": "b", "config": {}}, "not a model"]
        self.focus_row("model")
        act(self.t, "enter")
        self.assertEqual([item[0] for item in self.t.overlay["items"]],
                         ["a", "b", dtui.DETECT_FOLDER, dtui.NEW_MODEL])
        act(self.t, "esc")

    def test_picking_a_registered_model_loads_its_settings(self):
        self.t.models = [{"name": "pack", "config": make_cfg(str(self.dir / "m.basalt"), 8080, alias="reg")}]
        self.focus_row("model")
        act(self.t, "enter")
        act(self.t, "enter")
        self.assertEqual(self.t.model_sel, "pack")
        self.assertEqual(self.t.values["alias"], "reg")
        self.assertEqual(self.t.values["model"], str(self.dir / "m.basalt"))

    def test_pointing_at_a_model_file_leaves_it_unregistered(self):
        self.focus_row("model")
        act(self.t, "enter")
        act(self.t, "down")                                  # to the point-at-a-file row
        act(self.t, "enter")
        self.assertIsNotNone(self.t.input_mode)
        for ch in str(self.dir / "other.basalt"):
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.values["model"], str(self.dir / "other.basalt"))
        self.assertEqual(self.t.model_sel, "")
        self.assertEqual(self.t.message[0], "ok")

    def test_the_model_row_flips_through_the_registry_and_wraps(self):
        self.t.models = [{"name": "a", "config": make_cfg(str(self.dir / "m.basalt"), 8080)},
                         {"name": "b", "config": make_cfg(str(self.dir / "other.basalt"), 8080)}]
        self.focus_row("model")
        act(self.t, "right")
        self.assertEqual(self.t.model_sel, "a")
        act(self.t, "right")
        self.assertEqual(self.t.model_sel, "b")
        act(self.t, "right")
        self.assertEqual(self.t.model_sel, "a", "the flip wraps")
        self.t.model_sel = ""
        act(self.t, "left")
        self.assertEqual(self.t.model_sel, "b", "and backwards from none")

    def test_flipping_with_an_empty_registry_says_so(self):
        self.t.models = []
        self.focus_row("model")
        act(self.t, "right")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("none registered", self.t.message[1])

    def test_the_context_steps_the_ladder_and_types_a_value(self):
        self.focus_row("context")
        self.t.values["max-context"] = ""
        act(self.t, "right")
        self.assertEqual(self.t.values["max-context"], "16384")
        act(self.t, "right")
        self.assertEqual(self.t.values["max-context"], "32768")
        act(self.t, "left")
        self.assertEqual(self.t.values["max-context"], "16384")
        act(self.t, "left")
        self.assertEqual(self.t.values["max-context"], "16384", "the ladder's floor is the smallest step")
        # a value off the ladder steps to the boundary it stands at
        self.t.values["max-context"] = "500000"
        act(self.t, "right")
        self.assertEqual(self.t.values["max-context"], "524288")
        act(self.t, "left")
        self.assertEqual(self.t.values["max-context"], "262144")
        # and Enter types one
        self.t.values["max-context"] = ""
        act(self.t, "enter")
        for ch in "65536":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.values["max-context"], "65536")

    def test_a_bad_context_is_refused_and_an_empty_one_is_allowed(self):
        self.focus_row("context")
        act(self.t, "enter")
        for ch in "abc":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.message[0], "err")
        self.assertEqual(self.t.values["max-context"], "")
        self.t.key("esc")                            # the refusal clears, as Esc clears
        # empty is the model's own default: the field may stand empty
        act(self.t, "enter")
        act(self.t, "enter")
        self.assertEqual(self.t.values["max-context"], "")
        self.assertIsNone(self.t.message)

    def test_the_parallel_requests_step_within_basalts_own_bound(self):
        self.focus_row("parallel")
        self.t.values["max-running"] = ""
        act(self.t, "right")
        self.assertEqual(self.t.values["max-running"], "2", "an empty field steps from the conservative 1")
        act(self.t, "left")
        self.assertEqual(self.t.values["max-running"], "1")
        act(self.t, "left")
        self.assertEqual(self.t.values["max-running"], "1", "the floor is one")
        self.t.values["max-running"] = "64"
        act(self.t, "right")
        self.assertEqual(self.t.values["max-running"], "64", "the bound is Basalt's own 64")
        act(self.t, "enter")
        for ch in "99":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("1..64", self.t.message[1])
        self.assertEqual(self.t.values["max-running"], "64")

    def test_the_context_row_says_the_models_own_default_when_it_differs(self):
        self.t.models = [{"name": "pack", "config": make_cfg(
            str(self.dir / "m.basalt"), 8080, **{"max-context": 462000, "max-running": 1})}]
        self.t.model_sel = "pack"
        self.t._load_model_config("pack", announce=False)
        text = frame_text(self.t)
        self.assertIn("462,000 tokens", text)
        self.t.values["max-context"] = "262144"
        text = frame_text(self.t)
        self.assertIn("262,144 tokens", text)
        self.assertIn("the model's own: 462000", text)

    def test_the_expert_map_uses_the_servers_sample_and_summary(self):
        self.t.state = {"state": "ready", "endpoint": "http://127.0.0.1:8080/"}
        self.t.server_metrics = {
            "engine": {"expert_slots": 4, "expert_total": 8},
            "experts_map": {"total": 8, "tier": [0, 1, 2, 2, 0, 1, 2, 2],
                            "routed": [2, 0, 1, 0, 0, 0, 3, 0], "recent": [4, 0, 1, 0, 0, 0, 2, 0]},
            "requests": [{"hit_rate": 0.89, "pcie_share": 0.0}],
        }
        text = frame_text(self.t, 100, 50)
        self.assertIn("Experts", text)
        self.assertIn("89.0% VRAM", text)
        self.assertIn("Over PCIe 0.0%", text)
        self.assertIn("CPU 11.0%", text)
        self.assertIn("8 of 8 experts sampled", text)
        self.assertIn("V VRAM", text)
        self.assertIn("V▒", text)                 # recent 4: the browser's mid-brightness band
        self.assertIn("R!", text)                 # the tier letter and the miss marker keep separate styles

    def test_the_expert_map_has_a_lookup_split_before_the_sample_arrives(self):
        self.t.state = {"state": "ready"}
        self.t.server_metrics = {"engine": {}, "experts_map": None,
                                 "requests": [{"hit_rate": 0.75, "pcie_share": 0.1}]}
        text = frame_text(self.t, 100, 50)
        self.assertIn("67.5% VRAM", text)          # 75% hits, less the 10% peer share
        self.assertIn("1/512", text)          # the bounded 32-column map, 16 rows at this size

    def test_expert_intensity_uses_the_browsers_recent_lookup_curve(self):
        self.assertEqual([dtui._expert_intensity(v) for v in (None, 0, 2, 8, 16)], [0, 0, 1, 2, 3])

    def test_full_screen_expert_map_uses_the_available_sample_and_returns_with_esc(self):
        self.t.state = {"state": "ready"}
        self.t.server_metrics = {
            "engine": {}, "requests": [],
            "experts_map": {"total": 200, "tier": [0] * 200,
                            "routed": [0] * 200, "recent": [0] * 200},
        }
        compact = self.t._expert_content(100, max_rows=2)
        compact_text = "\n".join("".join(text for text, _style in line) for line in compact)
        self.assertIn("showing 64", compact_text)
        act(self.t, "e")
        self.assertTrue(self.t.expert_full)
        self.assertEqual(self.t._focus_rows(), [])
        full_text = frame_text(self.t, 100, 50)
        self.assertIn("Full screen", full_text)
        self.assertNotIn("showing 64", full_text)
        act(self.t, "esc")
        self.assertFalse(self.t.expert_full)

    def test_the_expert_map_is_a_bounded_centered_rectangle(self):
        self.t.state = {"state": "ready"}
        self.t.server_metrics = {
            "engine": {}, "requests": [],
            "experts_map": {"total": 200, "tier": [0] * 200,
                            "routed": [0] * 200, "recent": [0] * 200},
        }
        lines = self.t._expert_content(120, max_rows=10)
        map_rows = [line for line in lines if any(text == "V" for text, _style in line)]
        self.assertTrue(map_rows)
        for line in map_rows:
            first = next(i for i, (text, _style) in enumerate(line) if text == "V")
            left = sum(dtui._cells(text) for text, _style in line[:first])
            content = sum(dtui._cells(text) for text, _style in line[first:])
            self.assertEqual(left, 28)                 # (120 - 64) / 2, not a full-width row
            self.assertLessEqual(content, 64)

    def test_a_dense_model_draws_weight_location_instead_of_experts(self):
        self.t.state = {"state": "ready"}
        self.t.server_metrics = {"engine": {"host_weight_bytes": 256 * 1024 ** 2,
                                            "gpu_weight_bytes": 512 * 1024 ** 2,
                                            "host_embedding_bytes": 256 * 1024 ** 2},
                                 "experts_map": None, "requests": []}
        text = frame_text(self.t, 100, 50)
        self.assertIn("Weights", text)
        self.assertIn("0.5 GiB VRAM", text)
        self.assertIn("0.5 GiB RAM", text)

    def test_start_without_a_model_names_the_gap(self):
        self.t.values["model"] = ""
        act(self.t, "s")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("no model file", self.t.message[1])

    def test_a_refused_start_says_so(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        act(self.t, "s")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("engine binary is missing", self.t.message[1])
        self.assertFalse(self.t.busy)

    def test_stopping_nothing_says_so(self):
        act(self.t, "x")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("not running", self.t.message[1])
        self.assertFalse(self.t.busy)

    def test_the_server_can_be_started_from_the_focused_row(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.focus_row("start")
        act(self.t, "enter")
        self.assertEqual(self.t.message[0], "err")          # the panel's own refusal, not a crash
        self.assertIn("engine binary is missing", self.t.message[1])
        self.focus_row("stop")
        act(self.t, "enter")
        self.assertIn("not running", self.t.message[1])

    def test_the_note_says_when_the_running_server_wants_a_restart(self):
        self.t.state = {"state": "ready", "pid": 1}
        self.t.running_json = json.dumps({"version": 2, "models": [{}]}, sort_keys=True)
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.assertIn("stop and start again", self.t.notes())

    def test_a_clean_start_keeps_the_run_config(self):
        """The panel resolves the form's relative paths into the run config; the form keeps what it runs, so
        a clean start does not read as changed settings."""
        status = {"status": {"running_config": {"version": 2,
                                                "models": [{"model": "/abs/pack.basalt"}], "server": {}}}}
        self.t.values["model"] = "rel/pack.basalt"
        self.t._start_done(True, "", status)
        self.assertEqual(self.t.values["model"], "/abs/pack.basalt")
        self.assertEqual(self.t.base["models"][0]["model"], "/abs/pack.basalt")

    def test_the_endpoint_is_offered(self):
        act(self.t, "w")
        self.assertEqual(self.t.message[0], "ok")
        self.assertIn("http://127.0.0.1:8080/", self.t.message[1])

    def test_the_page_says_what_it_will_start_with(self):
        self.t.values["model"] = "/models/pack.basalt"
        self.t.values["max-context"] = "131072"
        self.t.values["max-running"] = "4"
        text = frame_text(self.t)
        self.assertIn("pack.basalt", text)
        self.assertIn("131,072 tokens", text)
        self.assertIn("4 requests at a time", text)


class ProfilesAndModels(unittest.TestCase):
    """The settings page's own keys: the profiles, the registry, import and export."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        (self.dir / "other.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)
        self.t._show_page("settings")

    def drain_all(self):
        for _ in range(5):
            self.t.drain()

    def test_save_load_delete_round_trip(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.t.values["alias"] = "rt"
        act(self.t, "S")
        for ch in "round":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "round")
        self.assertEqual([p["name"] for p in self.t.profiles], ["round"])
        self.assertEqual(self.t.notes(), "")
        # change the form, load the profile back: the change is gone
        self.t.values["alias"] = "changed"
        self.assertIn("unsaved", self.t.notes())
        act(self.t, "p")
        self.t.key("down")
        act(self.t, "enter")
        self.drain_all()
        self.assertEqual(self.t.values["alias"], "rt")
        self.assertEqual(self.t.notes(), "")
        # delete it: the form goes back to new settings
        act(self.t, "d")
        self.t.key("y")
        self.drain_all()
        self.assertEqual(self.t.profile_sel, "")
        self.assertEqual(self.t.profiles, [])
        self.assertEqual(self.t.values["alias"], "")

    def test_a_bad_profile_name_is_refused(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        act(self.t, "S")
        for ch in "no good":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "")
        self.assertIsNotNone(self.t.message)
        self.assertEqual(self.t.message[0], "err")

    def test_the_import_is_new_settings_and_not_the_selected_profile(self):
        """Importing while a profile is selected must not leave the import tied to it: a later Save would
        overwrite that profile."""
        self.t.values["model"] = str(self.dir / "m.basalt")
        act(self.t, "S")
        for ch in "orig":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "orig")
        source = self.dir / "imported.json"
        source.write_text(json.dumps({"version": 2, "models": [{"model": str(self.dir / "other.basalt")}],
                                      "server": {"port": 8080}}))
        act(self.t, "i")
        for ch in str(source):
            self.t.key(ch)
        act(self.t, "enter")
        self.drain_all()
        self.assertEqual(self.t.profile_sel, "", "the import left the selected profile behind")
        self.assertEqual(self.t.name_entry, "imported")
        self.assertEqual(self.t.values["model"], str(self.dir / "other.basalt"))

    def test_registering_stores_the_current_settings_under_a_name(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.t.values["max-context"] = "65536"
        act(self.t, "R")
        for ch in "mine":
            self.t.key(ch)
        act(self.t, "enter")
        self.drain_all()
        self.assertEqual(self.t.model_sel, "mine")
        names = [m["name"] for m in self.t.models]
        self.assertIn("mine", names)
        stored = next(m for m in self.t.models if m["name"] == "mine")
        # the form places the context where the config keeps it: the engine's own section
        self.assertEqual(stored["config"]["engine"]["max-context"], 65536)

    def test_forgetting_needs_a_selection_and_says_so(self):
        act(self.t, "F")
        self.assertIsNone(self.t.overlay)
        self.assertEqual(self.t.message[0], "err")

    def test_forgetting_a_registered_model_clears_the_selection(self):
        self.panel.ctl.register_model("gone", make_cfg(str(self.dir / "m.basalt"), 8080))
        self.t.models = self.t.api.models()["models"]
        self.t.model_sel = "gone"
        act(self.t, "F")
        self.t.key("y")
        self.drain_all()
        self.assertEqual(self.t.model_sel, "")
        self.assertNotIn("gone", [m["name"] for m in self.t.models])


class ModelRegistration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.model = self.dir / "m.basalt"
        self.model.write_bytes(b"\x00" * 16)
        self.engine = self.dir / "engine"
        self.engine.write_text("#!/bin/sh\n")
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_folder_detection_registers_a_pack_from_the_current_form(self):
        folder = self.dir / "models"
        folder.mkdir()
        pack = folder / "new.basalt"
        pack.write_bytes(b"\x00" * 16)
        self.t.values["max-context"] = "123"
        with mock.patch("serve.controller.model_info", return_value={"error": None, "name": "Detected Pack"}):
            self.t._detect_folder_work(str(folder))
            self.t.drain()
        self.assertEqual(self.t.message[0], "ok")
        self.assertEqual([m["name"] for m in self.t.models], ["Detected Pack"])
        entry = self.t.models[0]["config"]["models"][0]
        self.assertEqual(entry["model"], str(pack))
        self.assertEqual(entry["alias"], "Detected Pack")
        self.assertEqual(self.t.models[0]["config"]["engine"]["max-context"], 123)
        self.assertNotIn("engine_bin", self.t.models[0])

    def test_default_engine_and_per_model_engine_are_sent_and_saved(self):
        self.t._default_engine_work(str(self.engine))
        self.t.drain()
        self.assertEqual(self.t.default_engine, str(self.engine))
        self.assertEqual(self.panel.ctl.engine_info()["engine_bin"], str(self.engine))
        self.t.values["model"] = str(self.model)
        self.t._set_model_engine(str(self.engine))
        with mock.patch.object(self.t.api, "start", return_value={"status": {}}) as start:
            self.t._start_work({"version": 2, "models": [{"model": str(self.model)}]}, "test")
        self.assertEqual(start.call_args.args[2], str(self.engine))
        self.t._register_work("mine")
        self.t.drain()
        stored = next(m for m in self.t.models if m["name"] == "mine")
        self.assertEqual(stored["engine_bin"], str(self.engine))
        self.assertEqual(self.t.engine_override, str(self.engine))

    def test_import_clears_a_stale_registered_model_and_engine(self):
        self.t.model_sel = "old"
        self.t.engine_override = str(self.engine)
        source = self.dir / "imported.json"
        source.write_text(json.dumps({"version": 2, "models": [{"model": str(self.model)}], "server": {}}))
        self.t._show_page("settings")
        act(self.t, "i")
        for ch in str(source):
            self.t.key(ch)
        act(self.t, "enter")
        self.t.drain()
        self.assertEqual(self.t.model_sel, "")
        self.assertIsNone(self.t.engine_override)


class SettingsPage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_the_page_lists_every_field_but_the_mains_own_three(self):
        rows = [row[1] for row in self.t.page_rows("settings") if row[0] == "field"]
        keys = [f["key"] for f in rows]
        self.assertNotIn("model", keys)
        self.assertNotIn("max-context", keys)
        self.assertNotIn("max-running", keys)
        for f in self.t.fields:
            if f["key"] not in dtui.MAIN_FIELDS:
                self.assertIn(f["key"], keys)

    def test_the_groups_carry_their_titles_in_order(self):
        titles = [payload for kind, payload in self.t.page_rows("settings") if kind == "header"]
        self.assertEqual(titles[:len(dtui.SETTINGS_GROUPS)], list(dtui.SETTINGS_GROUPS.values()))

    def test_a_select_cycles_with_the_arrows(self):
        focus_field(self.t, "settings", "kv")
        self.t.key("right")
        self.assertEqual(self.t.values["kv"], "fp16")
        self.t.key("right")
        self.t.key("left")
        self.assertEqual(self.t.values["kv"], "fp16")

    def test_vision_is_a_select_with_labels_and_keeps_an_unlisted_gpu(self):
        field = self.t._field_of("vision")
        self.assertEqual(field["type"], "select")
        focus_field(self.t, "settings", "vision")
        self.t.values["vision"] = ""
        self.t.key("right")
        self.t.key("right")
        self.assertEqual(self.t.values["vision"], "dynamic")
        act(self.t, "enter")
        labels = [label for label, _value in self.t.overlay["items"]]
        self.assertIn("default (off)", labels)
        self.assertIn("dynamic", labels)
        self.assertNotIn("", labels)
        act(self.t, "esc")
        self.t.values["vision"] = "7"
        values, labels = self.t._option_values(field)
        self.assertEqual(values[-1], "7")
        self.assertEqual(labels[-1], "7 (kept from the file)")

    def test_editing_a_field_takes_the_typed_words(self):
        focus_field(self.t, "settings", "alias")
        self.t.key("enter")
        self.assertIsNotNone(self.t.input_mode)
        for ch in "my alias":
            self.t.key(ch)
        self.t.key("enter")
        self.assertEqual(self.t.values["alias"], "my alias")
        self.assertIsNone(self.t.input_mode)

    def test_the_kept_entries_are_listed(self):
        self.t.base = {"version": 2, "models": [{"model": str(self.dir / "m.basalt")}],
                       "engine": {"fake-load-seconds": 0.3}, "server": {}}
        self.t._show_page("settings")
        self.assertIn("fake-load-seconds", frame_text(self.t, 100, 80))


class GeneralKeys(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_tab_and_the_digits_move_between_the_pages(self):
        self.t.key("tab")
        self.assertEqual(self.t.page, "settings")
        self.t.key("tab")
        self.assertEqual(self.t.page, "logs")
        self.t.key("tab")
        self.assertEqual(self.t.page, "main")
        self.t.key("shift-tab")
        self.assertEqual(self.t.page, "logs")
        self.t.key("2")
        self.assertEqual(self.t.page, "settings")
        self.t.key("1")
        self.assertEqual(self.t.page, "main")

    def test_the_server_answers_from_any_page(self):
        self.t._show_page("settings")
        act(self.t, "x")
        self.assertIn("not running", self.t.message[1])
        self.t._show_page("logs")
        act(self.t, "s")
        self.assertIn("no model file", self.t.message[1])

    def test_quit_is_questioned_only_while_the_server_runs(self):
        self.t.key("q")
        self.assertTrue(self.t.quit_requested)          # nothing runs: quitting ends it
        t2 = sync_tui(self.panel)
        t2.state = {"state": "ready", "pid": 1}
        t2.key("q")
        self.assertFalse(t2.quit_requested)             # a running server is asked about first
        self.assertIsNotNone(t2.overlay)
        t2.key("n")
        self.assertFalse(t2.quit_requested)
        t2.key("q")
        t2.key("y")
        self.assertTrue(t2.quit_requested)

    def test_the_help_page_opens_and_closes(self):
        self.t.key("?")
        self.assertIsNotNone(self.t.overlay)
        self.assertIn("keys", frame_text(self.t))
        self.t.key("esc")
        self.assertIsNone(self.t.overlay)

    def test_esc_cancels_an_edit_and_clears_a_message(self):
        focus_field(self.t, "settings", "alias")
        self.t.key("enter")                            # the field's edit opens
        self.t.key("q")
        self.t.key("esc")
        self.assertIsNone(self.t.input_mode)
        self.assertEqual(self.t.values["alias"], "")
        self.t._say("ok", "hello")
        self.t.key("esc")
        self.assertIsNone(self.t.message)

    def test_the_read_ahead_window_is_generous_enough_for_a_split_sequence(self):
        # a terminal that writes an escape sequence a byte at a time leaves its bytes a few milliseconds
        # apart; a window too tight for those reads a lone Esc into an arrow and loses the arrow
        self.assertGreaterEqual(dtui.READ_AHEAD_MS, 50)

    def test_pgup_and_pgdn_move_the_focus_and_the_log(self):
        self.t._show_page("main")
        self.t.key("pgdn")
        self.assertEqual(self.t.focus["main"], 4, "the focus stops at the last row")
        self.t.key("pgup")
        self.assertEqual(self.t.focus["main"], 0)
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "e", "lvl": "info", "msg": "x"} for _ in range(40)])
        self.t.frame(80, 24)
        self.assertTrue(self.t.follow)
        self.t.key("pgup")
        self.assertFalse(self.t.follow, "a page at a time stops the following")

    def test_a_picker_moves_with_pgup_and_pgdn(self):
        self.t.models = [{"name": f"m{n}", "config": {}} for n in range(20)]
        self.t._pick_model()
        self.assertEqual(self.t.overlay["cursor"], 0)
        self.t.key("pgdn")
        self.assertEqual(self.t.overlay["cursor"], 10)
        self.t.key("pgdn")
        self.assertEqual(self.t.overlay["cursor"], 20, "the picker's list stops at its last row")
        self.t.key("pgup")
        self.assertEqual(self.t.overlay["cursor"], 10)

    def test_the_log_page_keeps_its_following_state(self):
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "server", "lvl": "info", "msg": "up"}])
        self.assertTrue(self.t.follow)
        self.t.key("up")
        self.assertFalse(self.t.follow)
        self.t.key("f")
        self.assertTrue(self.t.follow)

    def test_the_log_follows_again_a_moment_after_the_last_scroll(self):
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "e", "lvl": "info", "msg": "x"}] * 5)
        self.t.key("up")
        self.assertFalse(self.t.follow)
        self.assertGreater(self.t._log_scroll_at, 0.0)
        # within the pause the reading keeps its place ...
        self.t._resume_follow()
        self.assertFalse(self.t.follow)
        # ... and a moment after the last scroll key the terminal follows the newest line again
        self.t._log_scroll_at = time.time() - dtui.LOG_RESUME_S - 1
        self.t._resume_follow()
        self.assertTrue(self.t.follow)
        self.assertEqual(self.t._log_scroll_at, 0.0)
        self.assertEqual(self.t.log_scroll, len(self.t.log_lines))

    def test_a_page_at_a_time_also_pauses_the_log_and_f_still_toggles(self):
        self.t._show_page("logs")
        self.t.key("pgup")
        self.assertFalse(self.t.follow)
        self.assertGreater(self.t._log_scroll_at, 0.0)
        self.t.key("f")
        self.assertTrue(self.t.follow)
        self.assertEqual(self.t._log_scroll_at, 0.0)

class ArrowFallback(unittest.TestCase):
    """The arrow keys of a terminal that did not switch to the application mode its terminfo describe arrive
    as raw bytes; _peek_arrow decodes them and gives back anything that is not one of them."""

    class FakeScr:
        def __init__(self, keys):
            self.keys = list(keys)
            self.timeouts = []
            self.ungets = []

        def getch(self):
            return self.keys.pop(0) if self.keys else -1

        def ungetch(self, k):
            self.ungets.append(k)

        def timeout(self, ms):
            self.timeouts.append(ms)

    def test_both_arrow_forms_decode(self):
        for seq, want in (((91, 65), "up"), ((79, 65), "up"), ((91, 66), "down"), ((79, 66), "down"),
                          ((91, 67), "right"), ((79, 67), "right"), ((91, 68), "left"), ((79, 68), "left"),
                          ((91, 72), "home"), ((91, 70), "end")):
            scr = self.FakeScr(list(seq))
            self.assertEqual(dtui._peek_arrow(scr), want, seq)
            self.assertEqual(scr.timeouts, [dtui.READ_AHEAD_MS, 200])

    def test_a_cursor_key_that_carries_parameters_is_the_arrow_it_is(self):
        # terminals that name the modifiers or run a key protocol send ESC [ 1;1B and its kin: the
        # sequence is read by its grammar, parameters and all, not by three fixed bytes
        for seq, want in (((91, 49, 59, 49, 66), "down"),          # ESC [ 1;1B
                          ((91, 49, 59, 53, 65), "up"),            # ESC [ 1;5A
                          ((91, 49, 59, 53, 67), "right"),         # ESC [ 1;5C
                          ((79, 66), "down"),                       # ESC O B
                          ((91, 66), "down")):                      # ESC [ B
            scr = self.FakeScr(list(seq))
            self.assertEqual(dtui._peek_arrow(scr), want, seq)
            self.assertEqual(scr.ungets, [], f"{seq}: a decoded arrow eats nothing")

    def test_a_long_sequence_that_is_not_a_cursor_key_goes_back_whole(self):
        # DEC mode queries and the like carry parameters and a final byte that is no arrow: every byte
        # returns to the screen in order, and the Esc stands
        seq = [91] + [0x31] * 14 + [0x68]                     # ESC [ 11111111111111h
        scr = self.FakeScr(seq)
        self.assertEqual(dtui._peek_arrow(scr), "esc")
        self.assertEqual(scr.ungets, list(reversed(seq)))

    def test_a_lone_esc_stands(self):
        scr = self.FakeScr([])
        self.assertEqual(dtui._peek_arrow(scr), "esc")

    def test_a_curses_key_code_is_a_key_and_never_the_start_of_a_character(self):
        """The cursor keys are numbered above every UTF-8 byte -- 258 and up -- so a decoder that reads
        any value over 0xC0 as the start of a character swallows every arrow a terminal decodes for it.
        This is how the arrows died on a real terminal while every test pty passed: the pty's bytes went
        through the raw fallback, and a terminal in application mode sent keys curses named itself."""
        import curses
        for key, want in ((curses.KEY_UP, "up"), (curses.KEY_DOWN, "down"),
                          (curses.KEY_LEFT, "left"), (curses.KEY_RIGHT, "right")):
            self.assertGreater(key, 0xFF, "the test needs a key code above the byte range")
            self.assertEqual(dtui._decode(self.FakeScr([]), key), want)

    def test_a_utf8_start_byte_is_assembled_and_an_incomplete_one_goes_back(self):
        scr = self.FakeScr([0xA9])
        self.assertEqual(dtui._decode(scr, 0xC3), "é")
        scr = self.FakeScr([120])
        self.assertEqual(dtui._decode(scr, 0xC3), None)
        self.assertEqual(scr.ungets, [120])

    def test_a_lone_esc_goes_through_the_read_ahead(self):
        self.assertEqual(dtui._decode(self.FakeScr([]), 27), "esc")

    def test_what_is_not_an_arrow_goes_back(self):
        scr = self.FakeScr([120])                       # Esc, then a key of its own
        self.assertEqual(dtui._peek_arrow(scr), "esc")
        self.assertEqual(scr.ungets, [120])
        scr = self.FakeScr([91, 120])                   # Esc [ then something that is not an arrow
        self.assertEqual(dtui._peek_arrow(scr), "esc")
        self.assertEqual(scr.ungets, [120, 91])         # the bytes come back in order

    def test_a_character_curses_could_not_name_is_assembled(self):
        # a real getch() hands back the bytes of a UTF-8 character one at a time, in every locale
        for seq, want in (([0xC3, 0xA9], "é"), ([0xE4, 0xB8, 0xAD], "中"),
                          ([0xF0, 0x9F, 0x9A, 0x80], "\U0001f680")):
            scr = self.FakeScr(seq[1:])                 # the start byte is the caller's, not the screen's
            self.assertEqual(dtui._character(scr, seq[0]), want, seq)
            self.assertEqual(scr.timeouts, [dtui.READ_AHEAD_MS, 200])

    def test_a_sequence_cut_short_puts_what_followed_back(self):
        scr = self.FakeScr([120])                       # a start byte, then a key of its own
        self.assertIsNone(dtui._character(scr, 0xC3))
        self.assertEqual(scr.ungets, [120])
        scr = self.FakeScr([-1])                        # a start byte and nothing after it
        self.assertIsNone(dtui._character(scr, 0xC3))
        self.assertEqual(scr.ungets, [])
        scr = self.FakeScr([0x41])                      # a start byte and a byte that cannot follow it
        self.assertIsNone(dtui._character(scr, 0xC3))
        self.assertEqual(scr.ungets, [0x41])
        scr = self.FakeScr([0x80, 0x80])                # bytes that are no character at all
        self.assertIsNone(dtui._character(scr, 0xE0))
        self.assertEqual(scr.ungets, [0x80, 0x80])      # and they go back in order

    def test_an_interrupted_multibyte_sequence_restores_every_taken_byte(self):
        scr = self.FakeScr([0xB8, 120])                # E4 B8 ... then a key of its own
        self.assertIsNone(dtui._character(scr, 0xE4))
        self.assertEqual(scr.ungets, [120, 0xB8])       # stack order: the next read is 0xB8, then 120
        scr = self.FakeScr([0xB8, -1])                  # a timeout after one continuation byte
        self.assertIsNone(dtui._character(scr, 0xE4))
        self.assertEqual(scr.ungets, [0xB8])

    def test_a_stray_continuation_byte_is_dropped_rather_than_decoded(self):
        self.assertEqual(dtui._symbol(0x80), None)      # _loop only assembles from a start byte
        self.assertEqual(dtui._symbol(0xBF), None)
        self.assertEqual(dtui._symbol(10), "enter")     # and the keys it does name still stand
        self.assertEqual(dtui._symbol(ord("a")), "a")


class Cells(unittest.TestCase):
    """A terminal's grid counts cells, and a cell is not always a character: the layout measures in cells so
    that a model path, an alias or a log line in any script neither runs past the screen nor puts the
    caret beside the wrong character."""

    def test_a_wide_character_takes_two_cells_and_a_combining_mark_none(self):
        self.assertEqual(dtui._cells("abc"), 3)
        self.assertEqual(dtui._cells("中文"), 4)
        self.assertEqual(dtui._cells("e\u0301"), 1)          # e with an accent above it
        self.assertEqual(dtui._cells("\u00e9"), 1)           # the same accent precomposed
        self.assertEqual(dtui._cell_of("\u0301"), 0)

    def test_a_cut_keeps_whole_characters(self):
        self.assertEqual(dtui._cut("abc", 2), "ab")
        self.assertEqual(dtui._cut("中文", 3), "中")           # the second would not fit whole
        self.assertEqual(dtui._cut("abc", 0), "")
        self.assertEqual(dtui._cut("", 5), "")

    def test_an_edit_window_keeps_a_long_wide_ending_and_its_caret(self):
        text = "x" * 60 + "中"
        shown, caret = dtui._edit_window(text, 60, 14)
        self.assertEqual(shown, "x" * 12 + "中")
        self.assertEqual(caret, 12)
        self.assertEqual(_char_at(shown, caret), "中")
        shown, caret = dtui._edit_window(text, 61, 14)
        self.assertEqual(shown, "x" * 11 + "中")
        self.assertEqual(caret, 13)
        self.assertLessEqual(dtui._cells(shown), 14)

    def test_an_unbroken_token_is_split_without_losing_its_ending(self):
        for word in ("x" * 50, "模型" * 30):
            lines = dtui.Tui._words(word, 20)
            self.assertGreater(len(lines), 1)
            self.assertEqual("".join(lines), word)
            for line in lines:
                self.assertLessEqual(dtui._cells(line), 20)

    def test_drawing_advances_by_cells_not_characters(self):
        class Screen:
            def __init__(self):
                self.writes = []
            def getmaxyx(self):
                return 1, 10
            def erase(self):
                pass
            def addstr(self, y, x, text, attrs):
                self.writes.append((y, x, text))
            def refresh(self):
                pass
        class Frame:
            def frame(self, w, h):
                return [[("中", "text"), ("x", "text")]]
            def input_cursor(self, w, h):
                return None
        scr = Screen()
        dtui._draw(scr, Frame(), {})
        self.assertEqual(scr.writes, [(0, 0, "中"), (0, 2, "x")])

    def test_a_wide_value_never_reaches_past_the_screen(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        panel = Panel(Path(tmp.name))
        self.addCleanup(panel.close)
        t = sync_tui(panel)
        wide = "模型/路徑/very-long-name-that-goes-on.basalt"
        for page in dtui.PAGES:
            t._show_page(page)
            for w, h in ((40, 12), (80, 24), (120, 30), (200, 50)):
                t.values["model"] = wide
                t.values["alias"] = "模型" * 30
                for line in t.frame(w, h):
                    self.assertLessEqual(t._wide(line), w, f"{page} at {w}x{h}: {line!r}")

    def test_the_caret_stands_on_the_character_it_is_beside(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        panel = Panel(Path(tmp.name))
        self.addCleanup(panel.close)
        t = sync_tui(panel)
        # a caret inside a wide word, or among combining marks: the character under it is the one it stands on
        for text, pos in (("模型路径", 3), ("模型路径", 1), ("a\u0301b", 2), ("é\u0301中é中", 3), ("x" * 60, 40)):
            t.input_mode = {"title": "model", "text": text, "pos": pos}
            for w in (40, 80, 120, 200):
                rows, at = t._input_field(w)
                row = rows[-1]
                shown = row[-1][0]
                # where the words begin: everything on the row before them, in cells
                cell = at - sum(dtui._cells(text) for text, style in row if style != "input")
                self.assertLess(at, w, f"the caret left the screen at {w}")
                self.assertLess(cell, len(shown), f"the caret is past the words at {w}")
                self.assertEqual(_char_at(shown, cell), text[pos],
                                 f"{text[:12]!r} at {pos}, {w}: the caret is not on its character")

    def test_the_typed_character_reaches_the_form(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        panel = Panel(Path(tmp.name))
        self.addCleanup(panel.close)
        t = sync_tui(panel)
        focus_field(t, "settings", "alias")
        t.key("enter")
        for ch in "模型路径":
            t.key(ch)
        t.key("enter")
        self.assertEqual(t.values["alias"], "模型路径")
        self.assertIsNone(t.input_mode)


class Look(unittest.TestCase):
    """The frame's own language, and the two things the design must not cost a form: the focused row stays
    in sight on a page longer than the screen, and the caret stands on the character it is over."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_the_terminal_wears_the_page_s_own_tokens(self):
        """Every colour the screen uses is a token of serve/web/app.css, at that token's own value: the
        terminal's palette is a copy of the page's, not a design of its own."""
        css = (Path(__file__).resolve().parents[2] / "serve" / "web" / "app.css").read_text(encoding="utf-8")
        worn = 0
        for name, (token, hexv, _index) in dtui.PALETTE.items():
            if not token.startswith("--"):
                continue
            found = re.search(re.escape(token) + r":\s*(#[0-9A-Fa-f]{6})", css)
            self.assertIsNotNone(found, f"{name}: the page has no {token}")
            self.assertEqual(found.group(1).lower(), hexv.lower(), name)
            worn += 1
        self.assertGreaterEqual(worn, 10)

    def test_every_style_wears_a_colour_the_palette_knows(self):
        for name, (fg, bg, bold) in dtui.STYLES.items():
            self.assertIsInstance(bold, bool, name)
            for token in (fg, bg or "ground"):
                self.assertIn(token, dtui.IDX_OF, f"{name}: {token}")

    def test_the_frame_draws_nothing_the_screen_cannot_wear(self):
        """Every style the frame emits is one the colours know, on every page, at every width, with an
        overlay and an edit open -- a style that exists only in the frame would be drawn as nothing."""
        sizes = ((44, 14), (60, 20), (80, 24), (120, 30), (200, 50))
        for page in dtui.PAGES:
            self.t._show_page(page)
            for w, h in sizes:
                for line in self.t.frame(w, h):
                    for _text, style in line:
                        self.assertIn(style, dtui.STYLES, f"{page} {w}x{h}: {style}")
        self.t._show_page("main")
        self.t.key("?")
        for line in self.t.frame(120, 30):
            for _text, style in line:
                self.assertIn(style, dtui.STYLES)
        self.t.overlay = None
        self.t._show_page("settings")
        self.t.key("enter")
        for line in self.t.frame(120, 30):
            for _text, style in line:
                self.assertIn(style, dtui.STYLES)

    def test_the_ascii_marks_cover_every_mark_and_are_plain(self):
        """A screen that is not UTF-8 gets the ASCII set: the same marks under the same names, so nothing
        the frame asks for can be missing, and none of them can be drawn as a box."""
        self.assertEqual(set(dtui.MARKS_ASCII), set(dtui.MARKS_UNI))
        for mark in dtui.MARKS_ASCII.values():
            self.assertTrue(mark.isascii() and mark, mark)

    def test_a_page_longer_than_the_screen_keeps_the_focused_row_in_sight(self):
        self.t._show_page("settings")
        rows = self.t._focus_rows()
        self.assertGreater(len(rows), 12, "the test needs a page that does not fit")
        for _ in range(len(rows)):
            self.t.key("down")
            self.t.frame(80, 24)                 # the loop draws between keys, and scrolls from what it drew
        last = rows[-1][1]
        shown = "\n".join("".join(text for text, _ in line) for line in self.t.frame(80, 24))
        self.assertIn(dtui.Tui._label_text(last), shown)
        for _ in range(len(rows)):
            self.t.key("up")
            self.t.frame(80, 24)
        shown = "\n".join("".join(text for text, _ in line) for line in self.t.frame(80, 24))
        self.assertIn(dtui.Tui._label_text(rows[0][1]), shown)

    def test_the_caret_stands_on_the_character_it_is_over(self):
        text = "/models/a-very-long-model-file-name.basalt"
        self.t._show_page("settings")
        for moves in ("", "left", "home", "end"):
            self.t.focus["settings"] = 0
            self.t.key("enter")
            for ch in text:
                self.t.key(ch)
            for _ in range(3):
                self.t.key(moves)
            at = self.t.input_cursor(100, 28)
            self.assertIsNotNone(at)
            frame = self.t.frame(100, 28)
            self.assertTrue(0 <= at[1] < len(frame) and 0 <= at[0] < 100, at)
            over, offset, char = frame[at[1]], 0, None
            for seg, _style in over:
                if offset <= at[0] < offset + len(seg):
                    char = seg[at[0] - offset]
                    break
                offset += len(seg)
            pos = self.t.input_mode["pos"]
            self.assertEqual(char, text[pos] if pos < len(text) else " ", f"{moves!r}")
            self.t.key("esc")

    def test_a_log_line_longer_than_the_screen_is_folded_not_cut(self):
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "engine", "lvl": "info",
                            "msg": "the experts do not fit: " + "spilled to the SSD " * 12}])
        shown = "\n".join("".join(text for text, _ in line) for line in self.t.frame(80, 24))
        self.assertIn("spilled to the SSD", shown)
        self.assertNotIn("the experts do not fit: spilled to the SSD spilled to the SSD spilled",
                         shown.split("\n")[3] if len(shown.split("\n")) > 3 else "")


class Holds(unittest.TestCase):
    """What the screen must keep whatever the form holds, the panel answers, or the keys do. Every one of
    these was a way the terminal could break, and each is cheap to check without a display."""

    SIZES = [(w, h) for w in (40, 44, 60, 80, 100, 120, 160, 200) for h in (12, 16, 24, 30, 50)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = Panel(Path(self.tmp.name))
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def assert_fits(self, t: dtui.Tui, w: int, h: int, where: str) -> None:
        """Every row of the frame is the screen's width or less, has the height it asked for, and wears a
        style the palette knows."""
        lines = t.frame(w, h)
        self.assertEqual(len(lines), h, f"{where} at {w}x{h}: {len(lines)} rows")
        for i, line in enumerate(lines):
            wide = t._wide(line)
            self.assertLessEqual(wide, w, f"{where} at {w}x{h}, row {i} is {wide} wide: "
                                          f"{''.join(text for text, _ in line)!r}")
            for _text, style in line:
                self.assertIn(style, dtui.STYLES, f"{where} at {w}x{h}, row {i}: style {style!r}")

    def test_no_row_reaches_past_the_screen_on_any_page_at_any_size(self):
        for page in dtui.PAGES:
            self.t._show_page(page)
            for w, h in self.SIZES:
                self.assert_fits(self.t, w, h, page)

    def test_a_model_path_longer_than_the_screen_does_not_widen_anything(self):
        self.t._show_page("main")
        self.t.values["model"] = "/models/" + "pack-" * 60 + ".gguf"
        for w, h in self.SIZES:
            self.assert_fits(self.t, w, h, "the main page")
        # and the page still says what it will start with
        self.assertIn("pack-", frame_text(self.t, 200, 40))

    def test_the_note_takes_a_row_of_itself_rather_than_cutting_the_page(self):
        self.t.message = ("warn", "x" * 200)
        for w, h in self.SIZES:
            self.assert_fits(self.t, w, h, "the note")

    def test_every_overlay_stays_inside_the_screen_and_keeps_its_own_keys(self):
        for page in dtui.PAGES:
            self.t._show_page(page)
            for w, h in self.SIZES:
                self.t.overlay = {"kind": "help"}
                self.assert_fits(self.t, w, h, "the help")
                shown = frame_text(self.t, w, h)
                self.assertIn("the pages", shown, f"the help lost its keys at {w}x{h}")
                self.t.overlay = {"kind": "confirm", "text": "Delete the profile " + "very-long-name." * 20
                                                          + "? (y/n)", "on_yes": lambda: None}
                self.assert_fits(self.t, w, h, "the confirmation")
                self.assertIn("yes", frame_text(self.t, w, h), f"the confirmation lost its keys at {w}x{h}")
                self.t.overlay = {"kind": "picker", "title": "registered models",
                                  "items": [(f"model-{n}", f"model-{n}") for n in range(60)], "cursor": 0,
                                  "on_pick": lambda i: None, "allow_delete": True}
                self.assert_fits(self.t, w, h, "the picker")
                self.assertIn("Esc cancels", frame_text(self.t, w, h),
                              f"the picker lost its own keys at {w}x{h}")
            self.t.overlay = None

    def test_a_picker_keeps_the_cursor_visible_and_only_offers_delete_where_it_works(self):
        self.t.overlay = {"kind": "picker", "title": "models",
                          "items": [(f"model-{n}", f"model-{n}") for n in range(60)], "cursor": 59,
                          "on_pick": lambda i: None, "allow_delete": False}
        shown = frame_text(self.t, 40, 12)
        self.assertIn("model-59", shown)
        self.assertIn("Esc cancels", shown)
        self.assertNotIn("d deletes", shown)
        self.t.overlay = {"kind": "picker", "title": "empty", "items": [], "cursor": 0,
                          "on_pick": lambda i: None}
        self.t.key("down")
        self.assertEqual(self.t.overlay["cursor"], 0)

    def test_an_edit_asks_its_question_and_keeps_the_caret_on_its_character(self):
        for w, h in self.SIZES:
            self.t.input_mode = {"title": "export the config to (a .json path)",
                                 "text": "/models/" + "deep/" * 40 + "pack.gguf", "pos": 0,
                                 "on_done": lambda text: None}
            self.assert_fits(self.t, w, h, "the open edit")
            for pos in (0, 1, 7, 33, len(self.t.input_mode["text"])):
                self.t.input_mode["pos"] = pos
                at = self.t.input_cursor(w, h)
                self.assertIsNotNone(at)
                self.assertTrue(0 <= at[0] < w and 0 <= at[1] < h, f"{w}x{h} pos {pos}: {at}")
                lines = self.t.frame(w, h)
                over, offset, char = lines[at[1]], 0, None
                for text, _style in over:
                    if offset <= at[0] < offset + len(text):
                        char = text[at[0] - offset]
                        break
                    offset += len(text)
                self.assertEqual(char, self.t.input_mode["text"][pos]
                                 if pos < len(self.t.input_mode["text"]) else " ",
                                 f"{w}x{h} pos {pos}: the caret is over {char!r}")
            self.t.input_mode = None

    def test_a_key_that_means_nothing_to_a_field_is_not_a_crash(self):
        # three quarters of the form's fields offer no choices, and Left and Right are ordinary keys to
        # press on a form: they must do nothing, not end the terminal
        plain = [f for f in self.t.fields if f["type"] not in ("select", "tri")]
        self.assertGreater(len(plain), len(self.t.fields) // 2)
        self.t._show_page("settings")
        for stop in range(len(self.t._focus_rows())):
            self.t.focus["settings"] = stop
            for sym in ("left", "right"):
                self.t.key(sym)
        self.assertEqual(self.t.overlay, None)
        self.assertEqual(self.t.input_mode, None)

    def test_the_page_says_the_same_thing_when_it_is_laid_out_twice(self):
        # the scroll follows the focus; if it depended on the render before it, the page would creep a row
        # on every redraw and a test reading the frame would not read what the terminal was shown
        self.t.append_log([{"t": time.time(), "src": "engine", "lvl": "info", "msg": f"line {n}"}
                           for n in range(80)])
        for page in dtui.PAGES:
            self.t._show_page(page)
            for _ in range(6):
                self.t.key("down")
            for w, h in self.SIZES:
                first = [self.t._wide(line) for line in self.t.frame(w, h)]
                for _ in range(3):
                    self.assertEqual([self.t._wide(line) for line in self.t.frame(w, h)], first,
                                     f"{page} at {w}x{h} moved under a second look")

    def test_the_footer_rule_reaches_the_screen_s_edge(self):
        for w, h in ((40, 12), (80, 24), (120, 30)):
            lines = self.t.frame(w, h)
            rule = max((line for line in lines if line and line[0][0].strip() == ""),
                       key=lambda line: self.t._wide(line))
            self.assertGreaterEqual(self.t._wide(rule), w - 1,
                                    f"the rule is {self.t._wide(rule)} on a {w}-wide screen")

    def test_a_page_that_fits_keeps_its_last_row_and_gets_no_marker(self):
        # a marker is for a row left out of sight: one that stands over a page that fits pushes its own
        # last row off the screen and says there is more where there is none
        self.t._show_page("logs")
        for w, h in ((40, 12), (80, 24), (120, 30)):
            built = self.t._logs_content(w, h)
            self.assertLessEqual(len(built), h)
            window = self.t._window(w, h, built)
            self.assertEqual(len(window), len(built), f"logs at {w}x{h} lost a row to a marker")
            for line in window:
                self.assertNotIn(dtui.MARKS["down"], "".join(text for text, _ in line),
                                 f"a marker on a page that fits at {w}x{h}")

    def test_the_logs_page_keeps_saying_which_it_is_doing_at_any_width(self):
        # the following state is what changes under the user's hand, so it is the part kept when the
        # row is too short for the line count as well
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "engine", "lvl": "info", "msg": "up"}])
        for w, h in ((44, 16), (60, 20), (80, 24), (120, 30)):
            shown = "".join("".join(text for text, _ in line) for line in self.t.frame(w, h))
            self.assertIn("following", shown, f"the following state is gone at {w}x{h}")
        self.t.follow = False
        for w in (44, 80, 120):
            shown = "".join("".join(text for text, _ in line) for line in self.t.frame(w, 24))
            self.assertIn("scrolled back", shown, f"the scrolled-back state is gone at {w}")

    def test_a_banner_s_message_folds_and_says_what_it_could_not_show(self):
        # the page breaks a banner's words rather than clipping them, so no width loses the middle -- and a
        # message longer than the screen can spare says so in words rather than quietly ending
        msg = "the engine could not be found: install it or set its path in the settings page"
        self.t._say("err", msg)
        for w in (40, 44, 60, 80, 120):
            rows = self.t._banner_lines(w, 6)
            shown = "".join("".join(text for text, _ in row) for row in rows)
            for word in msg.split():
                self.assertIn(word, shown, f"the banner lost {word!r} at {w}")
            self.assertIn("Esc clears", shown)
            self.assertLessEqual(len(rows), 6)
            for row in rows:
                self.assertLessEqual(self.t._wide(row), w, f"the banner reached past {w}")
        # a message longer than the budget says how many rows of it are out of sight
        rows = self.t._banner_lines(40, 1)
        self.assertEqual(len(rows), 1)
        self.assertIn("more", "".join(text for text, _ in rows[0]))
        # An unbroken token is folded with the tail's width reserved: the visible prefix and the
        # omitted-row count describe the whole token, rather than clipping the visible row as well.
        self.t._say("err", "x" * 100)
        row = self.t._banner_lines(40, 1)[0]
        visible = next(text for text, _style in row if "x" in text).rstrip()
        tail = next(text for text, _style in row if "more" in text)
        omitted = int(re.search(r"(\d+) more", tail).group(1))
        room = 40 - self.t.GUT - 3 - len("Esc clears")
        folded = self.t._words("x" * 100, room - len(tail))
        self.assertEqual(len(visible), len(folded[0]))
        self.assertEqual(omitted, len(folded) - 1)

    def test_a_banner_never_costs_a_page_its_own_keys(self):
        # however long the message, the page's own keys stay on the screen
        self.t.port_warning = ("port 8080 is already in use -- another program holds it, quite possibly a "
                               "Basalt server that is running; the panel listens on 8099 instead.")
        self.t.message = ("err", "the engine could not be found: " + "install it or set its path " * 6)
        for page in dtui.PAGES:
            self.t._show_page(page)
            top = dtui.PAGE_KEYS[page][0][0]                 # the key the page is least willing to lose
            for w, h in ((40, 12), (44, 16), (60, 20), (80, 24), (120, 30), (200, 50)):
                lines = self.t.frame(w, h)
                self.assertEqual(len(lines), h, f"{page} at {w}x{h}: {len(lines)} rows")
                shown = "".join("".join(text for text, _ in line) for line in lines)
                self.assertIn(top, shown, f"the page lost its {top!r} key at {w}x{h}")

    def test_the_endpoint_is_shown_whever_the_panel_provides_it(self):
        # the panel decides when the endpoint belongs to a server that is or is becoming up
        self.t.state = {"state": "starting", "endpoint": "http://127.0.0.1:8080", "port": 8080}
        head = "".join(text for text, _ in self.t.frame(120, 30)[0])
        self.assertIn("http://127.0.0.1:8080", head)
        self.t.state = {"state": "stopped"}
        head = "".join(text for text, _ in self.t.frame(120, 30)[0])
        self.assertNotIn("http://", head)

    def test_a_group_is_dropped_by_its_priority_and_not_by_its_place(self):
        # _groups is handed priorities, not positions: the lowest goes first whatever place it holds
        row = self.t._groups(40, [("brand", "brand")],
                             [[("first-group", "dim")], [("second-group", "dim")],
                              [("third-group", "dim")]],
                             priority=[1, 3, 2])
        shown = "".join(text for text, _ in row)
        self.assertIn("second-group", shown, "the group with the highest priority must stay")
        self.assertIn("third-group", shown)
        self.assertNotIn("first-group", shown, "the group with the lowest priority must be the one gone")

    def test_a_profile_or_model_the_panel_could_not_name_does_not_end_the_terminal(self):
        self.t.profiles = [{"name": "qwen"}, "not a profile", {"size": 1}]
        self.t._pick_profile()
        self.assertIn(("qwen", "qwen"), self.t.overlay["items"])
        self.assertNotIn("not a profile", [item[0] for item in self.t.overlay["items"]])
        self.t.overlay = None
        self.t.models = [{"name": "m"}, {"path": "/x"}]
        self.t._pick_model()
        self.assertEqual([item[0] for item in self.t.overlay["items"]],
                         ["m", dtui.DETECT_FOLDER, dtui.NEW_MODEL])
        self.t.overlay = None
        self.t.models = [{"path": "/x"}]
        self.t._pick_model()
        self.assertEqual([item[0] for item in self.t.overlay["items"]],
                         [dtui.DETECT_FOLDER, dtui.NEW_MODEL])

    def test_a_profile_that_does_not_answer_with_a_config_is_said_aloud(self):
        self.t._profile_loaded("qwen", ["not", "a", "config"])
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("qwen", self.t.message[1])
        self.t._profile_loaded("qwen", {"version": 2, "models": [{}]})
        self.assertEqual(self.t.message[0], "ok")


class Answers(unittest.TestCase):
    """The panel is another program. Whatever it sends -- a refusal, an empty answer, one this terminal
    cannot read -- the terminal keeps running, keeps saying something, and never ends in a traceback."""

    class Odd:
        """A panel that answers in the ways a panel need not."""
        url = "http://127.0.0.1:1/"

        def __init__(self):
            import serve.controller as c
            self.fields_def = c.FIELD_DEFS
            self.state_answer = {"state": "loading"}
            self.metrics_answer = None

        def fields(self):
            return self.fields_def

        def defaults(self):
            return {"config": {"version": 2, "models": [{}]}}

        def profiles(self):
            return []

        def models(self):
            return {}

        def state(self):
            return self.state_answer

        def logs(self, after=0, limit=300):
            return {"lines": [{"msg": "a line"}], "last": "not a whole number"}

        def server_metrics(self):
            return self.metrics_answer

    def test_metrics_are_only_read_while_the_managed_server_is_ready(self):
        odd = self.Odd()
        t = dtui.Tui(odd, 46515)
        odd.metrics_answer = {"experts_map": {"tier": [0]}}
        self.assertIsNone(t._metrics_once({"state": "loading"}))
        self.assertEqual(t._metrics_once({"state": "ready"}), odd.metrics_answer)
        odd.metrics_answer = None
        self.assertIsNone(t._metrics_once({"state": "ready"}))

    def test_a_panel_that_sends_no_fields_is_a_refusal_and_not_a_traceback(self):
        t = dtui.Tui(self.Odd(), 46515)
        t.api.fields = lambda: {}
        with self.assertRaises(ApiError) as caught:
            t.bootstrap()
        self.assertIn("fields", str(caught.exception))

    def test_a_panel_that_sends_nothing_else_still_opens_the_form(self):
        t = dtui.Tui(self.Odd(), 46515)
        t.bootstrap()
        self.assertTrue(t.fields)
        t.page = "settings"
        for w, h in ((40, 12), (120, 30)):
            self.assertEqual(len(t.frame(w, h)), h)

    def test_the_poll_keeps_polling_when_the_panel_says_something_unreadable(self):
        # a poll thread that ends takes the state and the log with it, and the screen would sit there
        # looking alive while every number on it was stale
        odd = self.Odd()
        t = dtui.Tui(odd, 46515)
        t.bootstrap()
        t._poll_state = None
        odd.state_answer = {"state": "ready", "pid": 7}
        t._stop.clear()
        state, lines = t._poll_once()
        self.assertEqual(state["state"], "ready")
        self.assertEqual(lines, [{"msg": "a line"}])


@unittest.skipIf(os.name == "nt" or not hasattr(pty, "openpty"), "the smoke test needs a pty")
class PtySmoke(unittest.TestCase):
    """The real curses loop in a pty, against a panel of its own process: it draws, it takes keys, and it
    ends clean."""

    def test_the_terminal_draws_and_quits(self):
        import socket
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            root = Path(__file__).resolve().parents[2]
            proc = subprocess.Popen(
                [sys.executable, "-m", "serve.controller", "--port", str(port), "--data-dir", str(Path(d) / "data")],
                cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.addCleanup(lambda: (proc.poll() is None and proc.kill(), proc.wait(timeout=10)))
            end = time.time() + 20
            while time.time() < end:
                try:
                    import urllib.request
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1) as r:
                        r.read()
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                self.fail("the panel never came up")

            master, slave = pty.openpty()
            fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
            pid = os.fork()
            if pid == 0:                                             # the child: the TUI on the pty
                code = 1
                try:
                    os.setsid()
                    os.dup2(slave, 0)
                    os.dup2(slave, 1)
                    os.dup2(slave, 2)
                    os.close(master)
                    os.close(slave)
                    os.environ["TERM"] = "xterm-256color"
                    sys.path.insert(0, str(root))
                    from desktop.api import Api
                    from desktop.tui import run
                    code = run(Api(f"http://127.0.0.1:{port}"), port)
                except BaseException:
                    code = 1
                os._exit(code)
            os.close(slave)
            os.set_blocking(master, False)
            out = b""
            deadline = time.time() + 15
            status = None
            sent_settings = quit_sent = False
            try:
                while time.time() < deadline:
                    try:
                        chunk = os.read(master, 65536)
                        if chunk:
                            out += chunk
                    except (BlockingIOError, OSError):
                        pass
                    if not sent_settings and len(out) > 400:
                        os.write(master, b"2")                       # the Settings page
                        sent_settings = True
                    if sent_settings and not quit_sent and len(out) > 900:
                        os.write(master, b"\x1b[B\n")                # down, and the field's edit opens
                        os.write(master, b"\x1b")                    # Esc cancels it again
                        os.write(master, b"q")                       # quit: nothing runs, so it ends at once
                        quit_sent = True
                    try:
                        ended, st = os.waitpid(pid, os.WNOHANG)
                    except ChildProcessError:
                        break                                        # gone without our knowing
                    if ended:
                        status = st
                        break
                    time.sleep(0.05)
                if status is None:
                    try:
                        os.kill(pid, 9)
                        _, status = os.waitpid(pid, 0)
                    except (ProcessLookupError, ChildProcessError):
                        status = 0
                    self.fail("the TUI never ended")
            finally:
                os.close(master)
            text = out.decode("utf-8", "replace")
            self.assertIn("Basalt", text)
            self.assertIn("Controller", text)
            self.assertIn("Temperature", text)                       # the Settings page was drawn
            self.assertNotIn("Traceback", text)
            self.assertEqual(os.waitstatus_to_exitcode(status), 0)


@unittest.skipIf(os.name == "nt" or not hasattr(pty, "openpty"), "the launcher test needs a pty")
class LauncherTui(unittest.TestCase):
    """python3 -m desktop --tui: it attaches to a panel that already runs, or starts one as its daemon, and
    the terminal's own keys drive it; quitting leaves the panel on, like the window's contract."""

    ROOT = Path(__file__).resolve().parents[2]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def free_port(self):
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def run_launcher(self, port: int, extra_env=None):
        master, slave = pty.openpty()
        fcntl.ioctl(master, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        env = dict(os.environ, TERM="xterm-256color", **(extra_env or {}))
        child = subprocess.Popen([sys.executable, "-m", "desktop", "--tui", "--port", str(port)],
                                 cwd=str(self.ROOT), stdin=slave, stdout=slave, stderr=slave, env=env)
        os.close(slave)
        os.set_blocking(master, False)
        return master, child

    def read_until(self, master, needle: str, timeout: float = 20.0) -> bytes:
        out = b""
        end = time.time() + timeout
        while time.time() < end:
            try:
                chunk = os.read(master, 65536)
                if chunk:
                    out += chunk
                    if needle.encode() in out:
                        return out
            except (BlockingIOError, OSError):
                pass
            time.sleep(0.05)
        return out

    def wait_up(self, port: int, timeout: float = 20.0) -> bool:
        import urllib.request
        end = time.time() + timeout
        while time.time() < end:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1).read()
                return True
            except OSError:
                time.sleep(0.2)
        return False

    def page_up(self, port: int, timeout: float = 1.0) -> bool:
        """The page, not /api/state: a state request would reset the idle clock this check is watching."""
        import urllib.request
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=timeout).read()
            return True
        except OSError:
            return False

    def test_it_attaches_to_a_running_panel(self):
        port = self.free_port()
        # the panel of this source tree, as the launcher's own fallback starts it when no Basalt binary
        # is beside the tree -- the test is about attaching to a panel that already runs, whatever runs it
        proc = subprocess.Popen([sys.executable, "-m", "serve.controller", "--port", str(port),
                                 "--data-dir", str(Path(self.tmp.name) / "data")],
                                cwd=str(self.ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def cleanup():
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=10)
        self.addCleanup(cleanup)
        self.assertTrue(self.wait_up(port), "the test's own panel never came up")
        master, child = self.run_launcher(port)
        try:
            out = self.read_until(master, "Controller")
            os.write(master, b"q")
            self.assertEqual(child.wait(timeout=10), 0)
            text = out.decode("utf-8", "replace")
            self.assertIn("Basalt", text)
            self.assertNotIn("Traceback", text)
            self.assertIsNone(proc.poll())               # the panel was left alone
        finally:
            os.close(master)

    def test_it_starts_a_daemon_panel_and_ends_with_it_detached(self):
        port = self.free_port()
        xdg = Path(self.tmp.name) / "xdg"
        master, child = self.run_launcher(port, extra_env={"XDG_DATA_HOME": str(xdg), "BASALT_CTL_IDLE_S": "2"})
        try:
            out = self.read_until(master, "Controller", timeout=40)
            os.write(master, b"q")
            self.assertEqual(child.wait(timeout=10), 0)
            self.assertIn("Basalt", out.decode("utf-8", "replace"))
            # the daemon panel outlives the terminal, and ends itself once idle
            end = time.time() + 25
            while time.time() < end and self.page_up(port):
                time.sleep(0.5)
            self.assertFalse(self.page_up(port), "the idle daemon panel never ended itself")
        finally:
            os.close(master)
