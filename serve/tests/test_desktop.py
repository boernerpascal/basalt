"""The native window's parts that need no display: the form logic over configs, and the client of the panel's
API over a real loopback server."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from desktop import api as dapi  # noqa: E402
from desktop import forms  # noqa: E402
from serve.tests.test_controller import Panel, free_port, make_cfg  # noqa: E402

FIELDS = [
    {"key": "model", "where": "entry", "type": "text", "group": "model", "label": "Model file", "ph": "/p.basalt"},
    {"key": "max-context", "where": "engine", "type": "int", "group": "model", "label": "Max context"},
    {"key": "kv", "where": "engine", "type": "select", "group": "model", "label": "KV",
     "options": [["", "default"], ["int8", "int8"]]},
    {"key": "resident-experts", "where": "engine", "type": "tri", "group": "mem", "label": "Resident experts",
     "options": [["", "default"], ["true", "on"], ["false", "off"]]},
    {"key": "host", "where": "server", "type": "text", "group": "server", "label": "Host"},
    {"key": "port", "where": "server", "type": "int", "group": "server", "label": "Port"},
]


class FormLogic(unittest.TestCase):
    def test_read_value_entry_wins_and_omission_is_empty(self):
        cfg = {"version": 2, "models": [{"kv": "int8"}], "engine": {"kv": "fp16", "max-context": 512},
               "server": {"port": 8080}}
        kv = next(f for f in FIELDS if f["key"] == "kv")
        ctx = next(f for f in FIELDS if f["key"] == "max-context")
        self.assertEqual(forms.read_value(cfg, kv), "int8")
        self.assertEqual(forms.read_value(cfg, ctx), "512")
        cfg["engine"].pop("max-context")
        self.assertEqual(forms.read_value(cfg, ctx), "")

    def test_build_config_places_and_omits(self):
        base = {"version": 2, "models": [{"model": "/m.basalt", "kv": "int8"}], "engine": {"spec": 8},
                "server": {"port": 8080}}
        values = {"model": "/m.basalt", "max-context": "4096", "kv": "int8", "resident-experts": "true",
                  "host": "", "port": "9000"}
        cfg, errors = forms.build_config(base, FIELDS, values)
        self.assertEqual(errors, [])
        self.assertEqual(cfg["models"][0], {"model": "/m.basalt"})          # kv moved to its canonical section
        self.assertEqual(cfg["engine"], {"spec": 8, "kv": "int8", "max-context": 4096, "resident-experts": True})
        self.assertEqual(cfg["server"], {"port": 9000})                     # an empty host is omitted
        bad = dict(values, **{"max-context": "lots"})
        cfg2, errors2 = forms.build_config(base, FIELDS, bad)
        self.assertIn("whole number", errors2[0])

    def test_kept_and_placeholders(self):
        base = {"version": 2, "models": [{"model": "/m", "seed": 7}, {"model": "/n"}],
                "engine": {"stall-seconds": 90}, "server": {}}
        kept = forms.kept_entries(base, FIELDS)
        self.assertIn('models[0].seed = 7', kept)
        self.assertIn("engine.stall-seconds = 90", kept)
        self.assertTrue(any(k.startswith("models[1]: kept untouched") for k in kept))
        ph = forms.placeholders(FIELDS, {"sampling": {"max-context": None}})
        self.assertNotIn("max-context", ph)               # a null default says nothing
        pack = forms.placeholders([{"key": "top-p", "type": "float", "label": "Top-p", "ph": "1"}],
                                  {"sampling": {"top_p": 0.95}})
        self.assertEqual(pack["top-p"], "the model's: 0.95")
        cfg = {"version": 2, "models": [{}]}
        values = {f["key"]: "" for f in FIELDS}
        cfg2, _ = forms.build_config(None, FIELDS, values)
        self.assertEqual(cfg2["models"], [{}])

    def test_warnings(self):
        values = {"model": "/m", "vision": "dynamic", "max-context": "300000", "gpu": "0,1", "gpu-mode": "",
                  "host": "0.0.0.0", "port": "8080"}
        info = {"exists": True, "name": "pack", "size": 2 * 1024 ** 3, "arch": "x",
                "vision": {"projector": False, "engine_only": False}}
        warn = forms.field_warnings(values, info, 8080)
        self.assertEqual(warn["vision"][0], "err")
        self.assertEqual(warn["gpu-mode"][0], "err")
        self.assertEqual(warn["host"][0], "warn")
        self.assertEqual(warn["max-context"][0], "warn")
        self.assertEqual(warn["port"][0], "err")           # the panel's own port
        self.assertEqual(warn.get("model"), ("ok", "pack · x · 2.0 GiB"))
        quiet = forms.field_warnings({"model": "/m", "gpu": "0"}, None, 8081)
        self.assertEqual(quiet, {})


class ApiClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.client = dapi.Api(f"http://127.0.0.1:{self.panel.port}")

    def test_the_routes_the_window_uses(self):
        st = self.client.state()
        self.assertEqual(st["state"], "stopped")
        self.assertEqual([f["key"] for f in self.client.fields()][0], "model")
        self.assertIsNone(self.client.defaults()["config"])
        self.assertEqual(self.client.profiles(), [])
        cfg = make_cfg(str(self.dir / "m.basalt"), free_port())
        self.client.save_profile("p", cfg)
        self.assertEqual(self.client.load_profile("p")["models"][0]["model"], str(self.dir / "m.basalt"))
        with self.assertRaises(dapi.ApiError) as cm:
            self.client.start(make_cfg(str(self.dir / "gone.basalt"), free_port()), "p")
        self.assertIn("file not found", str(cm.exception))
        with self.assertRaises(dapi.ApiError) as cm:
            self.client.stop()
        self.assertEqual(cm.exception.status, 409)

    def test_the_window_follows_the_panel_when_it_moves(self):
        moved = free_port()
        r = self.client.panel_port(moved)
        self.assertTrue(r["moved"])
        end = time.time() + 5
        follow = None
        while time.time() < end:
            try:
                follow = dapi.Api(f"http://127.0.0.1:{moved}").state()
                break
            except dapi.ApiError:
                time.sleep(0.2)
        self.assertIsNotNone(follow, "the panel never answered on the port it moved to")
        with self.assertRaises(dapi.ApiError):
            self.client.state()
        socket.create_connection(("127.0.0.1", moved), timeout=2).close()


if __name__ == "__main__":
    unittest.main()