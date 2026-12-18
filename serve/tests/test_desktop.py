"""The native window's parts that need no display: the form logic over configs, and the client of the panel's
API over a real loopback server."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from desktop import api as dapi  # noqa: E402
from desktop import forms  # noqa: E402
from desktop import __main__ as dmain  # noqa: E402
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

    def test_an_entry_field_reads_the_shared_engine(self):
        """A shared engine value an entry-section field would use is what the form shows: losing it from the
        form would lose it from the export (bugs.md #1)."""
        cfg = {"version": 2, "models": [{}], "engine": {"kv": "int8", "spec": 8}, "server": {"port": 8080}}
        kv = next(f for f in FIELDS if f["key"] == "kv")
        self.assertEqual(forms.read_value(cfg, kv), "int8")
        cfg["models"][0]["kv"] = "fp16"                       # the entry's own key still wins
        self.assertEqual(forms.read_value(cfg, kv), "fp16")
        cfg["engine"] = {"max-context": 512}
        ctx = next(f for f in FIELDS if f["key"] == "max-context")
        self.assertEqual(forms.read_value(cfg, ctx), "512")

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

    def test_invalid_values_are_refused_without_erasing_the_base(self):
        tri = next(f for f in FIELDS if f["key"] == "resident-experts")
        ctx = next(f for f in FIELDS if f["key"] == "max-context")
        base = {"version": 2, "models": [{}], "engine": {"resident-experts": "maybe", "max-context": 512}}
        values = {f["key"]: "" for f in (tri, ctx)}
        values.update({"resident-experts": "maybe", "max-context": "0x10"})
        cfg, errors = forms.build_config(base, [tri, ctx], values)
        self.assertEqual(cfg["engine"]["resident-experts"], "maybe")
        self.assertEqual(cfg["engine"]["max-context"], 512)
        self.assertEqual(len(errors), 2)
        values["max-context"] = "1e3"
        cfg, errors = forms.build_config(base, [tri, ctx], values)
        self.assertEqual(cfg["engine"]["max-context"], 512)
        self.assertTrue(any("whole number" in e for e in errors))

    def test_float_parsing_rejects_non_finite_and_hex_but_accepts_exponents(self):
        field = {"key": "temperature", "where": "entry", "type": "float", "label": "Temperature"}
        base = {"version": 2, "models": [{"temperature": 0.2}]}
        for raw in ("nan", "inf", "-Infinity", "0x10"):
            cfg, errors = forms.build_config(base, [field], {"temperature": raw})
            self.assertEqual(cfg["models"][0]["temperature"], 0.2, raw)
            self.assertEqual(len(errors), 1, raw)
        cfg, errors = forms.build_config(base, [field], {"temperature": "1e3"})
        self.assertEqual(errors, [])
        self.assertEqual(cfg["models"][0]["temperature"], 1000.0)

    def test_several_models_keep_their_sections(self):
        """With more than one model a form key keeps the section the file put it in: moving the first model's
        key into the shared engine would apply it to every other model, and moving a shared engine key into
        the first model would take its default away from them (bugs.md #2)."""
        base = {"version": 2,
                "models": [{"model": "/m.basalt", "max-context": 4096}, {"model": "/n.basalt"}],
                "engine": {"kv": "int8", "stall-seconds": 90},
                "server": {"port": 8080}}
        values = {"model": "/m.basalt", "max-context": "4096", "kv": "int8", "port": "8080"}
        cfg, errors = forms.build_config(base, FIELDS, values)
        self.assertEqual(errors, [])
        self.assertEqual(cfg["models"][0]["max-context"], 4096)             # stayed with the first model
        self.assertNotIn("max-context", cfg["engine"])                      # the engine kept no copy of it
        self.assertEqual(cfg["engine"]["kv"], "int8")                       # the shared value stayed shared
        self.assertEqual(cfg["engine"]["stall-seconds"], 90)                # a key the form does not edit
        self.assertEqual(cfg["models"][1], {"model": "/n.basalt"})          # the other model is untouched
        values2 = dict(values, **{"max-context": ""})                       # clearing it omits it from its section
        cfg2, _ = forms.build_config(base, FIELDS, values2)
        self.assertNotIn("max-context", cfg2["models"][0])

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

    def test_an_architecture_the_panel_does_not_know_gets_no_vision_verdict(self):
        """model_info reads vision None for an architecture newer than the panel's server (a registered model's
        own engine runs it): the form neither refuses its vision nor says its file has no projector."""
        info = {"exists": True, "name": "nano", "size": 55 * 1024 ** 3, "arch": "mistral5", "vision": None}
        warn = forms.field_warnings({"model": "/m", "vision": "dynamic", "gpu": "0"}, info, 8090)
        self.assertNotIn("vision", warn)
        self.assertEqual(warn["model"][0], "ok")

    def test_gpu_warnings_match_check_gpu(self):
        """The form warns of what Basalt's own check_gpu refuses, and of nothing else: gpu "all" leaves the
        card count to the engine (no warning), one card with a mode or with shares is refused, and pool
        refuses shares (bugs.md #15)."""
        from serve.engine.vision import check_gpu
        warn = forms.field_warnings({"model": "/m", "gpu": "all"}, None, 8080)
        self.assertNotIn("gpu-mode", warn)                 # check_gpu("all", None, None) accepts
        check_gpu("all", None, None)
        warn = forms.field_warnings({"model": "/m", "gpu": "0,1"}, None, 8080)
        self.assertEqual(warn["gpu-mode"][0], "err")
        self.assertIn("2 cards", warn["gpu-mode"][1])
        warn = forms.field_warnings({"model": "/m", "gpu": "0", "gpu-mode": "peer"}, None, 8080)
        self.assertEqual(warn["gpu-mode"][0], "err")
        self.assertIn("one card", warn["gpu-mode"][1])
        with self.assertRaises(ValueError):
            check_gpu("0", "peer", None)
        warn = forms.field_warnings({"model": "/m", "gpu": "0", "gpu-share": "3,1"}, None, 8080)
        self.assertEqual(warn["gpu-share"][0], "err")
        self.assertIn("one card", warn["gpu-share"][1])
        with self.assertRaises(ValueError):
            check_gpu("0", None, "3,1")
        warn = forms.field_warnings({"model": "/m", "gpu": "0,1", "gpu-mode": "peer", "gpu-share": "3,1"},
                                    None, 8080)
        self.assertNotIn("gpu-share", warn)                # two cards with shares: fine
        check_gpu("0,1", "peer", "3,1")
        warn = forms.field_warnings({"model": "/m", "gpu": "0,1", "gpu-mode": "pool", "gpu-share": "3,1"},
                                    None, 8080)
        self.assertEqual(warn["gpu-share"][0], "err")
        with self.assertRaises(ValueError):
            check_gpu("0,1", "pool", "3,1")


class ComboExtras(unittest.TestCase):
    def test_a_known_value_is_kept_as_is(self):
        options = [["", "default"], ["fp16", "fp16"], ["int8", "int8"]]
        values, extra = forms.combo_extras(options, "int8")
        self.assertEqual(values, ["", "fp16", "int8"])
        self.assertFalse(extra)

    def test_an_empty_value_adds_nothing(self):
        options = [["", "default"], ["fp16", "fp16"]]
        values, extra = forms.combo_extras(options, "")
        self.assertEqual(values, ["", "fp16"])
        self.assertFalse(extra)

    def test_an_out_of_list_value_stays_appended_at_the_end(self):
        options = [["", "default"], ["fp16", "fp16"], ["int8", "int8"]]
        values, extra = forms.combo_extras(options, "q8_0")
        self.assertEqual(values, ["", "fp16", "int8", "q8_0"])
        self.assertTrue(extra)


class UrlAndPath(unittest.TestCase):
    def test_url_host_brackets_ipv6_and_maps_wildcards(self):
        self.assertEqual(forms.url_host("::1"), "[::1]")
        self.assertEqual(forms.url_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(forms.url_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(forms.url_host("::"), "127.0.0.1")
        self.assertEqual(forms.url_host(""), "127.0.0.1")
        self.assertEqual(forms.url_host("[::1]"), "[::1]")

    def test_basename_takes_both_separators(self):
        self.assertEqual(forms.basename("/models/foo.basalt"), "foo.basalt")
        self.assertEqual(forms.basename(r"C:\models\foo.basalt"), "foo.basalt")
        self.assertEqual(forms.basename("foo.basalt"), "foo.basalt")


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

    def test_a_delete_reaches_the_panel_without_a_body(self):
        """The panel's guard wants a JSON content type on every mutation, DELETE included: a delete that
        carries no body must still carry the header, or the window's Delete and Forget refuse."""
        cfg = make_cfg(str(self.dir / "m.basalt"), free_port(), alias="t")
        self.client.save_profile("p", cfg)
        self.client.register_model("R", cfg)
        self.client.delete_profile("p")
        self.client.forget_model("R")
        self.assertEqual(self.client.profiles(), [])
        self.assertEqual(self.client.models()["models"], [])


class ProfileRows(unittest.TestCase):
    def test_the_rows_label_and_the_names_are_kept_apart(self):
        profiles = [{"name": "my profile", "alias": "qwen4", "model": "/x/y.qwen.basalt", "port": 8081},
                    {"name": "bare", "model": "/x/z.basalt"}]
        labels, names = forms.profile_rows(profiles)
        self.assertEqual(labels[0], "New settings (not saved)")
        self.assertEqual(names[0], "")
        self.assertEqual(names[1:], ["my profile", "bare"])
        self.assertEqual(labels[1], "my profile — qwen4:8081")
        self.assertEqual(labels[2], "bare — z.basalt:8080")


class WebLauncher(unittest.TestCase):
    """The --web launcher: attached, it opens the running panel and leaves it alone; a panel it starts dies with
    its launcher, as the window's does."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(__file__).resolve().parents[2]

    def run_web(self, port, timeout=40, **env_extra):
        env = dict(os.environ, BROWSER="/bin/true")        # never open a real browser in a test
        env.update({k: str(v) for k, v in env_extra.items()})
        return subprocess.run([sys.executable, "-m", "desktop", "--web", "--port", str(port)],
                              cwd=str(self.root), env=env, capture_output=True, text=True, timeout=timeout)

    def write_stub(self, body: str) -> Path:
        stub = Path(self.tmp.name) / "stub_engine"
        stub.write_text("#!/bin/sh\n" + body + "\n")
        stub.chmod(stub.stat().st_mode | 0o111)
        return stub

    def wait_up(self, port):
        end = time.time() + 20
        while time.time() < end and dmain.probe(f"http://127.0.0.1:{port}/api/state") is None:
            time.sleep(0.3)
        return dmain.probe(f"http://127.0.0.1:{port}/api/state") is not None

    def test_the_launcher_shows_what_the_panel_said(self):
        """A panel that refuses to start is a cause the user can act on; the launcher must pass its own
        words on instead of a generic guess."""
        root = Path(self.tmp.name) / "fakeroot"
        (root / "bin").mkdir(parents=True)
        stub = root / "bin" / "basalt"
        stub.write_text("#!/bin/sh\necho '[controller] error: Python 3.12 or newer is required'\nexit 2\n")
        stub.chmod(stub.stat().st_mode | 0o111)
        with mock.patch.object(dmain, "ROOT", root):
            with self.assertRaises(SystemExit) as cm:
                dmain.start_panel(free_port())
        self.assertIn("Python 3.12 or newer is required", str(cm.exception))

    def test_the_launcher_reads_the_port_the_panel_says_it_listens_on(self):
        """The panel may move off the asked port; the launcher takes the port from its own words, IPv4 or a
        bracketed IPv6 host."""
        port = free_port()
        root = Path(self.tmp.name) / "fakeroot2"
        (root / "bin").mkdir(parents=True)
        stub = root / "bin" / "basalt"
        stub.write_text(f"#!/bin/sh\necho '[controller] listening on http://127.0.0.1:{port}/'\nsleep 5\n")
        stub.chmod(stub.stat().st_mode | 0o111)
        with mock.patch.object(dmain, "ROOT", root):
            proc, got = dmain.start_panel(port)
        self.addCleanup(lambda: (proc.kill(), proc.wait()))
        self.assertEqual(got, port)
        m = dmain.LISTENING.search("[controller] listening on http://[::1]:8081/")
        self.assertEqual(m.group(1), "8081")

    def test_without_a_binary_beside_it_the_launcher_runs_the_panel_itself(self):
        """No Basalt binary beside the source tree: the panel is this source tree's own code, run by this
        interpreter; the engine it starts is --engine-bin's, or the one a past start remembered."""
        root = Path(self.tmp.name) / "fakeroot3"          # no bin/ at all
        root.mkdir(parents=True)
        port = free_port()
        proc = mock.Mock()
        proc.stdout = iter([f"[controller] listening on http://127.0.0.1:{port}/\n"])
        with mock.patch.object(dmain, "ROOT", root), \
                mock.patch.object(dmain.subprocess, "Popen", return_value=proc) as popen:
            got_proc, got = dmain.start_panel(port)
        self.assertIs(got_proc, proc)
        self.assertEqual(got, port)
        self.assertEqual(popen.call_args.args[0],
                         [sys.executable, "-m", "serve.controller", "--port", str(port), "--daemon"])

    def test_a_later_window_finds_the_daemon_panel_of_this_pc(self):
        """A daemon panel that moved off the port asked for stays findable through the address it leaves in
        the data dir: a later window attaches instead of starting a second panel beside the first."""
        xdg = Path(self.tmp.name) / "xdg"
        data = xdg / "basalt" / "controller"
        data.mkdir(parents=True)
        cport = free_port()
        from serve import controller as ctl
        c = ctl.Controller("127.0.0.1", cport, data, "/nonexistent/basalt")
        c.serve()
        self.addCleanup(lambda: (c.shutdown(), c.managed.stop_sync(grace=5)))
        marker = Path(self.tmp.name) / "started"
        stub = self.write_stub(f"touch {marker}")
        held = socket.socket()                             # bound and never answered: the launcher finds
        held.bind(("127.0.0.1", 0))                        # nothing there and starts no panel beside the
        self.addCleanup(held.close)                        # recorded one
        free = held.getsockname()[1]
        r = subprocess.run([sys.executable, "-m", "desktop", "--web", "--port", str(free),
                            "--engine-bin", str(stub)],
                           cwd=str(self.root), env=dict(os.environ, BROWSER="/bin/true", XDG_DATA_HOME=str(xdg)),
                           capture_output=True, text=True, timeout=40)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"http://127.0.0.1:{cport}", r.stdout)
        self.assertFalse(marker.exists(), "a second panel was started beside the recorded one")

    def test_web_attaches_and_leaves_the_panel_alone(self):
        port = free_port()
        # the panel of this source tree, as the launcher's own fallback starts it when no Basalt binary
        # is beside the tree -- the test is about attaching to a panel that already runs, whatever runs it
        ctl = subprocess.Popen([sys.executable, "-m", "serve.controller", "--port", str(port),
                                "--data-dir", str(Path(self.tmp.name) / "d")],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(self.root))

        def cleanup():
            if ctl.poll() is None:
                ctl.terminate()
                ctl.wait(timeout=10)
        self.addCleanup(cleanup)
        self.assertTrue(self.wait_up(port), "the test's own panel never came up")
        r = self.run_web(port, XDG_DATA_HOME=str(Path(self.tmp.name) / "xdg"))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIsNone(ctl.poll())                      # the running panel was not touched

    def test_a_panel_web_started_stays_after_its_launcher_and_ends_when_idle(self):
        port = free_port()
        env = dict(os.environ, BROWSER="/bin/true", BASALT_CTL_IDLE_S="2",
                   XDG_DATA_HOME=str(Path(self.tmp.name) / "xdg"))
        proc = subprocess.Popen([sys.executable, "-m", "desktop", "--web", "--port", str(port)],
                                cwd=str(self.root), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        proc.wait(timeout=30)                       # the launcher leaves at once: the panel is a daemon now
        end = time.time() + 20
        while time.time() < end and not self._up(port):
            time.sleep(0.3)
        self.assertTrue(self._up(port), "the daemon panel never came up")
        end = time.time() + 20                      # no server and no state requests: the daemon ends itself
        while time.time() < end and self._up(port):
            time.sleep(0.5)
        self.assertFalse(self._up(port), "the idle daemon panel never ended itself")

    @staticmethod
    def _up(port):
        try:                                        # the page, not /api/state: a state request would reset the
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)   # idle clock this very test reads
            return True
        except OSError:
            return False


if __name__ == "__main__":
    unittest.main()