"""The control panel: profile names and the data dir, config import/export and preservation, validation with
Basalt's own errors, the managed server's lifecycle over a stand-in process, and the panel's guards.

The lifecycle tests stand a fake server (serve/tests/fixtures/fake_basalt.py) in for `basalt serve` through the
spawn argv, so no model and no GPU are needed; the HTTP tests drive the real handler over a loopback socket."""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve import controller as ctl  # noqa: E402
from serve import paths  # noqa: E402
from serve.config import read_config  # noqa: E402
from serve.util.logbuf import LogBuffer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FAKE = str(ROOT / "serve" / "tests" / "fixtures" / "fake_basalt.py")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(fn, what, timeout=15.0, step=0.1):
    """Poll fn() until it returns something truthy, or fail with what; the states move on their own clocks."""
    end = time.time() + timeout
    while time.time() < end:
        got = fn()
        if got:
            return got
        time.sleep(step)
    raise AssertionError(f"timed out waiting for {what}")


def make_cfg(model: str, port: int, load: float = 0.3, **entry) -> dict:
    cfg = {"version": 2, "models": [{"model": model, **entry}],
           "engine": {"fake-load-seconds": load}, "server": {"host": "127.0.0.1", "port": port}}
    return cfg


class Panel:
    """A controller and its HTTP server on a free loopback port, for the tests that drive the API."""

    def __init__(self, tmp: Path, engine_bin: str = "/nonexistent/basalt"):
        self.ctl = ctl.Controller("127.0.0.1", free_port(), tmp / "data", engine_bin)
        self.ctl.serve()

    @property
    def port(self) -> int:
        return self.ctl.port

    def request(self, method: str, path: str, body=None, headers=None) -> tuple[int, dict | str, http.client.HTTPResponse]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        head = {}
        if method != "GET":
            head["Content-Type"] = "application/json"      # the guard wants it on every mutation, DELETE included
        head.update(headers or {})
        data = json.dumps(body).encode() if body is not None else None
        conn.request(method, path, body=data, headers=head)
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        try:
            obj = json.loads(raw) if raw else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            obj = raw.decode("utf-8", "replace")
        return r.status, obj, r

    def close(self):
        self.ctl.shutdown()
        self.ctl.managed.stop_sync(grace=5)


class NamesAndDirs(unittest.TestCase):
    def test_profile_names(self):
        ok = ("profile", "my.profile-1_x", "A", "x" * 64)
        for name in ok:
            p = ctl.profile_path(Path("/tmp/data"), name)
            self.assertEqual(p, Path("/tmp/data/profiles") / f"{name}.json")
        bad = ("", "../evil", "a/b", "a\\b", ".hidden", "CON", "com1", "LPT9", "x" * 65, None, 7, "na me")
        for name in bad:
            with self.assertRaises(ValueError, msg=repr(name)):
                ctl.profile_path(Path("/tmp/data"), name)

    def test_data_dir_default(self):
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": "/xdg"}, clear=False):
            self.assertEqual(ctl.data_dir_of(None), Path("/xdg/basalt/controller"))
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": "/appdata"}, clear=False), mock.patch.object(paths, "WINDOWS", True):
            self.assertEqual(str(ctl.data_dir_of(None)), str(Path("/appdata/Basalt/controller")))
        self.assertEqual(ctl.data_dir_of("/given/dir"), Path("/given/dir"))

    def test_a_profile_with_a_hand_edited_models_block_does_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "data"
            (data / "profiles").mkdir(parents=True)
            (data / "profiles" / "hand-made.json").write_text(json.dumps(
                {"version": 2, "models": {"not": "a list"}, "server": {"port": 9999}}))
            (data / "profiles" / "fine.json").write_text(json.dumps(
                {"version": 2, "models": [{"model": "/m.basalt"}], "server": {"port": 8080}}))
            c = ctl.Controller("127.0.0.1", free_port(), data, "/nonexistent/basalt")
            by_name = {p["name"]: p for p in c.profiles()}
            self.assertIn("fine", by_name)
            self.assertEqual(by_name["fine"]["port"], 8080)
            # the hand-edited one does not crash the listing; it is listed, with no entry to read
            self.assertIn("hand-made", by_name)
            self.assertNotIn("error", by_name["hand-made"])

    def test_engine_bin_default(self):
        self.assertEqual(ctl.engine_bin_of("/given/bin"), "/given/bin")
        self.assertTrue(ctl.engine_bin_of(None).startswith(str(ROOT)))

    def test_the_engine_choice_is_remembered(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            # nothing remembered yet: the default beside serve/, and an unreadable memory is never fatal
            self.assertIsNone(ctl.remembered_engine_bin(data))
            self.assertEqual(ctl.resolve_engine_bin(None, data), ctl.engine_bin_of(None))
            ctl.engine_bin_remember_path(data).parent.mkdir(parents=True, exist_ok=True)
            ctl.engine_bin_remember_path(data).write_text("{not json", encoding="utf-8")
            self.assertIsNone(ctl.remembered_engine_bin(data))
            self.assertEqual(ctl.resolve_engine_bin(None, data), ctl.engine_bin_of(None))
            # a remembered choice stands in for the flag, and the flag stands over the memory
            ctl.remember_engine_bin(data, "/remembered/basalt")
            self.assertEqual(ctl.remembered_engine_bin(data), "/remembered/basalt")
            self.assertEqual(ctl.resolve_engine_bin(None, data), "/remembered/basalt")
            self.assertEqual(ctl.resolve_engine_bin("/given/bin", data), "/given/bin")
            # the memory is rewritten by the next given choice, and a data dir that cannot be written is only
            # a lost memory
            ctl.remember_engine_bin(data, "/newer/basalt")
            self.assertEqual(ctl.remembered_engine_bin(data), "/newer/basalt")
            ctl.remember_engine_bin(Path(tmp) / "no" / "such" / "dir", "/lost/basalt")
            self.assertEqual(ctl.remembered_engine_bin(data), "/newer/basalt")


class StartFixes(unittest.TestCase):
    """The fixes: a string port is what Basalt accepts and the panel must not refuse, a relative model path is
    made absolute against the panel's cwd before the run config is written, and the browser is aimed at the port
    the panel actually listens on."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.model = str(self.dir / "m.basalt")
        self.ctl = ctl.Controller("127.0.0.1", free_port(), self.dir / "data", "/nonexistent/basalt")
        self.spawn = [sys.executable, FAKE, "--config", "{config}"]
        self.addCleanup(lambda: self.ctl.managed.stop_sync(grace=5))

    def test_a_string_port_is_checked_and_starts(self):
        port = free_port()
        cfg = {"version": 2, "models": [{"model": self.model}],
              "engine": {"fake-load-seconds": 0.2},
              "server": {"host": "127.0.0.1", "port": str(port)}}
        self.assertEqual(ctl.validate_config(cfg, self.dir / "runs"), [])
        self.ctl.start(cfg, "t", spawn_argv=self.spawn)
        self.assertEqual(self.ctl.managed.port, port)

    def test_a_relative_model_path_is_made_absolute_before_the_run_config_is_written(self):
        (self.dir / "packs").mkdir()
        (self.dir / "packs" / "m.basalt").write_bytes(b"\x00" * 16)
        old_cwd = Path.cwd()
        os.chdir(self.dir)
        try:
            cfg = {"version": 2, "models": [{"model": "packs/m.basalt"}],
                   "engine": {"fake-load-seconds": 0.2},
                   "server": {"host": "127.0.0.1", "port": free_port()}}
            self.ctl.start(cfg, "t", spawn_argv=self.spawn)
            run = json.loads((self.dir / "data" / "runs" / "t.json").read_text(encoding="utf-8"))
            model = run["models"][0]["model"]
            self.assertTrue(Path(model).is_absolute(), model)
            self.assertEqual(model, str(self.dir / "packs" / "m.basalt"))
        finally:
            os.chdir(old_cwd)

    def test_the_saved_profile_holds_absolute_paths(self):
        old_cwd = Path.cwd()
        os.chdir(self.dir)
        try:
            cfg = {"version": 2, "models": [{"model": "m.basalt"}],
                   "server": {"host": "127.0.0.1", "port": free_port()}}
            self.ctl.save_profile("p", cfg)
            saved = json.loads((self.dir / "data" / "profiles" / "p.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["models"][0]["model"], str(self.dir / "m.basalt"))
        finally:
            os.chdir(old_cwd)

    def test_the_browser_opens_the_port_the_panel_actually_listens_on(self):
        opened = []
        with mock.patch("webbrowser.open", lambda url: opened.append(url)):
            ctl.open_browser("127.0.0.1", 8081)
        self.assertEqual(opened, ["http://127.0.0.1:8081/"])


class PathResolution(unittest.TestCase):
    def test_relative_paths_resolve_against_the_file(self):
        cfg = {"version": 2,
               "models": [{"model": "packs/m.basalt", "tokenizer": "tok"}],
               "server": {"image-dir": ["imgs"]}}
        notes = ctl.resolve_paths(cfg, Path("/base/dir"))
        self.assertEqual(cfg["models"][0]["model"], "/base/dir/packs/m.basalt")
        self.assertEqual(cfg["models"][0]["tokenizer"], "/base/dir/tok")
        self.assertEqual(cfg["server"]["image-dir"], ["/base/dir/imgs"])
        self.assertEqual(len(notes), 3)

    def test_absolute_and_home_paths_stay(self):
        cfg = {"version": 2, "models": [{"model": "/abs/m.basalt", "tokenizer": "~/tok"}]}
        ctl.resolve_paths(cfg, Path("/base"))
        self.assertEqual(cfg["models"][0]["model"], "/abs/m.basalt")
        self.assertTrue(cfg["models"][0]["tokenizer"].endswith("tok"))
        self.assertNotIn("~", cfg["models"][0]["tokenizer"])


class RoundTrip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "packs").mkdir()
        (self.dir / "packs" / "m.basalt").write_bytes(b"\x00" * 16)
        self.runs = self.dir / "runs"
        self.runs.mkdir()

    def test_import_edit_export_keeps_everything(self):
        """A v2 config with a relative model path and settings the form does not edit: import resolves the path,
        an edit changes only that field, and the export stays a valid config with the rest kept."""
        source = {"version": 2,
                  "models": [{"model": "packs/m.basalt", "alias": "qwen", "kv": "int8", "seed": 7,
                              "video-max-tokens": 12288}],
                  "engine": {"spec": 8, "prefill": "auto", "prompt-cache": 6, "stall-seconds": 90},
                  "server": {"host": "127.0.0.1", "port": 8080}}
        path = self.dir / "imported.json"
        path.write_text(json.dumps(source))
        cfg = ctl.read_json_file(path)
        ctl.resolve_paths(cfg, path.parent)
        self.assertEqual(ctl.validate_config(cfg, self.runs), [])
        self.assertEqual(cfg["models"][0]["model"], str(self.dir / "packs" / "m.basalt"))
        cfg["models"][0]["max-context"] = 65536               # the edit
        del cfg["models"][0]["alias"]
        out = self.dir / "elsewhere" / "exported.json"
        ctl.write_json_file(out, cfg)
        back = ctl.read_json_file(out)
        self.assertEqual(ctl.validate_config(back, self.runs), [])
        self.assertEqual(back["models"][0]["max-context"], 65536)
        self.assertNotIn("alias", back["models"][0])
        self.assertEqual(back["models"][0]["seed"], 7)         # kept, the form does not edit it
        self.assertEqual(back["models"][0]["video-max-tokens"], 12288)
        self.assertEqual(back["engine"]["spec"], 8)
        self.assertEqual(back["engine"]["stall-seconds"], 90)
        self.assertEqual(back["server"]["port"], 8080)
        self.assertEqual(back["models"][0]["model"], str(self.dir / "packs" / "m.basalt"))

    def test_unsafe_round_trips_are_refused(self):
        base = make_cfg(str(self.dir / "packs" / "m.basalt"), 8080)
        unknown_top = {**base, "tuning": 1}
        self.assertIn("unexpected key 'tuning'", ctl.validate_config(unknown_top, self.runs)[0])
        keyed = json.loads(json.dumps(base))
        keyed["server"]["api-key"] = "s3cret"
        self.assertIn("api-key", ctl.validate_config(keyed, self.runs)[0])
        old = {"version": 1, "models": [{"model": "m.basalt"}]}
        p = self.dir / "old.json"
        p.write_text(json.dumps(old))
        with self.assertRaises(ValueError) as cm:
            read_config(str(p))
        self.assertIn("upgrade", str(cm.exception))
        not_json = self.dir / "broken.json"
        not_json.write_text("{not json")
        with self.assertRaises(ValueError) as cm:
            ctl.read_json_file(not_json)
        self.assertIn("not valid JSON", str(cm.exception))
        with self.assertRaises(ValueError):
            ctl.read_json_file(self.dir / "missing.json")

    def test_export_writes_a_readable_file(self):
        cfg = make_cfg(str(self.dir / "packs" / "m.basalt"), 8080)
        out = self.dir / "out.json"
        ctl.write_json_file(out, cfg)
        self.assertEqual(ctl.read_json_file(out), cfg)
        with self.assertRaises(FileExistsError):
            ctl.write_json_file(out, cfg)
        ctl.write_json_file(out, cfg, overwrite=True)


class Validation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "runs").mkdir()
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.model = str(self.dir / "m.basalt")

    def test_a_run4_style_config_is_valid(self):
        cfg = {"version": 2,
               "models": [{"alias": "qwen4", "model": self.model, "gpu": "0", "kv": "int8",
                           "max-context": 131072, "max-running": 1, "vision": "dynamic",
                           "reasoning-budget-tokens": 131072, "reasoning-effort": "xhigh",
                           "thinking-loop-tokens": 1024, "temperature": 1.0, "top-p": 0.95,
                           "top-k": 20, "min-p": 0.0, "presence-penalty": 0.0, "repetition-penalty": 1.0}],
               "engine": {"resident-experts": True, "spec": 8, "prefill": "auto", "prompt-cache": 6,
                          "checkpoint-pool-mib": 2048, "vram-reserve-mib": 800, "ram-reserve-mib": 2048,
                          "conversation-cache-mib": 2048, "conversation-cache-slots": 4},
               "server": {"host": "127.0.0.1", "port": 8080}}
        self.assertEqual(ctl.validate_config(cfg, self.dir / "runs"), [])

    def test_a_mistral5_style_config_is_valid(self):
        """runm5.sh's settings (Mistral 5 Nano, run on its own engine) pass the panel's parser as they are."""
        cfg = {"version": 2,
               "models": [{"alias": "mistral-5-nano", "model": self.model, "gpu": "0", "kv": "fp8",
                           "max-context": 262144, "max-running": 1, "vision": "off", "reasoning-effort": "high",
                           "temperature": 1.0, "top-p": 1.0, "min-p": 0.005}],
               "engine": {"spec": 4, "ram-reserve-mib": 2048},
               "server": {"host": "127.0.0.1", "port": 8080}}
        self.assertEqual(ctl.validate_config(cfg, self.dir / "runs"), [])

    def test_model_info_of_an_architecture_the_server_does_not_know(self):
        """A pack of an architecture newer than this tree's server reads as a model file (name, arch, sampling),
        not as an error: a registered model's own engine runs it. Its vision is unknown (None)."""
        class Pack:
            sections = {"meta": None}

            def __init__(self, _path):
                pass

            def read(self, _name):
                return json.dumps({"name": "Mistral-5-Nano-Preview MXFP4",
                                   "gguf_kv": {"general.architecture": "mistral5"}}).encode()
        with mock.patch.object(ctl, "ModelFile", Pack):
            info = ctl.model_info(self.model)
        self.assertIsNone(info["error"])
        self.assertEqual(info["arch"], "mistral5")
        self.assertEqual(info["name"], "Mistral-5-Nano-Preview MXFP4")
        self.assertIsNone(info["vision"])

    def test_malformed_model_metadata_is_an_error_not_a_server_crash(self):
        class Pack:
            sections = {"meta": None}
            payload = b"[]"

            def __init__(self, _path):
                pass

            def read(self, _name):
                return self.payload

        for payload in (b"[]", b'{"gguf_kv": []}'):
            Pack.payload = payload
            with mock.patch.object(ctl, "ModelFile", Pack):
                info = ctl.model_info(self.model)
            self.assertIsNotNone(info["error"])
            self.assertIn("meta section", info["error"])

    def test_vision_choices_include_detected_gpus_without_changing_the_shared_definition(self):
        with mock.patch.object(ctl, "_gpu_numbers", return_value=[0, 2]):
            fields = ctl.form_fields()
        vision = next(f for f in fields if f["key"] == "vision")
        self.assertEqual(vision["type"], "select")
        self.assertEqual([value for value, _label in vision["options"][-2:]], ["0", "2"])
        shared = next(f for f in ctl.FIELD_DEFS if f["key"] == "vision")
        self.assertNotIn(["0", "GPU 0"], shared["options"])

    def test_basalts_own_errors_come_back(self):
        def err(**entry):
            return ctl.validate_config(make_cfg(self.model, 8080, **entry), self.dir / "runs")
        self.assertIn("expected 1..64", err(**{"max-running": 99})[0])
        self.assertIn("a number >= 0", err(**{"temperature": -1})[0])
        self.assertIn("top_p", err(**{"top-p": 1.5})[0])
        self.assertIn("vision", err(**{"vision": "bogus"})[0])
        self.assertIn("reasoning-effort", err(**{"reasoning-effort": "ultra"})[0])
        self.assertIn("whole number", err(**{"reasoning-budget-tokens": -1})[0])

    def test_model_file_problems(self):
        missing = ctl.validate_config(make_cfg(str(self.dir / "gone.basalt"), 8080), self.dir / "runs")
        self.assertIn("file not found", missing[0])
        dir_err = ctl.validate_config(make_cfg(str(self.dir), 8080), self.dir / "runs")
        self.assertIn("is a directory", dir_err[0])

    def test_gpu_rules(self):
        err = ctl.validate_config(make_cfg(self.model, 8080, gpu="0,1"), self.dir / "runs")
        self.assertIn("gpu-mode", err[0])
        ok = ctl.validate_config(make_cfg(self.model, 8080, gpu="0,1", **{"gpu-mode": "peer"}), self.dir / "runs")
        self.assertEqual(ok, [])
        one = ctl.validate_config(make_cfg(self.model, 8080, **{"gpu-mode": "peer"}), self.dir / "runs")
        self.assertIn("one card", one[0])

    def test_port_free(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.listen(1)
        self.addCleanup(s.close)
        self.assertFalse(ctl.port_free("127.0.0.1", port))
        self.assertTrue(ctl.port_free("127.0.0.1", free_port()))
        self.assertFalse(ctl.port_free("127.0.0.1", 0))
        self.assertFalse(ctl.port_free("127.0.0.1", "abc"))

    def test_model_info_reads_only_the_header(self):
        info = ctl.model_info(str(self.dir / "m.basalt"))
        self.assertTrue(info["exists"])
        self.assertIsNotNone(info["error"])          # not a .basalt file: the message says so
        dir_info = ctl.model_info(str(self.dir))
        self.assertTrue(dir_info["is_dir"])
        self.assertIn("not a model file", dir_info["error"])
        self.assertIn("not found", ctl.model_info(str(self.dir / "gone.basalt"))["error"])


@unittest.skipIf(os.name == "nt", "the stand-in ends through SIGTERM, which Windows does not deliver")
class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.model = str(self.dir / "m.basalt")
        self.ctl = ctl.Controller("127.0.0.1", free_port(), self.dir / "data", "/nonexistent/basalt")
        self.spawn = [sys.executable, FAKE, "--config", "{config}"]
        self.addCleanup(lambda: self.ctl.managed.stop_sync(grace=5))

    def start(self, load: float = 0.3, **entry):
        port = free_port()
        self.ctl.start(make_cfg(self.model, port, load=load, **entry), "t", spawn_argv=self.spawn)
        return port

    def wait_state(self, wanted, timeout=15.0):
        return wait_for(lambda: self.ctl.state()["state"] if self.ctl.state()["state"] in wanted else None,
                        f"state in {wanted}", timeout)

    def test_the_real_start_gets_the_scope_and_the_fake_never_does(self):
        run = self.dir / "x.json"
        self.assertEqual(ctl.serve_argv("/bin/basalt", run, self.spawn),
                         [sys.executable, FAKE, "--config", str(run)])
        prefix = ctl.scope_prefix()
        self.assertEqual(ctl.serve_argv("/bin/basalt", run, None),
                         prefix + ["/bin/basalt", "serve", "--config", str(run)])
        if prefix:                                   # linux with systemd-run: its own user scope
            self.assertEqual(prefix[:4], ["systemd-run", "--user", "--scope", "--quiet"])
            self.assertTrue(prefix[4].startswith("--unit=basalt-managed-"))

    def test_sweeping_stale_scopes_is_safe_when_there_are_none(self):
        ctl.sweep_stale_scopes()                    # no basalt-managed units in the tests: it must not raise

    def test_resetting_a_failed_scope_is_safe_when_there_is_none(self):
        # a scope systemd does not know is not an error, and a unit name that is not loaded must never
        # break the start that resets it: the reset runs before every scoped start, so it has to be a no-op
        # on the common case
        ctl._reset_failed_scope("basalt-managed-000000.scope")
        self.assertTrue(ctl.scope_prefix())         # the prefix still comes back whole after the reset

    def test_the_sweep_only_touches_scopes_of_controllers_that_are_gone(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"]).wait()
        units = (f"basalt-managed-{os.getpid()}.scope loaded active running\n"
                 f"basalt-managed-{dead}.scope inactive dead\n"
                 "basalt-qwen4.scope loaded active running\n"
                 "some-other.service inactive dead\n")
        self.assertEqual(ctl.stale_scope_units(units, os.getpid()),
                         [f"basalt-managed-{dead}.scope"] if sys.platform == "linux" else [])

    def test_a_daemon_panel_ends_only_when_idle_and_serverless(self):
        c = ctl.Controller("127.0.0.1", free_port(), self.dir / "d", "/nonexistent/basalt", daemon=True)
        c._last_poll = time.time()
        self.assertFalse(c._idle())                # stopped, but just asked for its state
        c._last_poll = time.time() - (ctl.IDLE_S + 1)
        self.assertTrue(c._idle())                 # stopped and quiet: a daemon panel ends here
        c.managed.state = "ready"
        self.assertFalse(c._idle())                # a server runs: never idle-end

    def test_start_reaches_ready_with_progress(self):
        port = self.start(load=2.5)
        self.wait_state({"loading"})
        st = self.ctl.state()
        self.assertIsNotNone(st["pid"])
        self.assertEqual(st["endpoint"], f"http://127.0.0.1:{port}/")
        self.assertEqual(st["running_config"]["server"]["port"], port)
        self.wait_state({"ready"})
        st = self.ctl.state()
        self.assertEqual(st["load"].get("model"), "fake")

    def test_double_start_is_refused(self):
        self.start()
        self.wait_state({"ready"})
        with self.assertRaises(RuntimeError):
            self.ctl.start(make_cfg(self.model, free_port()), "t", spawn_argv=self.spawn)

    def test_stop_then_start_again(self):
        port = self.start()
        self.wait_state({"ready"})
        self.assertEqual(self.ctl.stop(), "stopping")
        self.wait_state({"stopped", "failed"})
        st = self.ctl.state()
        self.assertEqual(st["state"], "stopped")
        self.assertEqual(st["exit_code"], 0)
        self.assertIsNone(st["pid"])
        self.ctl.start(make_cfg(self.model, free_port()), "t2", spawn_argv=self.spawn)
        self.wait_state({"ready"})

    def test_stop_when_nothing_runs(self):
        with self.assertRaises(RuntimeError):
            self.ctl.stop()

    def test_repeated_stop_is_refused(self):
        self.start()
        self.wait_state({"loading", "ready"})
        self.ctl.stop()
        with self.assertRaises(RuntimeError):
            self.ctl.stop()
        self.wait_state({"stopped"})

    def test_a_replaced_monitor_goes_quiet(self):
        """After a stop and a start, the monitor of the ended server must not write the new one's state."""
        self.start()
        self.wait_state({"ready"})
        self.ctl.stop()
        self.wait_state({"stopped"})
        self.ctl.start(make_cfg(self.model, free_port()), "t2", spawn_argv=self.spawn)
        seen = []
        for _ in range(30):
            seen.append(self.ctl.state()["state"])
            if "ready" in seen and "failed" not in seen:
                break
            time.sleep(0.1)
        self.assertNotIn("failed", seen)
        self.assertEqual(seen[-1], "ready")

    def test_a_server_that_ends_on_its_own_failed(self):
        port = free_port()
        cfg = make_cfg(self.model, port)
        cfg["engine"] = {"fake-exit-after": 1.0}
        self.ctl.start(cfg, "crash", spawn_argv=self.spawn)
        self.wait_state({"failed"})
        st = self.ctl.state()
        self.assertEqual(st["exit_code"], 3)
        self.assertIn("exit status 3", st["error"])

    def test_a_failed_spawn_leaves_nothing_running(self):
        """A spawn that fails is a failure, not a hang: the state must not stay "starting", which would keep
        the panel busy, refuse a stop and a second start alike (bugs.md #7)."""
        with self.assertRaises(OSError):
            self.ctl.start(make_cfg(self.model, free_port()), "t",
                           spawn_argv=["/nonexistent/definitely-not-a-binary"])
        m = self.ctl.managed
        self.assertEqual(m.state, "failed")
        self.assertFalse(m.busy())
        self.assertIsNone(m.proc)
        with self.assertRaises(RuntimeError):
            m.stop()
        self.ctl.start(make_cfg(self.model, free_port()), "t2", spawn_argv=self.spawn)
        self.wait_state({"loading", "ready"})

    def test_the_endpoint_goes_with_the_server(self):
        """The endpoint belongs to a server that is up: after a stop it is gone, and a page must not keep
        offering it (bugs.md #8)."""
        port = self.start()
        self.wait_state({"ready"})
        self.assertEqual(self.ctl.state()["endpoint"], f"http://127.0.0.1:{port}/")
        self.ctl.stop()
        self.wait_state({"stopped"})
        self.assertIsNone(self.ctl.state()["endpoint"])

    def test_a_failed_server_lets_the_daemon_panel_end(self):
        """A daemon panel whose server crashed has nothing to manage: it ends by itself like a stopped one
        (bugs.md #20)."""
        c = ctl.Controller("127.0.0.1", free_port(), self.dir / "d-failed", "/nonexistent/basalt", daemon=True)
        c._last_poll = time.time() - (ctl.IDLE_S + 1)
        c.managed.state = "failed"
        self.assertTrue(c._idle())

    def test_an_occupied_port_is_refused_and_left_alone(self):
        squatter = socket.socket()
        squatter.bind(("127.0.0.1", 0))
        port = squatter.getsockname()[1]
        squatter.listen(1)
        self.addCleanup(squatter.close)
        with self.assertRaises(ValueError) as cm:
            self.ctl.start(make_cfg(self.model, port), "t", spawn_argv=self.spawn)
        self.assertIn("already in use", str(cm.exception))
        self.assertIn("does not touch", str(cm.exception))
        probe = socket.create_connection(("127.0.0.1", port), timeout=2)   # still there, untouched
        probe.close()

    def test_the_controllers_own_port_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            self.ctl.start(make_cfg(self.model, self.ctl.port), "t", spawn_argv=self.spawn)
        self.assertIn("panel's own port", str(cm.exception))

    def test_the_missing_engine_binary_is_named(self):
        with self.assertRaises(ValueError) as cm:
            self.ctl.start(make_cfg(self.model, free_port()), "t")
        self.assertIn("engine binary is missing", str(cm.exception))

    def test_a_registered_model_runs_on_its_own_engine(self):
        """A registered model may name the engine binary that runs its pack (an architecture the panel's own
        engine lacks): a start of that pack, under any name, runs on it; saving the form again keeps it; ""
        clears it; a missing one is refused at registration and named at start."""
        engine = self.dir / "m5n" / "bin" / "basalt"
        engine.parent.mkdir(parents=True)
        engine.write_text("#!/bin/sh\n")
        other = self.dir / "other.basalt"
        other.write_bytes(b"\x00" * 16)
        self.ctl.register_model("Nano", make_cfg(self.model, 8080), engine_bin=str(engine))
        self.assertEqual(self.ctl.load_models()[0]["engine_bin"], str(engine))
        self.ctl.register_model("Nano", make_cfg(self.model, 8081))         # the form saved again: engine kept
        self.assertEqual(self.ctl.load_models()[0]["engine_bin"], str(engine))
        self.assertEqual(self.ctl.engine_for(make_cfg(self.model, 1)), str(engine))
        self.assertEqual(self.ctl.engine_for(make_cfg(str(other), 1)), "/nonexistent/basalt")
        self.assertEqual(self.ctl.engine_for({"version": 2, "models": [{}]}), "/nonexistent/basalt")
        with self.assertRaises(ValueError) as cm:
            self.ctl.register_model("Gone", make_cfg(self.model, 8080), engine_bin=str(self.dir / "nope"))
        self.assertIn("engine binary is missing", str(cm.exception))
        self.assertEqual([m["name"] for m in self.ctl.load_models()], ["Nano"])

        port = free_port()
        self.ctl.start(make_cfg(self.model, port), "any name", spawn_argv=self.spawn)
        wait_for(lambda: self.ctl.state()["state"] == "ready", "ready")
        st = self.ctl.state()
        self.assertEqual(st["engine_bin"], str(engine))                      # the running server's engine
        self.assertTrue(st["engine_bin_found"])
        self.ctl.managed.stop_sync(grace=5)
        self.assertEqual(self.ctl.state()["engine_bin"], "/nonexistent/basalt")   # stopped: the panel's own

        engine.unlink()
        with self.assertRaises(ValueError) as cm:
            self.ctl.start(make_cfg(self.model, free_port()), "t")
        self.assertIn(str(engine), str(cm.exception))
        self.assertIn("registered model's own engine", str(cm.exception))
        self.ctl.register_model("Nano", make_cfg(self.model, 8080), engine_bin="")   # cleared
        self.assertNotIn("engine_bin", self.ctl.load_models()[0])
        self.assertEqual(self.ctl.engine_for(make_cfg(self.model, 1)), "/nonexistent/basalt")

    def test_a_config_without_a_port_is_checked_against_basalt_s_default(self):
        """An omitted server port means Basalt's own default, 8080; the check must name that port, never None."""
        if ctl.port_free("127.0.0.1", 8080):
            squatter = socket.socket()
            squatter.bind(("127.0.0.1", 8080))
            squatter.listen(1)
            self.addCleanup(squatter.close)
        cfg = {"version": 2, "models": [{"model": self.model}], "engine": {},
               "server": {"host": "127.0.0.1"}}
        with self.assertRaises(ValueError) as cm:
            self.ctl.start(cfg, "t", spawn_argv=self.spawn)
        self.assertIn("port 8080", str(cm.exception))
        self.assertNotIn("None", str(cm.exception))

    def test_the_panel_records_its_address_and_clears_it(self):
        c = ctl.Controller("127.0.0.1", free_port(), self.dir / "addr", "/nonexistent/basalt")
        c.serve()
        addr = ctl.panel_addr_path(self.dir / "addr")
        self.assertEqual(json.loads(addr.read_text())["port"], c.port)
        self.assertEqual(json.loads(addr.read_text())["pid"], os.getpid())
        new = free_port()
        self.assertTrue(c.rebind_port(new))
        self.assertEqual(json.loads(addr.read_text())["port"], new)
        c.shutdown()
        self.assertFalse(addr.exists())

    def test_only_the_child_is_stopped(self):
        stranger = socket.socket()
        stranger.bind(("127.0.0.1", 0))
        sport = stranger.getsockname()[1]
        stranger.listen(1)
        self.addCleanup(stranger.close)
        self.start()
        self.wait_state({"ready"})
        self.ctl.stop()
        self.wait_state({"stopped"})
        probe = socket.create_connection(("127.0.0.1", sport), timeout=2)   # the stranger lives on
        probe.close()

    def test_the_childs_output_reaches_the_log(self):
        self.start()
        self.wait_state({"ready"})
        lines, _ = self.ctl.logs.since(0, 100)
        text = "\n".join(x["msg"] for x in lines)
        self.assertIn("fake:", text)
        self.ctl.stop()
        self.wait_state({"stopped"})
        lines, _ = self.ctl.logs.since(0, 200)
        self.assertIn("stopped", "\n".join(x["msg"] for x in lines))

    def test_the_log_is_bounded(self):
        buf = LogBuffer(capacity=50)
        buf.add("server", "\n".join(f"line {i}" for i in range(500)))
        lines, last = buf.since(0, 1000)
        self.assertLessEqual(len(lines), 50)
        self.assertEqual(last, 500)


class ModelDetection(unittest.TestCase):
    def test_folder_detection_preserves_existing_entries_and_uses_the_template(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "models"
            folder.mkdir()
            existing = folder / "existing.basalt"
            new = folder / "new.basalt"
            new2 = folder / "new2.basalt"
            bad = folder / "bad.basalt"
            for path in (existing, new, new2, bad):
                path.write_bytes(b"\x00" * 16)
            engine = root / "engine"
            engine.write_text("#!/bin/sh\n")
            c = ctl.Controller("127.0.0.1", free_port(), root / "data", "/nonexistent/basalt")
            c.register_model("Existing", make_cfg(str(existing), 8081), engine_bin=str(engine))

            def info(path):
                if path == str(bad):
                    return {"error": "bad header"}
                return {"error": None, "name": "Detected Pack"}

            template = make_cfg(str(existing), 8082, alias="template", **{"max-context": 123})
            with mock.patch.object(ctl, "model_info", side_effect=info):
                result = c.detect_models(str(folder), template)
            self.assertEqual(result["registered"], ["Detected Pack", "Detected Pack (2)"])
            self.assertEqual(result["skipped"], ["Existing"])
            self.assertEqual(len(result["errors"]), 1)
            models = {m["name"]: m for m in result["models"]}
            self.assertEqual(models["Existing"]["engine_bin"], str(engine))
            self.assertNotIn("engine_bin", models["Detected Pack"])
            entry = models["Detected Pack"]["config"]["models"][0]
            self.assertEqual(entry["model"], str(new))
            self.assertEqual(entry["alias"], "Detected Pack")
            self.assertEqual(entry["max-context"], 123)
            self.assertEqual(models["Detected Pack (2)"]["config"]["models"][0]["alias"], "Detected Pack (2)")
            # A second scan does not duplicate or overwrite the new entries.
            with mock.patch.object(ctl, "model_info", side_effect=info):
                again = c.detect_models(str(folder), template)
            self.assertEqual(again["registered"], [])
            self.assertEqual(set(again["skipped"]), {"Existing", "Detected Pack", "Detected Pack (2)"})
            self.assertEqual(len(again["models"]), 3)

    def test_a_bad_template_aborts_detection_before_writing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "models"
            folder.mkdir()
            pack = folder / "new.basalt"
            pack.write_bytes(b"\x00" * 16)
            c = ctl.Controller("127.0.0.1", free_port(), root / "data", "/nonexistent/basalt")
            with mock.patch.object(ctl, "model_info", return_value={"error": None, "name": "Pack"}):
                with self.assertRaises(ValueError):
                    c.detect_models(str(folder), make_cfg(str(pack), 8081, **{"max-running": 99}))
            self.assertEqual(c.load_models(), [])

    def test_default_engine_and_an_explicit_start_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            model = root / "m.basalt"
            model.write_bytes(b"\x00" * 16)
            default = root / "default-engine"
            override = root / "model-engine"
            default.write_text("#!/bin/sh\n")
            override.write_text("#!/bin/sh\n")
            c = ctl.Controller("127.0.0.1", free_port(), root / "data", "/nonexistent/basalt")
            self.assertEqual(c.set_engine_bin(str(default))["engine_bin"], str(default))
            self.assertEqual(json.loads((root / "data" / "engine-bin.json").read_text())["engine_bin"], str(default))
            self.assertEqual(c.engine_for(make_cfg(str(model), 8081)), str(default))
            self.assertEqual(c.engine_for(make_cfg(str(model), 8081), ""), str(default))
            self.assertEqual(c.engine_for(make_cfg(str(model), 8081), str(override)), str(override))
            with mock.patch.object(c.managed, "start") as start:
                c.start(make_cfg(str(model), free_port()), "test", engine_bin=str(override))
            self.assertEqual(start.call_args.kwargs["engine_bin"], str(override))
            with self.assertRaises(ValueError):
                c.set_engine_bin(str(root / "missing"))
            self.assertEqual(c.engine_info()["engine_bin"], str(default))
            self.assertEqual(c.set_engine_bin("")["engine_bin"], ctl.engine_bin_of(None))


class HttpGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.model = str(self.dir / "m.basalt")

    def test_metrics_are_proxied_for_the_ready_managed_server(self):
        code, _body, _ = self.panel.request("GET", "/api/metrics")
        self.assertEqual(code, 503)
        port = free_port()
        self.panel.ctl.start(make_cfg(self.model, port, load=0), "metrics",
                             spawn_argv=[sys.executable, FAKE, "--config", "{config}"])
        wait_for(lambda: self.panel.ctl.state()["state"] == "ready", "the fake server to become ready")
        code, body, _ = self.panel.request("GET", "/api/metrics")
        self.assertEqual(code, 200)
        self.assertEqual(body["experts_map"]["total"], 8)
        self.assertEqual(body["requests"][0]["hit_rate"], 0.89)

    def test_the_page_and_its_assets(self):
        code, body, r = self.panel.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", r.getheader("Content-Type"))
        self.assertIn("Controller", body if isinstance(body, str) else "")
        for path, ctype in (("/web/app.css", "text/css"), ("/web/controller.css", "text/css"),
                            ("/web/controller.js", "text/javascript"), ("/web/mark.svg", "image/svg+xml"),
                            ("/fonts/geist-latin-wght.woff2", "font/woff2")):
            code, _, r = self.panel.request("GET", path)
            self.assertEqual(code, 200, path)
            self.assertIn(ctype, r.getheader("Content-Type"))
        for path in ("/web/../secret", "/web/..%2fsecret", "/fonts/../app.css", "/web/nope.css"):
            code, _, _ = self.panel.request("GET", path)
            self.assertEqual(code, 404, path)

    def test_the_page_is_an_app_shell_with_every_setting_reachable(self):
        code, body, _ = self.panel.request("GET", "/")
        self.assertEqual(code, 200)
        for needle in ('data-page="overview"', 'data-page="model"', 'data-page="generation"',
                       'data-page="server"', 'data-page="advanced"', 'data-page="logs"',
                       'id="page-overview"', 'id="page-model"', 'id="page-generation"', 'id="page-server"',
                       'id="page-advanced"', 'id="page-logs"', 'class="tail ctl-sum"', 'id="portwarn"',
                       'id="start-t"', 'id="state-chip"', 'id="ov-rows"', 'id="ov-activity"',
                       'id="g-model"', 'id="g-sample"', 'id="g-server"', 'id="g-mem"', 'id="g-draft"',
                       'id="kept"', 'id="io-pop"', 'id="panel-port"', 'id="s-tab-note"', 'id="model-select"',
                       'id="reg-name"', 'href="#i-logs"'):
            self.assertIn(needle, body)
        self.assertNotIn(' style="', body)        # the page's CSP allows no inline styles, and none is used
        self.assertNotIn("<style", body)

    def test_no_framing_no_cors(self):
        _, _, r = self.panel.request("GET", "/api/state")
        self.assertEqual(r.getheader("X-Frame-Options"), "DENY")
        self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
        self.assertIn("frame-ancestors 'none'", r.getheader("Content-Security-Policy") or "")

    def test_a_rebinding_host_is_refused(self):
        code, _, _ = self.panel.request("GET", "/api/state", headers={"Host": "evil.example.com"})
        self.assertEqual(code, 403)
        code, _, _ = self.panel.request("GET", "/api/state", headers={"Host": f"localhost:{self.panel.port}"})
        self.assertEqual(code, 200)

    def test_mutations_need_json_and_this_pages_origin(self):
        code, _, _ = self.panel.request("POST", "/api/stop", body={}, headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        code, _, _ = self.panel.request("POST", "/api/stop", body={}, headers={"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, body, _ = self.panel.request("POST", "/api/stop", body={},
                                           headers={"Origin": f"http://127.0.0.1:{self.panel.port}"})
        self.assertEqual(code, 409)                       # same origin passes the guard; nothing runs
        code, _, _ = self.panel.request("POST", "/api/stop", body={})
        self.assertEqual(code, 409)                       # no origin at all (a local tool) passes too

    def test_profile_names_cannot_leave_the_directory(self):
        cfg = make_cfg(self.model, 8080)
        code, body, _ = self.panel.request("POST", "/api/profiles", body={"name": "../../evil", "config": cfg})
        self.assertEqual(code, 400)
        code, _, _ = self.panel.request("DELETE", "/api/profiles?name=../evil")
        self.assertEqual(code, 400)

    def test_save_load_delete_a_profile_over_http(self):
        cfg = make_cfg(self.model, 8080, alias="t")
        code, body, _ = self.panel.request("POST", "/api/profiles", body={"name": "p1", "config": cfg})
        self.assertEqual(code, 200)
        code, body, _ = self.panel.request("GET", "/api/profiles")
        self.assertEqual([p["name"] for p in body["profiles"]], ["p1"])
        code, body, _ = self.panel.request("GET", "/api/profile?name=p1")
        self.assertEqual(body["config"]["models"][0]["alias"], "t")
        code, _, _ = self.panel.request("DELETE", "/api/profiles?name=p1")
        self.assertEqual(code, 200)
        code, _, _ = self.panel.request("DELETE", "/api/profiles?name=p1")
        self.assertEqual(code, 404)

    def test_register_select_and_forget_a_model_over_http(self):
        cfg = make_cfg(self.model, 8080, alias="inkling2-mini")
        code, body, _ = self.panel.request("POST", "/api/models", body={"name": "Inkling 2 Mini", "config": cfg})
        self.assertEqual(code, 200)
        self.assertEqual([m["name"] for m in body["models"]], ["Inkling 2 Mini"])
        code, body, _ = self.panel.request("GET", "/api/models")
        self.assertEqual(body["models"][0]["config"]["models"][0]["alias"], "inkling2-mini")
        code, _, _ = self.panel.request("POST", "/api/models",
                                        body={"name": "Inkling 2 Mini", "config": make_cfg(self.model, 8081)})
        self.assertEqual(code, 200)
        code, body, _ = self.panel.request("GET", "/api/models")
        self.assertEqual([m["name"] for m in body["models"]], ["Inkling 2 Mini"])   # the same name replaces
        code, _, _ = self.panel.request("POST", "/api/models", body={"name": "x", "config": {"version": 1}})
        self.assertEqual(code, 400)
        code, _, _ = self.panel.request("POST", "/api/models", body={"name": "  ", "config": cfg})
        self.assertEqual(code, 400)
        code, _, _ = self.panel.request("DELETE", "/api/models?name=Inkling%202%20Mini")
        self.assertEqual(code, 200)
        code, body, _ = self.panel.request("GET", "/api/models")
        self.assertEqual(body["models"], [])
        code, _, _ = self.panel.request("DELETE", "/api/models?name=nope")
        self.assertEqual(code, 404)
        code, body, _ = self.panel.request("POST", "/api/models",
                                           body={"name": "Nano", "config": cfg, "engine_bin": self.model})
        self.assertEqual(code, 200)
        self.assertEqual(body["models"][0]["engine_bin"], self.model)     # any existing file stands in for a binary
        code, body, _ = self.panel.request("POST", "/api/models",
                                           body={"name": "Nano", "config": cfg, "engine_bin": 7})
        self.assertEqual(code, 400)

    def test_the_dropdown_is_seeded_from_the_machines_defaults_and_never_overwrites(self):
        seed = self.dir / "seed"
        seed.mkdir()
        write = json.dumps(make_cfg(self.model, 8080, alias="qwen4"))
        (seed / "defaults.json").write_text(write)
        c = ctl.Controller("127.0.0.1", free_port(), seed, "/nonexistent/basalt")
        c.seed_models()
        self.assertEqual([m["name"] for m in c.load_models()], ["qwen4"])
        c.register_model("Inkling 2 Mini", make_cfg(self.model, 8081))
        c.seed_models()                                   # what is registered is never overwritten
        self.assertEqual([m["name"] for m in c.load_models()], ["qwen4", "Inkling 2 Mini"])
        (seed / "models.json").unlink()
        (seed / "defaults.json").unlink()
        c.seed_models()
        self.assertEqual(c.load_models(), [])             # no defaults and no registry: nothing to seed

    def test_an_emptied_registry_seeds_again_from_the_defaults(self):
        """Forgetting every registered model leaves an existing but empty models.json; the defaults still
        seed the dropdown, or the starting page stays empty after a deliberate forget (bugs.md #22)."""
        seed = self.dir / "seed2"
        seed.mkdir()
        (seed / "defaults.json").write_text(json.dumps(make_cfg(self.model, 8080, alias="qwen4")))
        c = ctl.Controller("127.0.0.1", free_port(), seed, "/nonexistent/basalt")
        c.seed_models()
        self.assertEqual([m["name"] for m in c.load_models()], ["qwen4"])
        c.forget_model("qwen4")
        self.assertEqual(c.load_models(), [])
        self.assertTrue(c.models_path().exists())         # the registry file is there, but empty
        c.seed_models()
        self.assertEqual([m["name"] for m in c.load_models()], ["qwen4"])

    def test_save_refuses_a_config_basalt_will_not_take(self):
        bad = make_cfg(self.model, 8080)
        bad["models"][0]["max-running"] = 99
        code, body, _ = self.panel.request("POST", "/api/profiles", body={"name": "p1", "config": bad})
        self.assertEqual(code, 400)
        self.assertTrue(any("1..64" in e for e in body["errors"]))

    def test_import_over_http(self):
        source = {"version": 2, "models": [{"model": "m.basalt"}], "server": {"port": 8080}}
        p = self.dir / "in.json"
        p.write_text(json.dumps(source))
        code, body, _ = self.panel.request("POST", "/api/config/import", body={"path": str(p)})
        self.assertEqual(code, 200)
        self.assertEqual(body["config"]["models"][0]["model"], self.model)
        self.assertTrue(body["notes"])
        code, body, _ = self.panel.request("POST", "/api/config/import", body={"path": str(self.dir / "gone.json")})
        self.assertEqual(code, 400)
        code, _, _ = self.panel.request("POST", "/api/config/import", body={"path": ""})
        self.assertEqual(code, 400)

    def test_export_over_http(self):
        cfg = make_cfg(self.model, 8080)
        out = self.dir / "out" / "x.json"
        code, body, _ = self.panel.request("POST", "/api/config/export", body={"path": str(out), "config": cfg})
        self.assertEqual(code, 200)
        self.assertTrue(out.is_file())
        code, _, _ = self.panel.request("POST", "/api/config/export", body={"path": str(out), "config": cfg})
        self.assertEqual(code, 409)                       # exists; overwrite asks first
        code, _, _ = self.panel.request("POST", "/api/config/export", body={"path": str(out), "config": cfg,
                                                                            "overwrite": True})
        self.assertEqual(code, 200)
        code, _, _ = self.panel.request("POST", "/api/config/export", body={"path": str(out) + ".txt", "config": cfg})
        self.assertEqual(code, 400)                       # must end in .json

    def test_export_makes_relative_paths_absolute(self):
        """The exported config stands by itself: a form path typed relative resolves the way Basalt would
        resolve it against the panel's cwd, so the export never points at the wrong file (bugs.md #3)."""
        old_cwd = Path.cwd()
        os.chdir(self.dir)
        try:
            cfg = make_cfg("m.basalt", 8080)              # m.basalt sits in the cwd
            out = self.dir / "elsewhere" / "x.json"
            code, _, _ = self.panel.request("POST", "/api/config/export",
                                            body={"path": str(out), "config": cfg})
            self.assertEqual(code, 200)
            back = ctl.read_json_file(out)
            self.assertEqual(back["models"][0]["model"], str(self.dir / "m.basalt"))
        finally:
            os.chdir(old_cwd)

    def test_defaults_and_profiles_resolve_relative_paths(self):
        """Basalt resolves a config's relative paths against the config file's own directory: the panel does
        the same when it reads defaults.json and a profile, so the form shows what Basalt would use
        (bugs.md #4)."""
        (self.dir / "data" / "defaults.json").write_text(json.dumps(
            {"version": 2, "models": [{"model": "m.basalt"}], "server": {"port": 8080}}))
        code, body, _ = self.panel.request("GET", "/api/defaults")
        self.assertEqual(code, 200)
        self.assertEqual(body["config"]["models"][0]["model"], str(self.dir / "data" / "m.basalt"))
        profiles = self.dir / "data" / "profiles"
        (profiles / "rel.json").write_text(json.dumps(
            {"version": 2, "models": [{"model": "m.basalt"}], "server": {"port": 8080}}))
        code, body, _ = self.panel.request("GET", "/api/profile?name=rel")
        self.assertEqual(code, 200)
        self.assertEqual(body["config"]["models"][0]["model"], str(profiles / "m.basalt"))

    def test_malformed_defaults_are_refused_not_repaired(self):
        defaults = self.dir / "data" / "defaults.json"
        for cfg in (
                {"version": 2, "models": {"not": "a list"}},
                {"version": 2, "models": [{"model": str(self.model)}],
                 "server": {"port": 8080, "api-key": "s3cret"}},
                {"version": 2, "models": [{"model": str(self.model)}], "engine": ["not", "an", "object"]}):
            defaults.write_text(json.dumps(cfg))
            code, body, _ = self.panel.request("GET", "/api/defaults")
            self.assertEqual(code, 200)
            self.assertIsNone(body["config"])
            self.assertTrue(body["error"])

    def test_a_malformed_profile_is_refused_not_repaired(self):
        """A profile whose shape Basalt would refuse is refused at load, never handed to the form to be
        silently repaired and written back changed (bugs.md #5)."""
        profiles = self.dir / "data" / "profiles"
        (profiles / "bad.json").write_text(json.dumps(
            {"version": 2, "models": {"not": "a list"}, "server": {"port": 8080}}))
        (profiles / "key.json").write_text(json.dumps(
            {"version": 2, "models": [{"model": "/m.basalt"}], "server": {"port": 8080, "api-key": "s3cret"}}))
        (profiles / "shape.json").write_text(json.dumps(
            {"version": 2, "models": [{"model": "/m.basalt"}], "engine": ["not", "an", "object"]}))
        for name in ("bad", "key", "shape"):
            code, _, _ = self.panel.request("GET", f"/api/profile?name={name}")
            self.assertEqual(code, 404, name)

    def test_a_move_answers_only_once_the_panel_listens_on_the_new_port(self):
        """A "moved" is a move that happened: the answer goes out after the socket moved, so the page never
        reopens onto a port the panel failed to take (bugs.md #19)."""
        new = free_port()
        code, body, _ = self.panel.request("POST", "/api/panel-port", body={"port": new})
        self.assertEqual((code, body["moved"]), (200, True))
        conn = http.client.HTTPConnection("127.0.0.1", new, timeout=5)   # no waiting: it listens already
        conn.request("GET", "/api/state")
        r = conn.getresponse()
        r.read()
        conn.close()
        self.assertEqual(r.status, 200)
        self.assertEqual(self.panel.ctl.port, new)

    def test_start_over_http_validates_before_spawning(self):
        bad = make_cfg(self.model, free_port())
        bad["models"][0]["max-running"] = 99
        code, body, _ = self.panel.request("POST", "/api/start", body={"config": bad})
        self.assertEqual(code, 400)
        self.assertTrue(any("1..64" in e for e in body["errors"]))
        code, body, _ = self.panel.request("POST", "/api/start", body={"config": make_cfg(self.model, free_port())})
        self.assertEqual(code, 400)                       # the engine binary is missing
        self.assertTrue(any("engine binary is missing" in e for e in body["errors"]))
        code, _, _ = self.panel.request("POST", "/api/start", body={"config": "nonsense"})
        self.assertEqual(code, 400)

    def test_the_body_is_limited(self):
        code, _, _ = self.panel.request("POST", "/api/stop", body={"x": "y" * (70 << 10)})
        self.assertEqual(code, 400)

    def test_unknown_routes(self):
        code, _, _ = self.panel.request("GET", "/api/nope")
        self.assertEqual(code, 404)
        code, _, _ = self.panel.request("POST", "/api/nope", body={})
        self.assertEqual(code, 404)

    def test_a_garbage_log_cursor_is_a_400(self):
        code, body, _ = self.panel.request("GET", "/api/logs?after=banana&limit=lots")
        self.assertEqual(code, 400)
        code, body, _ = self.panel.request("GET", "/api/logs?after=1&limit=10")
        self.assertEqual(code, 200)

    def test_the_panel_moves_to_a_new_port(self):
        old = self.panel.port
        new = free_port()
        code, body, _ = self.panel.request("POST", "/api/panel-port", body={"port": new})
        self.assertEqual((code, body["moved"]), (200, True))
        end = time.time() + 5
        while time.time() < end:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", new, timeout=2)
                conn.request("GET", "/api/state")
                r = conn.getresponse()
                r.read()
                conn.close()
                if r.status == 200:
                    break
            except OSError:
                time.sleep(0.2)
        else:
            self.fail("the panel never answered on the new port")
        self.assertEqual(self.panel.ctl.port, new)
        with self.assertRaises(OSError):
            socket.create_connection(("127.0.0.1", old), timeout=2)

    def test_the_fields_and_the_defaults_over_http(self):
        code, body, _ = self.panel.request("GET", "/api/fields")
        self.assertEqual(code, 200)
        keys = [f["key"] for f in body["fields"]]
        self.assertEqual(keys[0], "model")
        self.assertIn("max-context", keys)
        self.assertIn("conversation-cache-disk-mib", keys)
        vision = next(f for f in body["fields"] if f["key"] == "vision")
        self.assertEqual(vision["type"], "select")
        self.assertTrue(all({"key", "where", "type", "group", "label"} <= set(f) for f in body["fields"]))
        code, body, _ = self.panel.request("GET", "/api/defaults")
        self.assertEqual((code, body["config"], body["error"]), (200, None, None))
        (self.dir / "data" / "defaults.json").write_text(json.dumps(make_cfg(self.model, 8080)))
        code, body, _ = self.panel.request("GET", "/api/defaults")
        self.assertEqual(body["config"]["models"][0]["model"], self.model)
        (self.dir / "data" / "defaults.json").write_text("{broken")
        code, body, _ = self.panel.request("GET", "/api/defaults")
        self.assertEqual(code, 200)
        self.assertIn("not valid JSON", body["error"])

    def test_a_taken_port_moves_the_panel_and_warns(self):
        squatter = socket.socket()
        squatter.bind(("127.0.0.1", 0))
        taken = squatter.getsockname()[1]
        squatter.listen(1)
        self.addCleanup(squatter.close)
        moved = ctl.Controller("127.0.0.1", taken, self.dir / "data2", "/nonexistent")
        warning = moved.serve()
        self.addCleanup(moved.shutdown)
        self.assertIn(str(taken), warning)                 # what took it and where the panel went
        self.assertGreater(moved.port, taken)              # a busy neighbour may take the first hop
        self.assertIn(str(moved.port), warning)
        self.assertEqual(moved.state()["port_warning"], warning)
        conn = http.client.HTTPConnection("127.0.0.1", moved.port, timeout=5)
        conn.request("GET", "/api/state")
        r = conn.getresponse()
        body = json.loads(r.read())
        conn.close()
        self.assertEqual(r.status, 200)
        self.assertEqual(body["port_warning"], warning)
        quiet = ctl.Controller("127.0.0.1", free_port(), self.dir / "data4", "/nonexistent")
        self.assertEqual(quiet.serve(), "")                # a free port asks for no warning
        quiet.shutdown()

    def test_the_warning_reaches_the_terminal_and_the_page(self):
        squatter = socket.socket()
        squatter.bind(("127.0.0.1", 0))
        taken = squatter.getsockname()[1]
        squatter.listen(1)
        self.addCleanup(squatter.close)
        proc = subprocess.Popen([sys.executable, "-m", "serve.controller", "--port", str(taken),
                                 "--data-dir", str(self.dir / "data5")],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(ROOT))

        def stop():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
        self.addCleanup(stop)
        line = proc.stdout.readline()
        self.assertIn(f"port {taken}", line)
        moved_port = int(line.split("listens on ", 1)[1].split()[0])   # where it landed, as it says it did
        self.assertGreater(moved_port, taken)
        end = time.time() + 10
        body = None
        while time.time() < end:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{moved_port}/api/state", timeout=2) as r:
                    body = json.loads(r.read())
                break
            except (OSError, ValueError):
                time.sleep(0.2)
        self.assertIsNotNone(body, "the panel never answered on the port it moved to")
        self.assertIn(str(taken), body["port_warning"])

    def test_the_panel_port_refusals(self):
        squatter = socket.socket()
        squatter.bind(("127.0.0.1", 0))
        taken = squatter.getsockname()[1]
        squatter.listen(1)
        self.addCleanup(squatter.close)
        code, _, _ = self.panel.request("POST", "/api/panel-port", body={"port": taken})
        self.assertEqual(code, 409)
        code, _, _ = self.panel.request("POST", "/api/panel-port", body={"port": "abc"})
        self.assertEqual(code, 400)
        code, _, _ = self.panel.request("POST", "/api/panel-port", body={},
                                        headers={"Content-Type": "text/plain"})
        self.assertEqual(code, 415)
        code, body, _ = self.panel.request("POST", "/api/panel-port", body={"port": self.panel.port})
        self.assertEqual((code, body["moved"]), (200, False))


if __name__ == "__main__":
    unittest.main()