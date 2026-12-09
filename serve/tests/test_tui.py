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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from desktop import tui as dtui  # noqa: E402
from desktop.api import Api  # noqa: E402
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
        self.assertEqual(t.page, "overview")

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

    def test_the_pages_carry_the_form_and_the_state(self):
        self.t._show_page("overview")
        text = frame_text(self.t)
        self.assertIn("Profile:", text)
        self.assertIn("Registered model:", text)
        self.assertIn("Stopped", text)
        self.t._show_page("model")
        self.assertIn("Model file", frame_text(self.t))
        self.t._show_page("generation")
        self.assertIn("Temperature", frame_text(self.t))
        self.t._show_page("server")
        text = frame_text(self.t)
        self.assertIn("Host", text)
        self.assertIn("Port", text)
        self.t._show_page("advanced")
        self.assertIn("VRAM reserve", frame_text(self.t))
        self.t._show_page("logs")
        self.assertIn("No output yet", frame_text(self.t))

    def test_a_small_terminal_says_so(self):
        self.assertIn("too small", frame_text(self.t, w=20, h=8))

    def test_the_summary_and_the_note_follow_the_form(self):
        self.t.values["model"] = "/models/pack.basalt"
        self.t.saved_json = self.t._canonical(self.t.base)     # as a save would leave it
        self.t.values["gpu"] = "0,1"
        text = frame_text(self.t)
        self.assertIn("model pack.basalt", text)
        self.assertIn("gpu 0,1", text)
        self.assertIn("http://127.0.0.1:8080/", text)
        self.assertIn("unsaved changes to this profile", text)

    def test_the_focused_fields_warning_shows(self):
        """The GPU warning Basalt's own check_gpu carries is visible on the focused field's line (bugs.md #15)."""
        focus_field(self.t, "model", "gpu-mode")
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
                          ((91, 67), "right"), ((91, 68), "left"), ((91, 72), "home"), ((91, 70), "end")):
            scr = self.FakeScr(list(seq))
            self.assertEqual(dtui._peek_arrow(scr), want, seq)
            self.assertEqual(scr.timeouts, [20, 200])

    def test_a_lone_esc_stands(self):
        scr = self.FakeScr([])
        self.assertEqual(dtui._peek_arrow(scr), "esc")

    def test_what_is_not_an_arrow_goes_back(self):
        scr = self.FakeScr([120])                       # Esc, then a key of its own
        self.assertEqual(dtui._peek_arrow(scr), "esc")
        self.assertEqual(scr.ungets, [120])
        scr = self.FakeScr([91, 120])                   # Esc [ then something that is not an arrow
        self.assertEqual(dtui._peek_arrow(scr), "esc")
        self.assertEqual(scr.ungets, [120, 91])         # the bytes come back in order


class Keys(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def test_tab_and_the_digits_move_between_the_pages(self):
        self.t.key("tab")
        self.assertEqual(self.t.page, "model")
        self.t.key("tab")
        self.assertEqual(self.t.page, "generation")
        self.t.key("6")
        self.assertEqual(self.t.page, "logs")
        self.t.key("1")
        self.assertEqual(self.t.page, "overview")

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

    def test_editing_a_field_takes_the_typed_words(self):
        focus_field(self.t, "model", "model")
        self.t.key("enter")
        self.assertIsNotNone(self.t.input_mode)
        for ch in "/tmp/x.basalt":
            self.t.key(ch)
        self.t.key("enter")
        self.assertEqual(self.t.values["model"], "/tmp/x.basalt")
        self.assertIsNone(self.t.input_mode)

    def test_esc_cancels_an_edit_and_clears_a_message(self):
        focus_field(self.t, "model", "model")
        self.t.key("enter")                            # the field's edit opens
        self.t.key("q")
        self.t.key("esc")
        self.assertIsNone(self.t.input_mode)
        self.assertEqual(self.t.values["model"], "")
        self.t._say("ok", "hello")
        self.t.key("esc")
        self.assertIsNone(self.t.message)

    def test_a_select_cycles_with_the_arrows(self):
        focus_field(self.t, "model", "kv")
        self.t.key("right")
        self.assertEqual(self.t.values["kv"], "fp16")
        self.t.key("right")
        self.t.key("left")
        self.assertEqual(self.t.values["kv"], "fp16")


class ProfilesAndModels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        (self.dir / "m.basalt").write_bytes(b"\x00" * 16)
        (self.dir / "other.basalt").write_bytes(b"\x00" * 16)
        self.panel = Panel(self.dir)
        self.addCleanup(self.panel.close)
        self.t = sync_tui(self.panel)

    def drain_all(self):
        for _ in range(5):
            self.t.drain()

    def test_save_load_delete_round_trip(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.t.values["alias"] = "rt"
        self.t.key("s")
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
        self.t.key("s")
        for ch in "no good":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "")
        self.assertIsNotNone(self.t.message)
        self.assertEqual(self.t.message[0], "err")

    def test_the_import_is_new_settings_and_not_the_selected_profile(self):
        """Importing while a profile is selected must not leave the import tied to it: a later Save would
        overwrite that profile (bugs.md #18)."""
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.t.key("s")
        for ch in "orig":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "orig")
        source = self.dir / "imported.json"
        source.write_text(json.dumps({"version": 2, "models": [{"model": str(self.dir / "other.basalt")}],
                                      "server": {"port": 8080}}))
        self.t.key("i")
        for ch in str(source):
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.profile_sel, "", "the import left the selected profile behind")
        self.assertEqual(self.t.name_entry, "imported")
        self.assertEqual(self.t.values["model"], str(self.dir / "other.basalt"))

    def test_the_model_picker_loads_a_registered_model(self):
        self.t.api.register_model("pack", make_cfg(str(self.dir / "m.basalt"), 8080, alias="reg"))
        self.t.models = self.t.api.models()["models"]
        act(self.t, "M")
        act(self.t, "enter")
        self.assertEqual(self.t.model_sel, "pack")
        self.assertEqual(self.t.values["alias"], "reg")
        self.assertEqual(self.t.values["model"], str(self.dir / "m.basalt"))

    def test_forgetting_needs_a_selection_and_says_so(self):
        act(self.t, "F")
        self.assertIsNone(self.t.overlay)
        self.assertEqual(self.t.message[0], "err")

    def test_start_without_a_model_names_the_gap(self):
        act(self.t, "g")
        self.assertEqual(self.t.message, ("err", "name the model file first"))

    def test_a_refused_save_says_so_instead_of_crashing(self):
        """Basalt refuses a config it will not take; the panel's words reach the message line -- the deferred
        error lambdas must not crash on the exception's unbinding after the except block."""
        self.t.values["model"] = str(self.dir / "m.basalt")
        self.t.values["max-running"] = "99"          # Basalt: expected 1..64
        self.t.key("s")
        for ch in "bad":
            self.t.key(ch)
        act(self.t, "enter")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("1..64", self.t.message[1])
        self.assertEqual(self.t.profile_sel, "")

    def test_a_refused_start_says_so(self):
        self.t.values["model"] = str(self.dir / "m.basalt")
        act(self.t, "g")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("engine binary is missing", self.t.message[1])
        self.assertFalse(self.t.busy)

    def test_stopping_nothing_says_so(self):
        act(self.t, "X")
        self.assertEqual(self.t.message[0], "err")
        self.assertIn("not running", self.t.message[1])
        self.assertFalse(self.t.busy)

    def test_a_clean_start_keeps_the_run_config(self):
        """The panel resolves the form's relative paths into the run config; the form keeps what it runs, so
        a clean start does not read as changed settings (bugs.md #9)."""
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
            sent_model = quit_sent = False
            try:
                while time.time() < deadline:
                    try:
                        chunk = os.read(master, 65536)
                        if chunk:
                            out += chunk
                    except (BlockingIOError, OSError):
                        pass
                    if not sent_model and len(out) > 400:
                        os.write(master, b"2")                       # the Model page
                        sent_model = True
                    if sent_model and not quit_sent and len(out) > 900:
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
            self.assertIn("Model file", text)                        # the Model page was drawn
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
        proc = subprocess.Popen([str(self.ROOT / "bin" / "basalt"), "controller", "--port", str(port),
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
        self.t._show_page("overview")
        self.t.key("?")
        for line in self.t.frame(120, 30):
            for _text, style in line:
                self.assertIn(style, dtui.STYLES)
        self.t.overlay = None
        self.t._show_page("model")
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
        self.t._show_page("advanced")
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
        for page in ("model", "generation", "server", "advanced"):
            for moves in ("", "left", "home", "end"):
                self.t._show_page(page)
                self.t.focus[page] = 0
                self.t.key("enter")
                for ch in text:
                    self.t.key(ch)
                for _ in range(3):
                    self.t.key(moves)
                at = self.t.input_cursor(100, 28)
                self.assertIsNotNone(at, page)
                frame = self.t.frame(100, 28)
                self.assertTrue(0 <= at[1] < len(frame) and 0 <= at[0] < 100, at)
                over, offset, char = frame[at[1]], 0, None
                for seg, _style in over:
                    if offset <= at[0] < offset + len(seg):
                        char = seg[at[0] - offset]
                        break
                    offset += len(seg)
                pos = self.t.input_mode["pos"]
                self.assertEqual(char, text[pos] if pos < len(text) else " ", f"{page} {moves!r}")
                self.t.key("esc")

    def test_a_log_line_longer_than_the_screen_is_folded_not_cut(self):
        self.t._show_page("logs")
        self.t.append_log([{"t": time.time(), "src": "engine", "lvl": "info",
                            "msg": "the experts do not fit: " + "spilled to the SSD " * 12}])
        shown = "\n".join("".join(text for text, _ in line) for line in self.t.frame(80, 24))
        self.assertIn("spilled to the SSD", shown)
        self.assertNotIn("the experts do not fit: spilled to the SSD spilled to the SSD spilled",
                         shown.split("\n")[3] if len(shown.split("\n")) > 3 else "")


if __name__ == "__main__":
    unittest.main()