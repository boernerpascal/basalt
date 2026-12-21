"""Regression tests for launcher startup validation and incompatible engine binaries."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from desktop import __main__ as dmain  # noqa: E402


class FakeProcess:
    def __init__(self, lines: list[str]):
        self.stdout = iter(lines)

    def kill(self):
        pass

    def wait(self):
        return 0


class LauncherStartup(unittest.TestCase):
    def test_an_engine_without_the_controller_subcommand_uses_the_source_panel(self):
        """An old binary's error can be followed by a long usage text; inspect all of its output for the fallback."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "bin").mkdir()
            engine = root / "bin" / ("basalt.exe" if dmain.os.name == "nt" else "basalt")
            engine.write_text("")
            port = 8081
            old = FakeProcess(["basalt: error: unknown argument: controller\n"]
                              + [f"usage line {i}\n" for i in range(8)])
            source = FakeProcess([f"[controller] listening on http://127.0.0.1:{port}/\n"])
            with mock.patch.object(dmain, "ROOT", root), \
                    mock.patch.object(dmain.subprocess, "Popen", side_effect=[old, source]) as popen:
                proc, got = dmain.start_panel(port)

            self.assertIs(proc, source)
            self.assertEqual(got, port)
            self.assertEqual(popen.call_count, 2)
            self.assertEqual(popen.call_args_list[0].args[0],
                             [str(engine), "controller", "--port", str(port), "--daemon"])
            self.assertEqual(popen.call_args_list[1].args[0],
                             [sys.executable, "-m", "serve.controller", "--port", str(port), "--daemon"])

    def test_tui_requirements_are_checked_before_starting_a_panel(self):
        """A non-terminal invocation must not leave a daemon panel behind before reporting its error."""
        stdin = mock.Mock()
        stdin.isatty.return_value = False
        with mock.patch.object(dmain.sys, "argv", ["desktop", "--tui"]), \
                mock.patch.object(dmain.sys, "stdin", stdin), \
                mock.patch.object(dmain, "probe", return_value=None), \
                mock.patch.object(dmain, "recorded_panel", return_value=None), \
                mock.patch.object(dmain, "start_panel", return_value=(mock.Mock(), 8080)) as start:
            with self.assertRaisesRegex(SystemExit, "needs a terminal"):
                dmain.main()
        start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
