"""Prototype checks for the full-screen honeycomb expert-map layout."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from desktop.api import Api
from desktop.tui import STYLES, Tui, _cells, _expert_split, _honeycomb_grid, _speed_figures
from serve.tests.test_controller import Panel


def make_tui(panel: Panel) -> Tui:
    t = Tui(Api(f"http://127.0.0.1:{panel.port}"), panel.port)
    t._spawn = lambda fn: fn()
    t.bootstrap()
    return t


def text_of(line: list) -> str:
    return "".join(text for text, _style in line)


class HoneycombMap(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.panel = Panel(Path(self.tmp.name))
        self.addCleanup(self.panel.close)
        self.t = make_tui(self.panel)
        self.t.state = {"state": "ready"}
        self.t.server_metrics = {
            "engine": {}, "requests": [],
            "experts_map": {"total": 200, "tier": [0] * 200,
                            "routed": [0] * 200, "recent": [0] * 200},
        }

    @staticmethod
    def map_rows(lines: list) -> list:
        return [line for line in lines if any(text == "V" for text, _style in line)]

    @staticmethod
    def left_of(row: list) -> int:
        first = next(i for i, (text, _style) in enumerate(row) if text == "V")
        return sum(_cells(text) for text, _style in row[:first])

    def test_expert_shares_are_clamped_and_large_weights_do_not_overflow(self):
        self.t.server_metrics = {
            "engine": {"expert_slots": 4, "expert_total": 8,
                       "spill": {"experts": 2, "bytes": 1024 ** 3}},
            "requests": [{"hit_rate": 1.2, "pcie_share": -1, "ssd_share": 2}],
            "experts_map": None,
        }
        text = "\n".join(text_of(line) for line in self.t._expert_content(100, max_rows=5))
        self.assertIn("100.0% VRAM", text)
        self.assertIn("Over PCIe 0.0%", text)
        self.assertIn("SSD 100.0%", text)
        self.assertNotIn("120.0% VRAM", text)
        self.assertEqual(_expert_split([0, 2, 3], [1e308, 1e308, 0], 4), [0, 0, 2, 2])

    def test_dense_zero_host_weight_is_still_a_weights_map(self):
        self.t.server_metrics = {
            "engine": {"host_weight_bytes": 0, "gpu_weight_bytes": 2 * 1024 ** 3,
                       "host_embedding_bytes": 0, "host_vision_bytes": 0},
            "requests": [], "experts_map": None,
        }
        text = "\n".join(text_of(line) for line in self.t._expert_content(100, max_rows=5))
        self.assertIn("Weights", text)
        self.assertNotIn("no expert lookup data yet", text)

    def test_tiny_prompt_duration_does_not_crash_speed_fallback(self):
        metrics = {"live": {"state": "idle"}, "requests": [
            {"prompt_tokens": 1000, "reused": 0, "prompt_ms": 5e-324},
        ]}
        figures = _speed_figures(metrics)
        self.assertIsNone(figures["prefill"])

    def test_speed_figures_prefer_live_values_and_use_request_fallbacks(self):
        metrics = {
            "live": {"state": "generating", "tok_s": 123.4, "prefill_tok_s_mean": 9999},
            "requests": [{"decode_tok_s": 100.0, "prompt_tokens": 1000, "reused": 0, "prompt_ms": 1000}],
        }
        figures = _speed_figures(metrics)
        self.assertEqual((figures["decode"], figures["decode_note"]), (123.4, "live"))
        self.assertEqual((figures["prefill"], figures["prefill_note"]), (1000.0, "last request"))
        metrics["live"] = {"state": "reading", "tok_s": None, "prefill_tok_s_mean": 4500}
        figures = _speed_figures(metrics)
        self.assertEqual((figures["decode"], figures["decode_note"]), (100.0, "last request"))
        self.assertEqual((figures["prefill"], figures["prefill_note"]), (4500, "live"))

    def test_speed_figures_skip_short_reads_and_label_older_reads(self):
        metrics = {
            "live": {"state": "idle"},
            "requests": [
                {"decode_tok_s": 120, "prompt_tokens": 100, "reused": 0, "prompt_ms": 1},
                {"decode_tok_s": 110, "prompt_tokens": 2000, "reused": 1000, "prompt_ms": 500},
            ],
        }
        figures = _speed_figures(metrics)
        self.assertEqual((figures["decode"], figures["decode_note"]), (120, "last request"))
        self.assertEqual((figures["prefill"], figures["prefill_note"]), (2000.0, "last read"))

    def test_full_screen_speed_strip_replaces_the_hint_row(self):
        self.t.server_metrics = {
            "live": {"state": "generating", "tok_s": 123.4},
            "requests": [], "engine": {}, "experts_map": None,
        }
        self.t.expert_full = True
        text = "\n".join(text_of(line) for line in self.t.frame(100, 30))
        self.assertIn("Full screen", text)
        self.assertIn("Decode 123.4 tok/s (live)", text)
        self.assertIn("Prefill -", text)

    def test_honeycomb_grid_balances_small_maps_and_keeps_density_on_tiny_screens(self):
        cols, rows, shown = _honeycomb_grid(8, 24, 10)
        self.assertEqual((cols, rows, shown), (3, 3, 8))
        self.assertLess(cols, 24)
        self.assertEqual(_honeycomb_grid(576, 24, 20), (24, 20, 480))
        # A tiny terminal may not have a balanced layout with enough cells; it still shows a map.
        self.assertEqual(_honeycomb_grid(576, 9, 2), (9, 2, 18))

    def test_full_screen_details_include_vram_slots_and_spill(self):
        self.t.server_metrics = {
            "engine": {"expert_slots": 4, "expert_total": 8,
                       "spill": {"experts": 2, "bytes": 1.5 * 1024 ** 3}},
            "requests": [{"hit_rate": 0.75, "pcie_share": 0.1, "ssd_share": 0.05}],
            "experts_map": None,
        }
        text = "\n".join(text_of(line) for line in self.t._expert_content(120, max_rows=10, honeycomb=True))
        self.assertIn("V VRAM 67.5%", text)
        self.assertIn("Over PCIe 10.0%", text)
        self.assertIn("CPU 17.5%", text)
        self.assertIn("4 of 8 experts held in VRAM slots", text)
        self.assertIn("2 experts on SSD", text)
        self.assertIn("1.5 GiB", text)

    def test_full_screen_rows_stagger_and_have_cell_gaps(self):
        lines = self.t._expert_content(120, max_rows=10, honeycomb=True)
        rows = self.map_rows(lines)
        self.assertGreaterEqual(len(rows), 4)
        lefts = [self.left_of(row) for row in rows]
        self.assertEqual(lefts[1] - lefts[0], 1)       # half of a two-character expert cell
        self.assertEqual(lefts[2], lefts[0])
        self.assertEqual(lefts[3], lefts[1])
        for row in rows:
            first = next(i for i, (text, _style) in enumerate(row) if text == "V")
            self.assertTrue(any(text == " " for text, _style in row[first + 1:]),
                            "honeycomb cells need a visible gap")
            self.assertLessEqual(self.t._wide(row), 120)
        map_last = max(i for i, line in enumerate(lines) if any(text == "V" for text, _style in line))
        key = next(i for i, line in enumerate(lines) if "Bright: recent" in text_of(line))
        self.assertGreater(key, map_last, "the activity key belongs below the honeycomb")

    def test_compact_preview_keeps_its_unstaggered_rectangle(self):
        lines = self.t._expert_content(120, max_rows=10)
        rows = self.map_rows(lines)
        self.assertTrue(rows)
        self.assertEqual(len({self.left_of(row) for row in rows}), 1)
        for row in rows:
            first = next(i for i, (text, _style) in enumerate(row) if text == "V")
            self.assertFalse(any(text == " " for text, _style in row[first + 1:]),
                             "the compact preview is not the honeycomb prototype")

    def test_full_screen_honeycomb_fits_every_terminal_size(self):
        for w, h in ((40, 12), (80, 24), (120, 30), (200, 50)):
            self.t.expert_full = True
            lines = self.t.frame(w, h)
            self.assertEqual(len(lines), h)
            for line in lines:
                self.assertLessEqual(self.t._wide(line), w, (w, h, text_of(line)))
                for _text, style in line:
                    self.assertIn(style, STYLES)


if __name__ == "__main__":
    unittest.main()
