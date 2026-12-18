"""Basalt Controller — the native window: the control panel's form, profiles, lifecycle and log in a GTK 4 +
libadwaita window, over the same loopback API the web page uses. It draws through Cairo and loads no GPU driver:
the browser's window is the expensive one, this is not.

Design: the dashboard's language in a desktop window -- the deep basalt ground, the ember accent, Geist where the
system has it -- with the web page's own field definitions (the panel's /api/fields) as the single source of the
form. The window attaches to a panel that already runs on this PC, or starts one as its daemon: closing the window
leaves the panel and the server it started on, and the next window attaches to that panel.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# the window is designed dark; the theme name picks the stylesheet before the display initialises
os.environ.setdefault("GTK_THEME", "Adwaita:dark")

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gio, GLib, Gdk, Gtk, Graphene  # noqa: E402

from . import forms  # noqa: E402
from .api import Api, ApiError  # noqa: E402

POLL_MS = 1500
LOG_LINES_MAX = 400
RECENT_MAX = 20
STATE_TEXT = {"stopped": "Stopped", "starting": "Starting", "loading": "Loading", "ready": "Ready",
              "stopping": "Stopping", "failed": "Failed", "offline": "Panel offline"}
GROUP_TITLES = {"model": "Model", "sample": "Generation", "server": "Server",
                "mem": "Memory and cache", "draft": "Drafting and prompt"}
PAGE_OF = {"model": "model", "sample": "generation", "server": "server", "mem": "advanced", "draft": "advanced"}
NAV_PAGES = (("overview", "Overview", "view-grid-symbolic"),
             ("model", "Model", "document-symbolic"),
             ("generation", "Generation", "applications-science-symbolic"),
             ("server", "Server", "network-server-symbolic"),
             ("advanced", "Advanced", "applications-system-symbolic"),
             ("logs", "Logs", "utilities-terminal-symbolic"))
_CSS = """
window { background: #0E1114; color: #E9ECEE; font-family: "Geist", "Cantarell", "Sans"; }
.brand { font-size: 17px; font-weight: 700; letter-spacing: -0.5px; }
.crumb { color: #56616C; font-size: 17px; }
.title { font-size: 14px; color: #A7B0B8; }
.statechip { background: #151A1F; border: 1px solid #262E36; border-radius: 999px; padding: 4px 12px; }
.dot { min-width: 8px; min-height: 8px; border-radius: 999px; background: #7E8993; }
.statechip.s-ready .dot { background: #A3B84B; }
.statechip.s-starting .dot, .statechip.s-loading .dot, .statechip.s-stopping .dot { background: #E9C341; }
.statechip.s-failed .dot, .statechip.s-offline .dot { background: #D93A5B; }
.nav { background: #0E1114; border-right: 1px solid #1C2329; padding: 12px 8px; }
.nav button { padding: 8px 12px; border-radius: 10px; color: #A7B0B8; background: none; border: 0; box-shadow: none; }
.nav button:hover { background: #151A1F; color: #E9ECEE; }
.nav button.navactive { background: #151A1F; color: #E9ECEE; box-shadow: inset 2px 0 0 #F2662B; }
.pagepad { padding: 22px 26px; }
.h1 { font-size: 20px; font-weight: 600; }
.sub { color: #7E8993; font-size: 12px; }
.big { font-size: 19px; font-weight: 600; }
.card { background: #151A1F; border: 1px solid #1C2329; border-radius: 14px; padding: 16px; }
.cardh { font-size: 14px; font-weight: 600; }
.chip { background: #0E1114; border: 1px solid #262E36; border-radius: 999px; padding: 2px 9px;
  font-family: monospace; font-size: 11px; color: #A7B0B8; }
.chip.ok { border-color: rgba(163, 184, 75, .4); color: #A3B84B; }
.chip.err { border-color: rgba(217, 58, 91, .5); color: #D93A5B; }
.section { color: #7E8993; font-size: 11px; letter-spacing: 1px; margin-top: 8px; }
.hint { color: #7E8993; font-size: 11px; }
.hint.warn { color: #E9C341; }
.hint.err { color: #D93A5B; }
.hint.ok { color: #A3B84B; }
.banner { background: #151A1F; border: 1px solid #262E36; border-radius: 12px; padding: 10px 14px; }
.banner.warn { border-color: rgba(233, 195, 65, .45); background: #201C10; }
.banner.err { border-color: rgba(217, 58, 91, .5); background: #241318; }
.banner.ok { border-color: rgba(163, 184, 75, .4); background: #171C10; }
.msg { font-size: 12px; }
.msg.err { color: #D93A5B; }
.msg.warn { color: #E9C341; }
.msg.ok { color: #A3B84B; }
.note { color: #E9C341; font-size: 12px; }
.note.err { color: #D93A5B; }
.state { font-family: monospace; font-size: 13px; color: #A7B0B8; }
.state.ready { color: #A3B84B; }
.state.failed, .state.offline { color: #D93A5B; }
.state.loading, .state.starting, .state.stopping { color: #E9C341; }
.log { font-family: monospace; font-size: 11px; }
.dim { color: #7E8993; }
.mono { font-family: monospace; }
.sum { font-family: monospace; font-size: 12px; color: #A7B0B8; }
.foot { background: #0E1114; border-top: 1px solid #1C2329; padding: 10px 16px; }
button.ember { background: #F2662B; color: #1B0A04; font-weight: 600; border-radius: 10px; padding: 6px 16px;
  box-shadow: none; border: 0; }
button.ember:hover { filter: brightness(1.08); }
button.ghost { border: 1px solid rgba(255, 122, 61, .45); color: #FF7A3D; border-radius: 10px; padding: 5px 12px;
  background: none; box-shadow: none; }
button.danger { border: 1px solid rgba(217, 58, 91, .5); color: #D93A5B; border-radius: 10px; padding: 5px 12px;
  background: none; box-shadow: none; }
button.plain { border: 1px solid #262E36; color: #A7B0B8; border-radius: 10px; padding: 5px 12px;
  background: none; box-shadow: none; }
entry { background: #0E1114; border: 1px solid #262E36; border-radius: 10px; padding: 6px 10px; }
"""


class PanelApp(Adw.Application):
    """The window: a form over one config object, the panel's lifecycle behind it, and its log under it."""

    def __init__(self, api: Api, panel_port: int, screenshot: str | None = None, size=(880, 640)):
        super().__init__(application_id="org.basalt.controller")
        self.api = api
        self.panel_port = panel_port
        self.screenshot = screenshot
        self.size = size
        self.window = None
        self.fields: list[dict] = []
        self.widgets: dict[str, object] = {}
        self.hints: dict[str, Gtk.Label] = {}
        self.base: dict | None = None
        self.defaults: dict | None = None
        self.saved_json: str | None = None
        self.running_json: str | None = None
        self.model_info: dict | None = None
        self.busy = False
        self.polling = False
        self.current_page = "overview"
        self.recent: list[dict] = []
        self.grids: dict[str, Gtk.Widget] = {}
        self.rebuilding_profiles = False
        self.port_warn_dismissed = False
        self.profile_names: list[str] = [""]
        self._close_confirmed = False
        self.log_cursor = 0
        self.log_lines = 0
        self.state_text = "stopped"
        self.last_state: dict = {}
        self._model_timer = None
        self._model_info_generation = 0
        self._profile_generation = 0
        self._profile_request = ""
        self.log_end_mark = None

    def _first_size(self) -> tuple[int, int]:
        """The first size: the requested size, clamped to the monitor so the window
        never opens larger than the screen. Plain bounds -- the window is freely
        resizable after startup (no hard minimum)."""
        w, h = self.size
        try:
            display = Gdk.Display.get_default()
            if display is not None:
                mons = display.get_monitors()
                if mons.get_n_items():
                    geom = mons.get_item(0).get_geometry()
                    w = min(w, geom.width - 60)
                    h = min(h, geom.height - 60)
                    if w < 360 or h < 240:      # keep the window usable on a tiny screen
                        w, h = max(300, geom.width - 40), max(200, geom.height - 40)
        except Exception:
            pass
        return w, h

    # --- the shell -----------------------------------------------------------------
    def do_activate(self):
        if self.window is not None:
            self.window.present()
            return
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        provider = Gtk.CssProvider()
        provider.load_from_string(_CSS)
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), provider,
                                                  Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.window = win = Adw.ApplicationWindow(application=self)
        win.set_default_size(*self._first_size())
        # The window is freely resizable from startup: no size request is ever set,
        # so the user can make it smaller (or larger) than this first size.
        win.set_title("Basalt Controller")
        win.connect("destroy", lambda *_: self.quit())
        win.connect("close-request", self._on_close_request)
        head = Adw.HeaderBar()
        head.set_title_widget(self._brand())
        self.state_lab = Gtk.Label(label="Stopped")
        self.state_lab.add_css_class("state")
        self.pct_lab = Gtk.Label(label="")
        self.pct_lab.add_css_class("state")
        dot = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        dot.add_css_class("dot")
        self.chip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.chip.add_css_class("statechip")
        self.chip.append(dot)
        self.chip.append(self.state_lab)
        self.chip.append(self.pct_lab)
        self.dash_btn = Gtk.Button(label="Open dashboard")
        self.dash_btn.add_css_class("plain")
        self.dash_btn.connect("clicked", self._open_dashboard)
        self.dash_btn.set_visible(False)
        move = Gtk.Button(label="Move")
        move.add_css_class("plain")
        move.connect("clicked", self._move_panel)
        self.port_entry = Gtk.Entry(text=str(self.panel_port))
        self.port_entry.set_max_width_chars(8)
        port_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        port_box.append(self._label("panel", "sub"))
        port_box.append(self.port_entry)
        port_box.append(move)
        head.pack_end(port_box)
        head.pack_end(self.dash_btn)
        head.pack_end(self.chip)

        self.stack = Gtk.Stack()
        self.stack.set_transition_type(Gtk.StackTransitionType.NONE)
        nav = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        nav.add_css_class("nav")
        self.nav_buttons = {}
        for page, title, icon in NAV_PAGES:
            nav.append(self._nav_button(page, title, icon))

        self.banners = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.banners.set_margin_top(14)
        self.banners.set_margin_start(26)
        self.banners.set_margin_end(26)
        self.warn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.warn_box.add_css_class("banner")
        self.warn_box.add_css_class("warn")
        self.warn_lab = Gtk.Label(label="")
        self.warn_lab.add_css_class("msg")
        self.warn_lab.add_css_class("warn")
        self.warn_lab.set_wrap(True)
        self.warn_lab.set_hexpand(True)
        self.warn_lab.set_xalign(0)
        warn_x = Gtk.Button(label="Dismiss")
        warn_x.add_css_class("plain")
        warn_x.connect("clicked", self._dismiss_warn)
        self.warn_box.append(self.warn_lab)
        self.warn_box.append(warn_x)
        self.warn_box.set_visible(False)
        self.banners.append(self.warn_box)
        self.msg_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.msg_box.add_css_class("banner")
        self.msg_lab = Gtk.Label(label="")
        self.msg_lab.add_css_class("msg")
        self.msg_lab.set_wrap(True)
        self.msg_lab.set_xalign(0)
        self.msg_lab.set_hexpand(True)
        self.msg_box.append(self.msg_lab)
        self.msg_box.set_visible(False)
        self.banners.append(self.msg_box)

        self._build_pages()
        main = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        main.set_hexpand(True)
        main.append(self.banners)
        main.append(self.stack)
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        row.append(nav)
        row.append(main)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        root.append(row)
        root.append(self._footer())
        view = Adw.ToolbarView()
        view.add_top_bar(head)
        view.set_content(root)
        win.set_content(view)
        win.present()
        if self.screenshot:
            self._shot_tries = 0
            GLib.timeout_add_seconds(2, self._take_screenshot)
        GLib.timeout_add(POLL_MS, self._poll_tick)
        self._bootstrap()

    def _on_close_request(self, win) -> bool:
        """Closing the window while the server runs says so first: the model stays in the background, and the
        Stop button -- or a later window -- is the way to end it. True keeps the window until answered."""
        st = self.last_state or {}
        if self._close_confirmed or st.get("state") not in ("starting", "loading", "ready", "stopping"):
            return False
        dlg = Adw.MessageDialog(transient_for=win, heading="Basalt keeps running",
                                body=f"Closing this window does not stop the server: it stays in the background "
                                     f"on port {st.get('port') or self.panel_port}. Open the controller again any "
                                     f"time to stop it with the Stop button.")
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("close", "Close anyway")
        dlg.set_default_response("cancel")

        def answered(d, r, w=win):
            d.destroy()
            if r == "close":
                self._close_confirmed = True           # a second close-request must not ask again
                w.close()
        dlg.connect("response", answered)
        dlg.present()
        return True

    def _take_screenshot(self):
        """Capture the window to PNG (diagnostic mode) and quit: a widget may lack an allocation for a moment,
        so try again each second until it works, then give up and quit."""
        try:
            win = self.window
            snap = Gtk.Snapshot()
            Gtk.Widget.do_snapshot(win, snap)
            node = snap.to_node()
            renderer = win.get_renderer()
            w, h = win.get_width(), win.get_height()
            viewport = Graphene.Rect()
            viewport.init(0, 0, w, h)
            texture = renderer.render_texture(node, viewport)
            if texture is not None:
                texture.save_to_png(self.screenshot)
                print(f"screenshot saved: {self.screenshot} ({w}x{h})")
                self.quit()
                return False
        except Exception as e:
            print(f"screenshot attempt failed: {type(e).__name__}: {e}", file=sys.stderr)
        if self._shot_tries < 6:
            self._shot_tries += 1
            return True                                  # another second, another try
        self.quit()
        return False

    # --- the rows ------------------------------------------------------------------
    def _label(self, text: str, cls: str | None = None) -> Gtk.Label:
        lab = Gtk.Label(label=text)
        lab.set_xalign(0)
        for name in (cls or "").split():
            lab.add_css_class(name)
        return lab

    def _button(self, text: str, handler) -> Gtk.Button:
        btn = Gtk.Button(label=text)
        btn.connect("clicked", handler)
        return btn

    def _brand(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        try:
            img = Gtk.Image.new_from_file(str(Path(__file__).resolve().parents[1] / "serve" / "web" / "mark.svg"))
            img.set_pixel_size(24)
            box.append(img)
        except Exception:
            pass                                   # no svg loader: the wordmark carries the brand
        box.append(self._label("Basalt", "brand"))
        box.append(self._label("/", "crumb"))
        box.append(self._label("Controller", "title"))
        return box

    def _icon_or_none(self, name: str):
        theme = Gtk.IconTheme.get_for_display(Gdk.Display.get_default())
        if not theme.has_icon(name):
            return None
        img = Gtk.Image.new_from_icon_name(name)
        img.set_pixel_size(16)
        return img

    def _nav_button(self, page: str, title: str, icon: str) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=9)
        img = self._icon_or_none(icon)
        if img is not None:
            box.append(img)
        lab = Gtk.Label(label=title)
        lab.set_xalign(0)
        box.append(lab)
        btn = Gtk.Button(child=box)
        btn.set_has_frame(False)
        btn.connect("clicked", lambda _b, p=page: self._show_page(p))
        self.nav_buttons[page] = btn
        if page == self.current_page:
            btn.add_css_class("navactive")
        return btn

    def _show_page(self, name: str):
        self.current_page = name
        self.stack.set_visible_child_name(name)
        for page, btn in self.nav_buttons.items():
            if page == name:
                btn.add_css_class("navactive")
            else:
                btn.remove_css_class("navactive")
        if name == "logs" and self.log_end_mark is not None:
            self.log_view.scroll_mark_onscreen(self.log_end_mark)   # a terminal opens at its newest line

    def _register_card(self) -> Gtk.Widget:
        card = self._card(self._label("Registered models", "cardh"),
                          self._label("Store the pack this form points at under a name, with the settings it now "
                                      "holds; the dropdown on the overview loads them back.", "sub"))
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.reg_entry = Gtk.Entry(placeholder_text="a name, e.g. inkling2-mini")
        self.reg_entry.set_hexpand(True)
        row.append(self.reg_entry)
        row.append(self._button("Register", self._register_model))
        card.append(row)
        self._forget_btn = self._button("Forget selected", self._forget_model)
        self._forget_btn.set_sensitive(False)
        self._forget_btn.set_halign(Gtk.Align.START)
        card.append(self._forget_btn)
        return card

    def _load_models(self, keep: str | None = None) -> None:
        try:
            self.models = self.api.models()["models"]
        except ApiError:
            self.models = []
        GLib.idle_add(self._fill_models, keep)          # the list lands on the main loop, never mid-build

    def _load_models_async(self, keep: str | None = None) -> None:
        self._thread(lambda: self._load_models(keep))

    def _fill_models(self, keep) -> bool:
        names = [str(m["name"]) for m in self.models]
        self.model_sel.set_model(Gtk.StringList.new(names))
        self.model_empty.set_visible(not names)
        if keep in names:
            self.model_sel.set_selected(names.index(keep))
        else:
            self.model_sel.set_selected(Gtk.INVALID_LIST_POSITION)   # nothing picked until the user picks
        self._forget_sensitive()
        return False

    def _forget_sensitive(self) -> None:
        """The Forget button follows the dropdown's selection, and names what it would forget: the selection
        is made on the overview, the button sits on the model page, so the label is what ties them together."""
        sel = self.model_sel.get_selected()
        has = isinstance(sel, int) and 0 <= sel < len(getattr(self, "models", []))
        self._forget_btn.set_sensitive(has)
        self._forget_btn.set_label(f"Forget {self.models[sel]['name']}" if has else "Forget selected")

    def _on_model_selected(self, sel, _param) -> None:
        i = sel.get_selected()
        if not getattr(self, "widgets", None) or not (0 <= i < len(getattr(self, "models", []))):
            return
        self._forget_sensitive()
        self._apply_config(json.loads(json.dumps(self.models[i]["config"])))

    def _register_model(self, _btn) -> None:
        name = self.reg_entry.get_text().strip()
        cfg, errors = forms.build_config(self.base, self.fields, self._current_values())
        if not name:
            return self._say("err", "a registered model needs a name")
        if errors:
            return self._say("err", "\n".join(errors))
        self._thread(lambda: self._register_model_work(name, cfg))

    def _register_model_work(self, name, cfg):
        try:
            self.api.register_model(name, cfg)
        except ApiError as e:
            GLib.idle_add(self._say, "err", str(e))
            return
        GLib.idle_add(self._register_model_done, name)

    def _register_model_done(self, name):
        self.reg_entry.set_text("")
        self._load_models_async(keep=name)
        self._say("ok", f"registered {name}")

    def _forget_model(self, _btn) -> None:
        i = self.model_sel.get_selected()
        if not (0 <= i < len(getattr(self, "models", []))):
            return
        name = self.models[i]["name"]
        dlg = Adw.MessageDialog(heading=f"Forget {name}?",
                                body="The registered settings go with it; the form keeps what it holds now.")
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("forget", "Forget")
        dlg.set_default_response("cancel")
        root = self._forget_btn.get_root()
        if root is not None:
            dlg.set_transient_for(root)

        def answered(d, r):
            d.destroy()
            if r == "forget":
                self._thread(lambda: self._forget_model_work(name))
        dlg.connect("response", answered)
        dlg.present()

    def _forget_model_work(self, name):
        try:
            self.api.forget_model(name)
        except ApiError as e:
            GLib.idle_add(self._say, "err", str(e))
            return
        GLib.idle_add(self._forget_model_done, name)

    def _forget_model_done(self, name):
        self._load_models_async()
        self._say("ok", f"forgot {name}")

    def _card(self, *children) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        box.add_css_class("card")
        box.set_hexpand(True)
        for child in children:
            box.append(child)
        return box

    def _profile_card(self) -> Gtk.Widget:
        card = self._card(self._label("Profile", "cardh"),
                          self._label("Which config this window edits, and where it is kept.", "sub"))
        self.prof_combo = Gtk.ComboBoxText()
        self.prof_combo.connect("changed", self._profile_changed)
        card.append(self.prof_combo)
        card.append(self._label("Name"))
        self.name_entry = Gtk.Entry(placeholder_text="a name for this profile")
        self.name_entry.set_hexpand(True)
        card.append(self.name_entry)
        io = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        save = Gtk.Button(label="Save profile")
        save.add_css_class("ember")
        save.connect("clicked", self._save_profile)
        self.del_btn = Gtk.Button(label="Delete")
        self.del_btn.add_css_class("plain")
        self.del_btn.set_sensitive(False)
        self.del_btn.connect("clicked", self._delete_profile)
        io.append(save)
        io.append(self.del_btn)
        card.append(io)
        exp = Gtk.Expander(label="Import / export")
        ebox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        ebox.set_margin_start(8)
        ebox.set_margin_top(8)
        ebox.append(self._label("Import a config file"))
        imp_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.imp_entry = Gtk.Entry(placeholder_text="/path/to/config.json")
        self.imp_entry.set_hexpand(True)
        imp_row.append(self.imp_entry)
        imp_row.append(self._button("Import", self._import_config))
        ebox.append(imp_row)
        ebox.append(self._label("Export the config to"))
        exp_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.exp_entry = Gtk.Entry(placeholder_text="/path/to/export.json")
        self.exp_entry.set_hexpand(True)
        exp_row.append(self.exp_entry)
        exp_row.append(self._button("Export", self._export_config))
        ebox.append(exp_row)
        exp.set_child(ebox)
        card.append(exp)
        return card

    def _model_card(self) -> Gtk.Widget:
        card = self._card(self._label("Model", "cardh"))
        card.append(self._label("Registered models"))
        self.model_sel = Gtk.DropDown()
        self.model_sel.set_hexpand(True)
        self.model_sel.connect("notify::selected", self._on_model_selected)
        card.append(self.model_sel)
        self.model_empty = self._label("none registered yet", "hint")
        card.append(self.model_empty)
        self.ov_name = self._label("no model yet", "big")
        self.ov_name.set_wrap(True)
        self.ov_name.set_max_width_chars(34)
        card.append(self.ov_name)
        self.ov_path = self._label("\u2014", "mono dim")
        self.ov_path.set_wrap(True)
        self.ov_path.set_max_width_chars(34)
        card.append(self.ov_path)
        self.ov_chips = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        card.append(self.ov_chips)
        change = Gtk.Button(label="Change path")
        change.add_css_class("ghost")
        change.set_halign(Gtk.Align.START)
        change.connect("clicked", lambda _b: self._show_page("model"))
        card.append(change)
        return card

    def _config_card(self) -> Gtk.Widget:
        card = self._card(self._label("This configuration", "cardh"),
                          self._label("What Basalt will be started with. Each row jumps to its section.", "sub"))
        grid = Gtk.Grid(column_spacing=10, row_spacing=8)
        self.ov_row_vals: dict[str, Gtk.Label] = {}
        rows = (("gpu", "GPU"), ("max-context", "Context"), ("max-running", "Concurrency"),
                ("kv", "KV format"), ("host", "Endpoint"))
        for i, (key, title) in enumerate(rows):
            grid.attach(self._label(title), 0, i, 1, 1)
            val = self._label("")
            val.set_wrap(True)
            grid.attach(val, 1, i, 1, 1)
            btn = Gtk.Button(label="edit")
            btn.add_css_class("plain")
            btn.connect("clicked", lambda _b, k=key: self._show_page(PAGE_OF.get(k, "server")))
            grid.attach(btn, 2, i, 1, 1)
            self.ov_row_vals[key] = val
        card.append(grid)
        return card

    def _status_card(self) -> Gtk.Widget:
        card = self._card(self._label("Status", "cardh"))
        self.ov_state = self._label("Stopped", "big state")
        card.append(self.ov_state)
        self.prog_lab = self._label("the server is stopped", "dim")
        self.prog_lab.set_wrap(True)
        card.append(self.prog_lab)
        head = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        head.append(self._label("Recent activity", "section"))
        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        head.append(spacer)
        open_logs = Gtk.Button(label="Open logs")
        open_logs.add_css_class("plain")
        open_logs.connect("clicked", lambda _b: self._show_page("logs"))
        head.append(open_logs)
        card.append(head)
        self.ov_activity = self._label("no output yet", "mono dim")
        self.ov_activity.set_wrap(True)
        self.ov_activity.set_max_width_chars(34)
        card.append(self.ov_activity)
        return card

    def _build_pages(self):
        ov = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        ov.add_css_class("pagepad")
        grid = Gtk.FlowBox()
        grid.set_orientation(Gtk.Orientation.HORIZONTAL)
        grid.set_selection_mode(Gtk.SelectionMode.NONE)
        grid.set_max_children_per_line(2)
        grid.set_min_children_per_line(1)
        grid.set_homogeneous(True)
        grid.set_row_spacing(14)
        grid.set_column_spacing(14)
        for card in (self._profile_card(), self._model_card(), self._config_card(), self._status_card()):
            grid.append(card)
        ov.append(grid)
        self.ov_scroll = self._scrolled(ov)
        self.stack.add_named(self.ov_scroll, "overview")
        model_page = self._settings_page(
            "Model", "Which pack runs, on which cards, at what context.", ("model",))
        model_page.append(self._register_card())
        self.stack.add_named(self._scrolled(model_page), "model")
        self.stack.add_named(self._scrolled(self._settings_page(
            "Generation", "Sampling and reasoning, for every request this server answers.", ("sample",))), "generation")
        self.stack.add_named(self._scrolled(self._settings_page(
            "Server", "The address Basalt listens on. Loopback by default.", ("server",))), "server")
        adv = self._settings_page("Advanced", "Memory, caching, drafting, and what an imported file keeps "
                                              "beyond the form.", ("mem", "draft"))
        self.kept_lab = self._label("", "hint")
        self.kept_lab.set_wrap(True)
        self.kept_lab.set_max_width_chars(40)
        adv.append(self._card(self._label("Kept from the imported file", "section"), self.kept_lab))
        self.stack.add_named(self._scrolled(adv), "advanced")
        logs = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        logs.add_css_class("pagepad")
        head = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        head.append(self._label("Logs", "h1"))
        self.out_sum = self._label("", "dim")
        head.append(self.out_sum)
        logs.append(head)
        logs.append(self._label("The managed server's output, newest last.", "sub"))
        card = self._card()
        self.log_prog = self._label("the server is stopped", "dim")
        self.log_prog.set_wrap(True)
        card.append(self.log_prog)
        self.log_scroll = Gtk.ScrolledWindow()
        self.log_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.log_scroll.set_vexpand(True)
        self.log_scroll.set_min_content_height(240)
        self.log_view = Gtk.TextView(editable=False, monospace=True)
        self.log_view.add_css_class("log")
        self.log_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.log_view.set_top_margin(6)
        self.log_scroll.set_child(self.log_view)
        card.append(self.log_scroll)
        self.meta_lab = self._label("", "dim")
        self.meta_lab.set_wrap(True)
        card.append(self.meta_lab)
        logs.append(card)
        self.stack.add_named(logs, "logs")
        self._show_page(self.current_page)

    def _scrolled(self, inner: Gtk.Widget) -> Gtk.Widget:
        sc = Gtk.ScrolledWindow()
        sc.set_policy(Gtk.PolicyType.AUTOMATIC, Gtk.PolicyType.AUTOMATIC)
        sc.set_child(inner)
        sc.set_hexpand(True)
        sc.set_vexpand(True)
        return sc

    def _settings_page(self, title: str, sub: str, groups) -> Gtk.Box:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=14)
        page.add_css_class("pagepad")
        page.append(self._label(title, "h1"))
        page.append(self._label(sub, "sub"))
        for group in groups:
            grid = self._grid()
            self.grids[group] = grid
            page.append(self._card(self._label(GROUP_TITLES[group], "section"), grid))
        return page

    def _grid(self) -> Gtk.Widget:
        grid = Gtk.Grid(column_spacing=18, row_spacing=14)
        grid.set_column_homogeneous(True)
        return grid

    def _footer(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=14)
        box.add_css_class("foot")
        self.sum_lab = self._label("", "sum")
        self.sum_lab.set_wrap(True)
        self.sum_lab.set_hexpand(True)
        self.note_lab = self._label("", "note")
        self.note_lab.set_wrap(True)
        self.stop_btn = Gtk.Button(label="Stop")
        self.stop_btn.add_css_class("danger")
        self.stop_btn.connect("clicked", self._stop)
        self.stop_btn.set_sensitive(False)
        self.start_btn = Gtk.Button(label="Start Basalt")
        self.start_btn.add_css_class("ember")
        self.start_btn.connect("clicked", self._start)
        box.append(self.sum_lab)
        box.append(self.note_lab)
        box.append(self.stop_btn)
        box.append(self.start_btn)
        return box

    # --- the form ------------------------------------------------------------------
    def _field_row(self, f: dict) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        box.append(self._label(f["label"] + (f"  {f['unit']}" if f.get("unit") else "")))
        if f["type"] in ("select", "tri"):
            ctl: Gtk.Widget = Gtk.ComboBoxText()
            ctl._basalt_values = [v for v, _t in f["options"]]
            ctl._basalt_extra_idx = []
            for _v, text in f["options"]:
                ctl.append_text(text)
            ctl.set_active(0)
            ctl.connect("changed", self._field_changed)
        else:
            ctl = Gtk.Entry()
            if f.get("ph"):
                ctl.set_placeholder_text(f["ph"])
            ctl.connect("changed", self._field_changed)
            if f["key"] == "model":
                ctl.connect("changed", self._model_changed)
        ctl.set_hexpand(True)
        box.append(ctl)
        hint = self._label(f.get("hint", ""), "hint")
        hint.set_wrap(True)
        box.append(hint)
        self.widgets[f["key"]] = ctl
        self.hints[f["key"]] = hint
        return box

    def _fill_form(self):
        rows: dict[str, list] = {}
        for f in self.fields:
            rows.setdefault(f["group"], []).append(f)
        for group, grid in self.grids.items():
            while (child := grid.get_first_child()) is not None:
                grid.remove(child)
            col = row = 0
            for f in rows.get(group, []):
                if f.get("wide"):
                    grid.attach(self._field_row(f), 0, row, 2, 1)
                    col = 0
                    row += 1
                elif col == 0:
                    grid.attach(self._field_row(f), 0, row, 1, 1)
                    col = 1
                else:
                    grid.attach(self._field_row(f), 1, row, 1, 1)
                    col = 0
                    row += 1

    def _widget_value(self, f: dict) -> str:
        ctl = self.widgets[f["key"]]
        if f["type"] in ("select", "tri"):
            index = ctl.get_active()
            return "" if index < 0 else ctl._basalt_values[index]
        return ctl.get_text()

    def _current_values(self) -> dict:
        return {f["key"]: self._widget_value(f) for f in self.fields}

    def _set_widget_value(self, f: dict, value: str):
        ctl = self.widgets[f["key"]]
        if f["type"] in ("select", "tri"):
            for idx in ctl._basalt_extra_idx:        # drop the extra option a previous load appended
                ctl.remove(idx)
            ctl._basalt_extra_idx = []
            values, extra = forms.combo_extras(f["options"], value)
            if extra:                                # a value the list does not offer stays offered
                ctl.append_text(f"{value} (kept from the file)")
                ctl._basalt_extra_idx = [len(values) - 1]
            ctl._basalt_values = values                # the authoritative value per option, extras included
            ctl.set_active(values.index(value) if value in values else 0)
        else:
            ctl.set_text(value)

    def _cancel_profile_load(self):
        self._profile_generation += 1
        self._profile_request = ""

    def _apply_config(self, cfg):
        self._cancel_profile_load()
        self.base = cfg
        for f in self.fields:
            self._set_widget_value(f, forms.read_value(cfg, f))
        self._apply_placeholders()
        self._show_kept()
        self._refresh_warnings()
        self._update_summary()
        self._update_notes()
        self._model_changed()                     # every config replacement refreshes or clears pack metadata

    def _apply_placeholders(self):
        ph = forms.placeholders(self.fields, self.model_info)
        for f in self.fields:
            if f["type"] in ("select", "tri"):
                continue
            self.widgets[f["key"]].set_placeholder_text(ph.get(f["key"], f.get("ph", "")))

    def _show_kept(self):
        self.kept_lab.set_text("\n".join(forms.kept_entries(self.base or {}, self.fields)))

    def _refresh_warnings(self):
        warn = forms.field_warnings(self._current_values(), self.model_info, self.panel_port)
        for f in self.fields:
            hint = self.hints[f["key"]]
            cls, text = warn.get(f["key"], (None, f.get("hint", "")))
            for name in ("warn", "err", "ok"):
                hint.remove_css_class(name)
            if cls:
                hint.add_css_class(cls)
            hint.set_text(text)

    def _update_summary(self):
        v = self._current_values()
        model = v.get("model", "").strip()
        host = v.get("host", "").strip() or "127.0.0.1"
        port = v.get("port", "").strip() or "8080"
        self.sum_lab.set_text(f"model {forms.basename(model) if model else 'none'}   ·   "
                              f"gpu {v.get('gpu', '').strip() or 'default'}   ·   "
                              f"context {v.get('max-context', '').strip() or 'default 8192'} tokens   ·   "
                              f"http://{forms.url_host(host)}:{port}/")
        self._update_overview(v)

    def _update_overview(self, v: dict | None = None):
        v = v if v is not None else self._current_values()
        model = v.get("model", "").strip()
        info = self.model_info or {}
        self.ov_name.set_text(info.get("name") or (forms.basename(model) if model else "no model yet"))
        self.ov_path.set_text(model or "\u2014")
        while (child := self.ov_chips.get_first_child()) is not None:
            self.ov_chips.remove(child)
        if info.get("error"):
            self.ov_chips.append(self._chip(str(info["error"]), "err"))
        elif info.get("exists"):
            if info.get("arch"):
                self.ov_chips.append(self._chip(str(info["arch"])))
            if info.get("size"):
                self.ov_chips.append(self._chip(f"{info['size'] / 1024 ** 3:.1f} GiB"))
            if (info.get("vision") or {}).get("projector"):
                self.ov_chips.append(self._chip("vision projector", "ok"))
        self.ov_row_vals["gpu"].set_text(v.get("gpu", "").strip() or "default")
        self.ov_row_vals["max-context"].set_text(
            f"{v.get('max-context', '').strip()} tokens" if v.get("max-context", "").strip() else "default 8192")
        self.ov_row_vals["max-running"].set_text(v.get("max-running", "").strip() or "the model's most")
        self.ov_row_vals["kv"].set_text(v.get("kv", "").strip() or "the model's")
        self.ov_row_vals["host"].set_text(f"http://{forms.url_host(v.get('host', '').strip() or '127.0.0.1')}:"
                                         f"{v.get('port', '').strip() or '8080'}/")

    def _chip(self, text: str, cls: str | None = None) -> Gtk.Widget:
        lab = self._label(text, "chip" + (f" {cls}" if cls else ""))
        return lab

    def _update_notes(self):
        cfg, _ = forms.build_config(self.base, self.fields, self._current_values())
        running = self.state_text in ("starting", "loading", "ready", "stopping")
        text = ""
        if running and self.running_json and json.dumps(cfg, sort_keys=True) != self.running_json:
            text = "the settings changed: stop and start again to apply them"
        elif not running and self.saved_json and json.dumps(cfg, sort_keys=True) != self.saved_json:
            text = "unsaved changes to this profile"
        self.note_lab.set_text(text)

    def _field_changed(self, _ctl=None):
        self._cancel_profile_load()
        self._refresh_warnings()
        self._update_summary()
        self._update_notes()

    def _model_changed(self, _ctl=None):
        self._model_info_generation += 1
        if self._model_timer:
            GLib.source_remove(self._model_timer)
        self.model_info = None                       # a new path must not wear the old pack's metadata
        if self.widgets:
            self._apply_placeholders()
            self._refresh_warnings()
            self._update_summary()
        self._model_timer = GLib.timeout_add(400, self._fetch_model_info)

    def _fetch_model_info(self):
        self._model_timer = None
        path = self.widgets["model"].get_text().strip()
        generation = self._model_info_generation
        if not path:
            self.model_info = None
            self._apply_placeholders()
            self._refresh_warnings()
            self._update_summary()                 # a cleared path clears the overview's name and chips too
            return False
        self._thread(lambda: self._model_info_work(path, generation))
        return False

    def _model_info_work(self, path, generation):
        try:
            info = self.api.model_info(path)
        except ApiError as e:
            info = {"error": str(e)}
        GLib.idle_add(self._model_info_done, info, path, generation)

    def _model_info_done(self, info, path=None, generation=None):
        current = self.widgets["model"].get_text().strip() if self.widgets else ""
        if generation is not None and generation != self._model_info_generation:
            return False
        if path is not None and path != current:
            return False
        if not current:
            self.model_info = None
        else:
            self.model_info = info
        self._apply_placeholders()
        self._refresh_warnings()
        self._update_summary()                     # the overview's chips and name read the pack's own words
        return False

    # --- actions --------------------------------------------------------------------
    def _thread(self, fn):
        threading.Thread(target=fn, daemon=True).start()

    def _say(self, kind: str, text: str):
        for name in ("err", "warn", "ok"):
            self.msg_lab.remove_css_class(name)
            self.msg_box.remove_css_class(name)
        if text:
            self.msg_lab.add_css_class(kind)
            self.msg_box.add_css_class(kind)
        self.msg_lab.set_text(text)
        self.msg_box.set_visible(bool(text))

    def _open_dashboard(self, _btn):
        url = (self.last_state or {}).get("endpoint")
        if not url:
            return
        try:
            ok = Gio.AppInfo.launch_default_for_uri(url, None)
            if ok is not False:
                return
        except Exception:
            pass
        subprocess.Popen(["xdg-open", url])

    def _dismiss_warn(self, _btn):
        self.port_warn_dismissed = True
        self.warn_box.set_visible(False)

    def _profile_name(self, row: int) -> str:
        """The profile name the combo's row stands for; the first row stands for none."""
        return self.profile_names[row] if 0 <= row < len(self.profile_names) else ""

    def _profile_changed(self, combo):
        if self.rebuilding_profiles:
            return
        name = self._profile_name(combo.get_active())
        self._cancel_profile_load()
        generation = self._profile_generation
        self._profile_request = name
        self.del_btn.set_sensitive(bool(name))
        if not name:
            self.saved_json = None
            self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
            self.name_entry.set_text("")
            return
        self._thread(lambda: self._load_profile(name, generation))

    def _load_profile(self, name, generation):
        try:
            cfg = self.api.load_profile(name)
        except ApiError as e:
            GLib.idle_add(self._profile_load_error, name, generation, str(e))
            return
        GLib.idle_add(self._profile_loaded, name, cfg, generation)

    def _profile_load_error(self, name, generation, message):
        if generation == self._profile_generation and self._profile_request == name:
            self._say("err", message)

    def _profile_loaded(self, name, cfg, generation=None):
        if generation is not None and (generation != self._profile_generation
                                       or self._profile_request != name):
            return False
        self.name_entry.set_text(name)
        self._apply_config(cfg)
        self.saved_json = self._canonical_json(cfg)
        self._update_notes()
        self._say("ok", f"profile {name} loaded")
        return False

    def _canonical_json(self, cfg) -> str:
        """What the form's rebuild of `cfg` says, as one string: a file that keeps a form key somewhere else,
        or in another order, holds the same settings, and must not read as unsaved changes."""
        rebuilt, _ = forms.build_config(cfg, self.fields, self._current_values())
        return json.dumps(rebuilt, sort_keys=True)

    def _save_profile(self, _btn):
        name = self.name_entry.get_text().strip()
        cfg, errors = forms.build_config(self.base, self.fields, self._current_values())
        if errors:
            return self._say("err", "; ".join(errors))
        if not name:
            return self._say("err", "name the profile first")
        self._thread(lambda: self._save_profile_work(name, cfg))

    def _save_profile_work(self, name, cfg):
        try:
            self.api.save_profile(name, cfg)
        except ApiError as e:
            GLib.idle_add(self._say, "err", "; ".join(e.errors))
            return
        GLib.idle_add(self._after_save, name, cfg)

    def _after_save(self, name, cfg):
        self.saved_json = json.dumps(cfg, sort_keys=True)
        self._update_notes()
        self._say("ok", f"profile {name} saved")
        self._refresh_profiles(select=name)

    def _delete_profile(self, _btn):
        name = self._profile_name(self.prof_combo.get_active())
        if not name:
            return
        dlg = Adw.MessageDialog(transient_for=self.window, heading="Delete profile",
                                body=f"Delete the profile {name}? The model pack is not touched.")
        dlg.add_response("cancel", "Cancel")
        dlg.add_response("del", "Delete")
        dlg.set_response_appearance("del", Adw.ResponseAppearance.DESTRUCTIVE)
        dlg.set_default_response("cancel")
        dlg.connect("response", lambda d, r: (d.destroy(), self._delete_profile_work(name) if r == "del" else None))
        dlg.present()

    def _delete_profile_work(self, name):
        try:
            self.api.delete_profile(name)
        except ApiError as e:
            GLib.idle_add(self._say, "err", str(e))
            return
        GLib.idle_add(self._after_delete, name)

    def _after_delete(self, name):
        self.name_entry.set_text("")
        # the deleted profile is gone from the combo and must not stay in the form either: back to new settings
        self.saved_json = None
        self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
        self._say("ok", f"profile {name} deleted")
        self._refresh_profiles(select="")

    def _refresh_profiles(self, select: str | None = None):
        self._thread(lambda: self._refresh_profiles_work(select))

    def _refresh_profiles_work(self, select: str | None = None):
        try:
            profiles = self.api.profiles()
        except ApiError:
            return
        GLib.idle_add(self._fill_profiles, profiles, select)

    def _fill_profiles(self, profiles, select: str | None = None):
        keep = self._profile_name(self.prof_combo.get_active())
        labels, names = forms.profile_rows(profiles)
        self.profile_names = names
        self.rebuilding_profiles = True
        self.prof_combo.remove_all()
        for n in labels:
            self.prof_combo.append_text(n)
        want = select if select is not None else keep
        self.prof_combo.set_active(names.index(want) if want in names else 0)
        self.rebuilding_profiles = False
        self.del_btn.set_sensitive(bool(self._profile_name(self.prof_combo.get_active())))

    def _import_config(self, _btn):
        path = self.imp_entry.get_text().strip()
        if not path:
            return self._say("err", "name the config file to import first")
        self._thread(lambda: self._import_work(path))

    def _import_work(self, path):
        try:
            r = self.api.import_config(path)
        except ApiError as e:
            GLib.idle_add(self._say, "err", "; ".join(e.errors))
            return
        GLib.idle_add(self._import_done, path, r)

    def _import_done(self, path, r):
        self._apply_config(r["config"])
        self.saved_json = self._canonical_json(r["config"])
        # the import is new settings: it must not stay tied to the profile that was selected, or a later Save
        # would overwrite that profile with the imported config
        stem = forms.basename(path).removesuffix(".json")
        safe = "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in stem)[:64]
        self.rebuilding_profiles = True
        self.prof_combo.set_active(0)
        self.rebuilding_profiles = False
        self.del_btn.set_sensitive(False)
        self.name_entry.set_text(safe)
        self._update_notes()
        self._say("ok", "; ".join(r.get("notes") or ["the config loaded"]))

    def _export_config(self, _btn):
        path = self.exp_entry.get_text().strip()
        if not path:
            return self._say("err", "name the export file first")
        cfg, errors = forms.build_config(self.base, self.fields, self._current_values())
        if errors:
            return self._say("err", "; ".join(errors))
        self._thread(lambda: self._export_work(path, cfg, False))

    def _export_work(self, path, cfg, overwrite):
        try:
            r = self.api.export_config(path, cfg, overwrite)
        except ApiError as e:
            if e.status == 409 and not overwrite:
                GLib.idle_add(self._export_confirm, path, cfg, str(e))
            else:
                GLib.idle_add(self._say, "err", "; ".join(e.errors))
            return
        GLib.idle_add(self._say, "ok", f"{r.get('exported', path)} is a v2 config")

    def _export_confirm(self, path, cfg, message):
        dlg = Adw.MessageDialog(transient_for=self.window, heading="The file exists", body=message + " Replace it?")
        dlg.add_response("no", "Keep it")
        dlg.add_response("yes", "Replace")
        dlg.set_default_response("no")
        dlg.connect("response", lambda d, r: (d.destroy(),
                                              self._thread(lambda: self._export_work(path, cfg, True))
                                              if r == "yes" else None))
        dlg.present()

    def _move_panel(self, _btn):
        raw = self.port_entry.get_text().strip()
        try:
            port = int(raw)
        except ValueError:
            return self._say("err", "the panel's port is a whole number 1..65535")
        if not 1 <= port <= 65535:
            return self._say("err", "the panel's port is a whole number 1..65535")
        self._thread(lambda: self._move_panel_work(port))

    def _move_panel_work(self, port):
        try:
            r = self.api.panel_port(port)
        except ApiError as e:
            GLib.idle_add(self._say, "err", str(e))
            return
        GLib.idle_add(self._moved, r)

    def _moved(self, r):
        if r.get("moved"):
            self.panel_port = r["port"]
            self.api = Api(self.api.url.rsplit(":", 1)[0] + ":" + str(r["port"]))
            self.port_entry.set_text(str(r["port"]))
            self._say("ok", f"the panel moves to port {r['port']}; the window follows it")
        else:
            self._say("ok", f"the panel already listens on {r['port']}")

    def _start(self, _btn):
        if self.busy:
            return self._say("warn", "one action at a time: wait for the running one")
        cfg, errors = forms.build_config(self.base, self.fields, self._current_values())
        if errors:
            return self._say("err", "; ".join(errors))
        if not self.widgets["model"].get_text().strip():
            return self._say("err", "name the model file first")
        self.busy = True
        self.start_btn.set_sensitive(False)
        self.stop_btn.set_sensitive(False)
        name = self._profile_name(self.prof_combo.get_active()) or self.name_entry.get_text().strip()
        self._thread(lambda: self._start_work(cfg, name))

    def _start_work(self, cfg, name):
        try:
            r = self.api.start(cfg, name)
        except ApiError as e:
            GLib.idle_add(self._start_done, False, "; ".join(e.errors))
            return
        GLib.idle_add(self._start_done, True, "", r)

    def _start_done(self, ok, message, status=None):
        self.busy = False
        if ok:
            # the panel resolved the form's relative paths into the run config: the form keeps what it runs,
            # so a clean start does not read as changed settings
            inner = status.get("status") if isinstance(status, dict) else None
            run = inner.get("running_config") if isinstance(inner, dict) else None
            models = run.get("models") if isinstance(run, dict) else None
            if isinstance(models, list) and models and isinstance(models[0], dict):
                model = models[0].get("model")
                if isinstance(model, str) and model:
                    self.base = run
                    self.widgets["model"].set_text(model)
            self._say("ok", "starting the server")
        else:
            self._say("err", message)
        self._apply_state(self.last_state or {"state": self.state_text})
        self._poll_tick()

    def _stop(self, _btn):
        if self.busy:
            return self._say("warn", "one action at a time: wait for the running one")
        self.busy = True
        self.start_btn.set_sensitive(False)
        self.stop_btn.set_sensitive(False)
        self._thread(lambda: self._stop_work())

    def _stop_work(self):
        try:
            self.api.stop()
        except ApiError as e:
            GLib.idle_add(self._stop_done, str(e))
            return
        GLib.idle_add(self._stop_done, "")

    def _stop_done(self, message):
        self.busy = False
        if message:
            self._say("err", message)
        self._apply_state(self.last_state or {"state": self.state_text})
        self._poll_tick()

    # --- the poll -------------------------------------------------------------------
    def _bootstrap(self):
        self._thread(self._bootstrap_work)

    def _bootstrap_work(self):
        try:
            self.fields = self.api.fields()
            defaults_error = ""
            try:
                d = self.api.defaults()
                self.defaults = d.get("config")
                defaults_error = str(d.get("error") or "")
            except ApiError:
                self.defaults = None
            try:
                self._load_models()
            except ApiError:
                self.models = []
        except ApiError as e:
            GLib.idle_add(self._say, "err", str(e))
            return
        GLib.idle_add(self._bootstrap_done, defaults_error)

    def _bootstrap_done(self, defaults_error=""):
        self._fill_form()
        self._apply_config(self.defaults if self.defaults else {"version": 2, "models": [{}]})
        self.saved_json = None
        self._refresh_profiles(select="")
        if defaults_error:
            self._say("warn", f"the defaults file could not be read: {defaults_error}; the form opens empty")
        self._poll_tick()
        return False

    def _poll_tick(self):
        if not self.polling:
            self.polling = True
            self._thread(self._poll_work)
        return True

    def _poll_work(self):
        try:
            st = self.api.state()
        except ApiError:
            GLib.idle_add(self._apply_state, {"state": "offline"})
            self.polling = False
            return
        lines = []
        try:
            r = self.api.logs(None if self.log_cursor == 0 else self.log_cursor)  # the overview reads them too
            lines = r.get("lines", [])
            # the cursor moves here, before the next poll may start: a poll whose lines are still on their way
            # to the view cannot fetch them a second time and append them twice
            self.log_cursor = max(0, int(r.get("last") or 0))
        except ApiError:
            pass
        self.polling = False
        GLib.idle_add(self._apply_state, st, lines)

    def _apply_state(self, st, lines=None):
        self.last_state = st
        state = st.get("state", "stopped")
        self.state_text = state
        self.state_lab.set_text(STATE_TEXT.get(state, state))
        for name in ("ready", "failed", "offline", "loading"):
            self.state_lab.remove_css_class(name)
        if state in ("ready", "failed", "offline", "loading"):
            self.state_lab.add_css_class(state)
        for name in ("s-ready", "s-starting", "s-loading", "s-stopping", "s-failed", "s-offline"):
            self.chip.remove_css_class(name)
        self.chip.add_css_class("s-" + state)
        self.ov_state.set_text(STATE_TEXT.get(state, state))
        for name in ("ready", "failed", "offline", "loading", "starting", "stopping"):
            self.ov_state.remove_css_class(name)
        if state in ("ready", "failed", "offline", "loading"):
            self.ov_state.add_css_class(state)
        percent = (st.get("load") or {}).get("percent")
        loading_pct = state == "loading" and isinstance(percent, (int, float))
        self.pct_lab.set_visible(loading_pct)
        if loading_pct:
            self.pct_lab.set_text(f"{round(percent)}%")
            text = f"loading the model: {round(percent)}%"
        else:
            self.pct_lab.set_text("")
            text = {"stopped": "the server is stopped", "starting": "starting the server…",
                    "stopping": "stopping the server…",
                    "ready": f"ready (pid {st.get('pid')})"}.get(state, STATE_TEXT.get(state, state))
        self.prog_lab.set_text(text)
        self.log_prog.set_text(text)
        self.dash_btn.set_visible(state in ("loading", "ready") and bool(st.get("endpoint")))
        self.out_sum.set_text("" if state == "stopped" else
                              f"{STATE_TEXT.get(state, state)}" + (f" · pid {st.get('pid')}" if st.get("pid") else ""))
        meta = []
        if st.get("endpoint"):
            meta.append(f"API: {st['endpoint']}v1")
        if st.get("engine_bin"):
            meta.append(f"engine: {st['engine_bin']}" + ("" if st.get("engine_bin_found") else " (missing: build Basalt first)"))
        if st.get("data_dir"):
            meta.append(f"profiles: {st['data_dir']}")
        if state == "failed" and st.get("error"):
            meta.append(str(st["error"]))
        self.meta_lab.set_text("   ·   ".join(meta))
        running = state in ("starting", "loading", "ready", "stopping")
        # an offline panel has nothing to start: the Start button waits for the panel to answer again
        self.start_btn.set_sensitive(not running and not self.busy and state != "offline")
        self.start_btn.set_label("Start again" if state == "failed" else "Start Basalt")
        self.stop_btn.set_sensitive(state in ("starting", "loading", "ready") and not self.busy)
        cp = st.get("controller_port")
        if cp and self.port_entry.get_text().strip() != str(cp) \
                and not (self.port_entry.get_state_flags() & Gtk.StateFlags.FOCUSED):
            self.port_entry.set_text(str(cp))
        warning = st.get("port_warning") or ""
        self.warn_box.set_visible(bool(warning) and not self.port_warn_dismissed)
        if warning:
            self.warn_lab.set_text(warning)
        self.running_json = json.dumps(st["running_config"], sort_keys=True) if st.get("running_config") else None
        self._update_notes()
        if lines:
            self._append_log(lines)
        return False

    def _append_log(self, lines):
        buffer = self.log_view.get_buffer()
        vadjust = self.log_view.get_vadjustment()
        at_bottom = vadjust.get_value() + vadjust.get_page_size() >= vadjust.get_upper() - 24
        end = buffer.get_end_iter()
        for e in lines:
            prefix = {"warn": "warning  ", "err": "error  "}.get(e.get("lvl"), "")
            stamp = time.strftime("%H:%M:%S", time.localtime(e.get("t", 0)))
            buffer.insert(end, f"{stamp}  {e.get('src', '')}  {prefix}{e.get('msg', '')}\n")
            self.log_lines += 1
        count = buffer.get_line_count()
        if count > LOG_LINES_MAX:
            buffer.delete(buffer.get_start_iter(), buffer.get_iter_at_line(count - LOG_LINES_MAX))
        if self.log_end_mark is None:
            self.log_end_mark = buffer.create_mark("end", buffer.get_end_iter(), False)
        buffer.move_mark(self.log_end_mark, buffer.get_end_iter())
        if at_bottom:
            self.log_view.scroll_mark_onscreen(self.log_end_mark)
        self.recent.extend(lines)
        del self.recent[:-RECENT_MAX]
        self.ov_activity.set_text("\n".join(
            f"{time.strftime('%H:%M:%S', time.localtime(e.get('t', 0)))}  {e.get('msg', '')}"
            for e in self.recent[-6:][::-1]))