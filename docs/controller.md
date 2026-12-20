# The control panel

A page on this PC only that configures a model pack and starts and stops `basalt serve`, before the server runs and
while it runs. It is not a monitor: the live figures and the hardware stay on the server's own page, which the panel
links to once the server answers; what the server says of itself lives in the panel's Logs page and the window's log
view, which open at the newest line and follow it like a terminal.

<p align="center"><img src="img/controller-overview.png" alt="The Basalt controller window" width="760"></p>

## Start it

```sh
bin/basalt controller                      # the page: http://127.0.0.1:8080
bin/basalt controller --port 8100 --open   # another port, and the browser opens
python -m serve.controller                 # the same page, run from the source tree
```

The panel runs in the source tree, like `basalt serve`, and starts the engine binary beside it (`bin/basalt`,
`bin/basalt.exe` on Windows): build the engine first ([building](building.md)) or pass `--engine-bin`. A given
`--engine-bin` is remembered in the data dir, so later starts -- the daemon's own restarts and the next window --
run the same Basalt again without the flag; a rebuild at that path is picked up as it is. Options:
`--host` (a loopback address only), `--port`, `--data-dir`, `--engine-bin`, `--open`. It prints the address when it
listens, and the server it starts stops with it.

The page is a small app shell: a header (the mark, "Controller", a labelled status chip, the dashboard door and the
panel's own port), a left navigation -- Overview, Model, Generation, Server, Advanced, Logs -- that becomes a
scrollable row on narrow windows, and a persistent launch strip with the selected model, the GPUs, the context, the
endpoint and the one action. Overview is the useful first screen: the profile (pick, save, delete; import or export
a config file by local path behind a menu), the model card with the pack's own metadata, a summary of the
configuration with a jump to each section, and the recent activity. The settings pages hold every field, grouped,
with labels above inputs, units beside values and the warnings kept visible; Logs shows the managed server's output
with the startup progress above it.

## The icon, and the panel's port

The page carries the Basalt mark and a web app manifest: a browser (Chrome, Edge, ...) offers to install it as an
app, which puts its icon in the system's app list and search and lets you pin it to the taskbar or dock. The
dashboard links to the panel too: its footer carries a Controller button whenever the dashboard does not itself
live on the panel's port.

The panel listens on 8080 by default, and `--port` moves it at start; the port control in its header moves the
running panel to another port, and the page then reopens there (anything pinned to the old address keeps the old
one). A port already taken does not keep the panel closed: it moves to the next free one and warns -- in the
terminal and in a banner on the page -- naming what to do about it, end the program that holds the port or choose
a different port for the panel. The server the panel starts takes its port from the config, and Basalt's own
default for that port is 8080 as well: with the panel on 8080, give the server another port. The panel refuses to
start a server on its own port and says so.

## The native window, and the system menu (Linux)

The system's app search lists installed applications, and neither a web page nor a loopback server is one. The
panel therefore also exists as a desktop window: `python3 -m desktop` (the system Python's GTK 4 and libadwaita)
opens the same controller in a window, over the same loopback API, drawn without a browser: Cairo paints it and no
GPU driver loads, so it costs nothing of the VRAM a browser would. The window carries the page's own shell -- a
header with the mark, a labelled status chip and the dashboard door, a left navigation (Overview, Model,
Generation, Server, Advanced, Logs), an overview of profile, model, configuration and status, the same grouped
settings with labels above inputs, the managed server's log, and the persistent launch strip with the one ember
action. It attaches to a panel that already runs on this PC -- the one on the port asked for, or the daemon
panel of this data dir wherever it moved to -- or starts `bin/basalt controller` itself as that daemon.
`--port N` names the address to look for or start, `--size=WxH` the window's first size
(default 880x640, clamped to the monitor, never persisted beyond the startup size -- the window is freely
resizable after startup, down below the first size if you want it smaller), and
`--screenshot=PATH` captures the window for docs and quits.

Put either in `~/.local/share/applications`, then run `update-desktop-database ~/.local/share/applications`:

```ini
[Desktop Entry]
Type=Application
Name=Basalt Controller
Exec=/usr/bin/python3 -m desktop
Path=/path/to/basalt
Icon=/path/to/basalt/serve/web/controller-icon-512.png
```

The window is Linux (GTK 4, libadwaita, PyGObject); the web page stays the cross-platform surface. A Chromium-based
browser (Chrome, Edge) can also install the page as an app of its own, which joins the app list and the search.

A second entry, **BasaltWeb**, opens the browser view instead of the window: `Exec=/usr/bin/python3 -m desktop
--web` with `Terminal=true` and the mark-with-a-globe icon (`serve/web/web-icon-*.png`, which the page's manifest
carries too, so the installed web app wears it). Attached, it opens the running panel and leaves it alone;
started, the terminal stays open and its Ctrl+C ends the panel.

## The terminal

`python3 -m desktop --tui` runs the same controller in the terminal, over the same loopback API, with no browser
and no window toolkit. The contract is the window's -- it attaches to a panel that already runs on this PC, or
starts one as its daemon, and quitting the terminal leaves the panel and the server it started on. `--port N`
names the address to look for or start, as it does for the window.

The screen is built around what a run needs. The Main page carries the three decisions -- model, context and
parallel requests -- then the managed server's expert/weight map and its Start and Stop, with the state below.
Each decision is a row that Left/Right changes and Enter lists or types. The model row also offers **Detect models
in a folder** and **Point at a model file**; the context accepts any token count, and parallel requests stay within
Basalt's own 1..64 bound. A row shows the model's own default beside the value when they differ.

### Terminal expert map

- **Compact preview:** a centered, bounded rectangular grid. Each expert has a tier letter (`V`, `P`, `R`, `S`)
  and a recent-lookup intensity glyph (`░`, `▒`, `▓`, `█`); `!` marks a RAM/SSD read. The grid grows in height
  with the terminal and keeps margins instead of filling the whole screen.
- **Full screen (`e`):** a honeycomb prototype with staggered rows, spaced cells and a responsive balanced aspect
  ratio. The tier legend includes percentages and VRAM/SSD details, and the activity key sits below the grid.
  Press **e** again or **Esc** to return to the compact view; Up/Down and PgUp/PgDn scroll the full view.
- **Decode and Prefill:** the full-screen header shows both speeds in tok/s. It uses live values while generating
  or reading, and the browser's last-request fallbacks otherwise. Prefill fallback ignores requests that read
  fewer than 512 newly read tokens; the labels say **live**, **last request**, or **last read**.
- **Dense models:** the map becomes a **Weights** view, including when `host_weight_bytes` is numeric zero (all
  weights on the GPU). Expert maps and weight maps use only the managed server's ready `/metrics` data; while the
  server is stopped or metrics are unavailable, the TUI says so rather than inventing activity.

Defaults are preserved per model. Picking a registered model loads its stored config exactly -- the settings
its dedicated run script uses. The terminal opens on the running server's own config when one runs, else on
the model it last opened on -- remembered in the data dir's `tui.json` -- else on the first registered model,
else on the machine's `defaults.json`.

Everything else lives on the Settings page: the rest of the form in its groups, the registry, the profiles,
import and export, the engines and the panel's port. **D** detects packs in a folder, **E** chooses the default
Basalt engine, and **e** chooses this model's engine. An empty model engine means the default. Start uses an explicit
model engine immediately; **R** also saves it in the registered model. The Logs page follows the server's output like
a terminal: scrolling back pauses it, and it follows the newest line again a moment after the last scroll; f toggles
following. `?` lists the keys; in short: Tab and 1-3 move between the pages, Up/Down move over the rows, Enter acts on
the focused row, Left/Right flip the model, step the context and the parallel requests and cycle a select's options,
**e** opens the full-screen expert map, s and x start and stop the server from any page, PgUp/PgDn move a page at a
time, Esc closes, cancels, clears or leaves the full-screen map, and q quits. On the Settings page, p/S/d pick, save and delete a profile, M/R/F pick, register and forget a registered model,
i/o import and export a config file, and m moves the panel's port. Folder detection scans the named folder's immediate
`.basalt` files, reads their headers, and registers new packs using the current form as their settings template.
Existing pack paths are left untouched,
including their settings and engine overrides. An unreadable pack is reported and skipped. New detections have no
per-model engine override, so they use the default engine until **e** or **R** gives one.

The look is the page's own, translated into a terminal. Basalt's tokens are the ones `serve/web/app.css` states,
at the 256-colour entry nearest each; its hairlines stand in for its borders and boxes, its ember marks the
current page and Start, and its raised surface is what a selected row wears. The screen's ground is Basalt's,
so the panels read the same whatever the terminal's theme is. A terminal with no 256-colour palette keeps the
structure in bold and reverse, and one that is not UTF-8 draws plain ASCII instead: no meaning rests on a mark
alone, since a warning and the state say themselves in words.

Nothing runs off the edge of the screen, and nothing important gives up its place to fit: a note too long to
sit under the buttons takes a row of its own, a field's hint folds under the field, a log line and a banner's
message fold rather than losing their ending, and a picker on a short screen keeps the keys it acts on and
shows fewer of its rows. The screen is measured in cells rather than in characters, so a model path or an
alias in any script fits, and the caret stands on the character it is beside. A page that fits keeps every row
of it, markers included only for a row really left out of sight.

The terminal needs Python's curses module, which Linux and macOS ship and Windows gets from `windows-curses`;
without it the launcher says so and points at `--web`. It asks for a terminal of at least 40x12.

What the three ask of the system: the panel runs on Python 3.12 or newer (Ubuntu 24.04 and newer ship it; on an
older system the panel says so in one line, and the window shows what the panel said), the window needs PyGObject
with GTK 4 and libadwaita (`python3-gi`, `gir1.2-gtk-4.0`, `gir1.2-adw-1` on Ubuntu), and the terminal needs
Python's curses module. The web page needs only a browser.

## Profiles and config files

- A profile is a version 2 Basalt config: `bin/basalt serve --config FILE` takes a saved profile as it is. Profiles
  and the run configs live under the data dir: `~/.local/share/basalt/controller` on Linux (`$XDG_DATA_HOME`
  honoured), `%LOCALAPPDATA%\Basalt\controller` on Windows; `--data-dir` moves them.
- **Import** reads a config file from a local path the user names; the pack is never uploaded or copied. Relative
  `model`, `tokenizer` and `image-dir` paths resolve against the imported file, Basalt's rule for a config file's
  directory, and the panel says what it resolved. **Export** writes the config to a `.json` path of your choosing.
- Settings the form does not edit are kept: the page lists them under Advanced and writes them back untouched,
  including further entries of a multi-model config (the form edits the first model). A config the panel cannot
  round-trip is refused with Basalt's own message: an unknown top-level key, an `api-key`, a version 1 file.
- An empty field is an omitted option, so Basalt keeps its own defaults; the placeholders say which default (the
  engine's, or the pack's own sampling, read from the file). Units and automatic values are in each field's hint.
- An API key is not a panel setting: Basalt refuses `api-key` in a config file, and the panel holds and sends no
  key. An authenticated server is started outside the panel, with `--api-key-file` ([running](running.md)).

## Starting and stopping

Start validates with Basalt's own parser before anything spawns: option values and their ranges, the blocks a
setting may sit in, the GPU rules, the model file's presence and a free port. Errors come back as Basalt words them
(`argument --max-running: expected 1..64, not 99`). Then the panel runs `bin/basalt serve --config FILE` as a child
process, with a structured argument list and never a shell.

The state follows the process and its `/health`: Starting, Loading with the percent, Ready, Stopping, Failed with
the exit status and the last lines. The dashboard link and the API endpoint appear once the server answers.

Stop ends the server the panel started, through the server's own stop path, and ends it outright if it lingers. A
process that merely holds the server's port is never touched, and a port already taken is refused before the start.

**The window closes; the model stays.** Closing the GUI window does not stop the server: the window says so before
it closes, the panel it started stays on as its background daemon, and the server stays in its scope. Only the
Start and Stop buttons start and stop the server; opening the controller again attaches to that panel, sees the
running server and reaches it with the Stop button. A daemon panel with no server and no request for the state for
a couple of minutes ends quietly by itself; an explicit signal to the panel itself (Ctrl+C in a terminal that runs
it) still stops the server through the server's own stop path. What the panel keeps of the server's output is
bounded: the last 2000 lines, in memory.

**Sturdy, and no log file.** On Linux the managed server runs in its own systemd user scope
(`systemd-run --user --scope`), so systemd-oomd kills the server under memory pressure instead of whatever desktop
the panel lives in -- the arrangement a personal run script would give it. The death signal for that wrapper is
then SIGTERM, which systemd-run forwards into the scope, so the server ends the clean way even when the panel is
killed outright; elsewhere, or where systemd is not there, the server runs as the panel's direct child as before.
The server's output lives only in memory: a bounded buffer feeds the page and the window's log view, and nothing
is written to disk. The only file a start writes is the run's config snapshot, kept for post-mortems, as a run
script's config file is.

**Registered models.** The dropdown on the starting page lists the packs registered in the data directory's
models.json: a display name and the v2 config it carries. The model page registers whatever the form now holds --
pack path, alias and settings -- under a name, validated by Basalt's own parser before it is stored; picking a name
in the dropdown loads its path and settings back into the form. A machine whose defaults.json describes a pack gets
that pack in the dropdown on the first start, and what is registered is never overwritten; Forget removes an entry.

A registered model may also name its own engine: `engine_bin` beside `config` in its models.json entry (or in the
`POST /api/models` body), the Basalt binary that runs its pack -- for an architecture the panel's engine does not
have yet, such as one still on a branch. Any start of that pack file runs on it, from the page, the window or the
terminal, whatever name the start carries; the header's engine line shows the running server's engine. Registering
the model again from the form keeps the engine it had; `"engine_bin": ""` clears it. A model file whose
architecture the panel's own server does not know still reads as a model file (name, architecture, size), with no
verdict on its vision.

The TUI's **E** control changes the panel's default engine and remembers it in `engine-bin.json`; an empty path
restores the built-in `bin/basalt` path. The start precedence is an explicit per-run engine, then the registered
pack's `engine_bin`, then this default. The same choice is available to API clients as `GET /api/engine` and
`POST /api/engine` with `{"engine_bin": "..."}`. Folder detection is `POST /api/models/detect` with `path` and the
current `config` template. It only scans the folder the user named and never copies a pack.

## Security

- The panel binds a loopback address only (`127.0.0.1`, `localhost`, `::1`); a `--host` beyond this PC is refused.
  It is a local control surface: it starts processes and writes files.
- Every answer carries no-store, no framing and no CORS headers. A mutation needs a loopback peer, a JSON body and
  this page's own origin, so no other web page reaches the API whatever its host; a DNS-rebinding page carries its
  own site's name in `Host` and fails the Host check, as the server's own check does.
- The panel runs no command you did not type into the form, and reads only what you name: the model file's header
  (its name, architecture, vision projector and sampling defaults), the config file you import, the file you export
  to. Profile names stay inside the data dir.

## Limits

- One model per profile in the form; several models are a config file's `models` list, and the panel keeps the
  entries it does not show.
- Windows: stopping first offers the server its console stop, then ends the process; the engine dies with the
  server either way. Idle sleep and the RAM parking of several models are the server's own Linux-only features.
- A personal run script is not an interface: the panel reads config files, never a shell script.
- Benchmarks stay in `basalt-bench` ([running](running.md)).

## Authorship

The control panel -- the page, the native window and the panel between them -- was coded by Qwen4-35B
(`qwen4-35b-a3b`), an AI coding agent working from a human maintainer's direction.