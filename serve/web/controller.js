"use strict";
/* The control panel's page. The form is a view of one Basalt v2 config object: fields read and write their keys
   in it (a model entry, the shared "engine" block or "server"), everything the form does not edit stays in the
   object untouched, and every action sends the object back, where Basalt's own parser validates it. An omitted
   field is an absent key, so Basalt keeps its own defaults. */

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const clock = (ms) => new Date(ms).toLocaleTimeString(undefined, { hour12: false });
const giB = (n) => `${(n / 1024 ** 3).toFixed(1)} GiB`;
/* A path's last part, whichever of the two separators the platform that wrote it used: a Windows path
   C:\models\foo.basalt ends in foo.basalt like any other. */
const baseName = (p) => {
  const i = Math.max(String(p).lastIndexOf("/"), String(p).lastIndexOf("\\"));
  return i < 0 ? String(p) : String(p).slice(i + 1);
};

/* The same object as one string whatever order its keys arrived in: a config that differs from another only
   in the order its keys came in is the same config, and the notes must not cry wolf over that. */
function stableJson(x) {
  if (Array.isArray(x)) return "[" + x.map(stableJson).join(",") + "]";
  if (x !== null && typeof x === "object")
    return "{" + Object.keys(x).sort().map((k) => JSON.stringify(k) + ":" + stableJson(x[k])).join(",") + "}";
  return JSON.stringify(x);
}

/* One field: the config key (as Basalt writes it), the section it lives in, and its control. The definitions
   themselves come from the panel's /api/fields, so the web page and the native window share one source. */
let FIELDS = [];
const GROUPS = { model: "#g-model", sample: "#g-sample", server: "#g-server", mem: "#g-mem", draft: "#g-draft" };
const SECTIONS = { entry: "models[0]", engine: "engine", server: "server" };
const BIG_CONTEXT = 131072;                    // above this, the KV cache and a long conversation are worth a word
const INT_RE = /^[+-]?[0-9]+$/;
const FLOAT_RE = /^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/;

let base = null;                 // the config object the form edits (imported or loaded), kept for preservation
let savedJson = null;            // the config as last saved or loaded, for the unsaved note
let runningJson = null;          // the config the running server was started with
let modelInfo = null;            // what /api/model-info last said about the model field
let busy = false;                // an action is in flight: no second click
let portWarnDismissed = false;   // the taken-port banner, dismissed by hand for this visit
let state = { state: "stopped" };
let defaultsCfg = null;         // the data dir's defaults.json, what a new settings page opens with
let defaultsError = "";         // what the panel said when that file could not be read
let logCursor = 0;
let infoGeneration = 0;          // invalidates model-info answers from an older path
let profileGeneration = 0;       // invalidates profile answers from an older selection
let profileRequest = "";
let currentPage = "overview";   // which workspace page the shell shows
const RECENT = [];              // the last few log lines, for the overview's activity card
const PAGE_IDS = ["overview", "model", "generation", "server", "advanced", "logs"];
const PAGE_OF = { model: "model", sample: "generation", server: "server", mem: "advanced", draft: "advanced" };
const SVGNS = "http://www.w3.org/2000/svg";

/* ---- the form ---- */
function inputOf(f) { return document.getElementById("f-" + f.key); }
function hintOf(f) { return document.getElementById("h-" + f.key); }

function buildForm() {
  for (const f of FIELDS) {
    const box = el("div", "fld" + (f.wide ? " fld-wide" : ""));
    const lab = el("label", null);
    lab.htmlFor = "f-" + f.key;
    lab.append(document.createTextNode(f.label));
    if (f.unit) lab.append(el("span", "u", f.unit));
    let input;
    if (f.type === "select" || f.type === "tri") {
      input = el("select");
      for (const [v, t] of f.options) {
        const o = el("option", null, t);
        o.value = v;
        input.append(o);
      }
    } else {
      input = el("input");
      input.type = "text";                        // a number input turns garbage into "", silently: the form wants the words
      if (f.type === "int") input.inputMode = "numeric";
      if (f.type === "float") input.inputMode = "decimal";
      if (f.ph) input.placeholder = f.ph;
      input.spellcheck = false;
      input.autocomplete = "off";
    }
    input.id = "f-" + f.key;
    const hint = el("div", "hint", f.hint);
    hint.id = "h-" + f.key;
    box.append(lab, input, hint);
    $(GROUPS[f.group]).append(box);
    input.addEventListener("input", onFieldChange);
    input.addEventListener("input", invalidateProfileLoad);
    input.addEventListener("change", invalidateProfileLoad);
    if (f.key === "model") {
      // what the pack says follows the typed path; fetchModelInfo debounces itself
      input.addEventListener("input", fetchModelInfo);
      input.addEventListener("change", fetchModelInfo);
    }
  }
}

function fieldSection(cfg) {
  if (!Array.isArray(cfg.models) || !cfg.models.length || typeof cfg.models[0] !== "object" || cfg.models[0] === null)
    cfg.models = [{}];
  if (typeof cfg.engine !== "object" || cfg.engine === null || Array.isArray(cfg.engine)) cfg.engine = {};
  if (typeof cfg.server !== "object" || cfg.server === null || Array.isArray(cfg.server)) cfg.server = {};
  return { entry: cfg.models[0], engine: cfg.engine, server: cfg.server };
}

/* A field's value as the form shows it: the model entry's own key wins over the shared engine's, Basalt's
   precedence. An entry-section field reads the shared engine when the entry carries no key of its own --
   the engine value is what Basalt would use, and losing it from the form would lose it from the export.
   Absent everywhere: "" (omitted). */
function readValue(cfg, f) {
  const s = fieldSection(cfg);
  const home = f.where === "entry" ? "engine" : f.where;
  let v = (f.key in s.entry) ? s.entry[f.key] : s[home][f.key];
  if (v === undefined || v === null) return "";
  if (f.type === "tri") return v === true ? "true" : v === false ? "false" : String(v);
  if (typeof v === "boolean") return String(v);
  return String(v);
}

/* The config as the form says it. With one model, every form field is cleared from every section and the
   fields with values set at their canonical one, so a stale copy of a key cannot win over the form. With
   several models a key keeps the section the file put it in: moving the first model's key into the shared
   engine would apply it to every other model, and moving a shared engine key into the first model would
   take its default away from them. */
function buildConfig() {
  const cfg = base ? JSON.parse(JSON.stringify(base)) : { version: 2, models: [{}] };
  if (cfg.version === undefined) cfg.version = 2;
  const s = fieldSection(cfg);
  const shared = Array.isArray(cfg.models) && cfg.models.length > 1;
  const errors = [];
  for (const f of FIELDS) {
    const input = inputOf(f);
    const raw = (input.value || "").trim();
    if (!raw) {
      // an empty field is an omitted option: the key goes from every section the form controls
      delete s.entry[f.key];
      delete s.engine[f.key];
      delete s.server[f.key];
      continue;
    }
    let where = f.where;
    if (shared && f.where !== "server") {
      where = (f.key in s.entry) ? "entry" : (f.key in s.engine) ? "engine" : f.where;
    }
    let v;
    if (f.type === "int") {
      if (!INT_RE.test(raw)) {
        errors.push(`${f.label}: expected a whole number, not ${raw}`);
        continue;
      }
      v = Number(raw);
      if (!Number.isInteger(v)) {
        errors.push(`${f.label}: expected a whole number, not ${raw}`);
        continue;
      }
    } else if (f.type === "float") {
      if (!FLOAT_RE.test(raw)) {
        errors.push(`${f.label}: expected a number, not ${raw}`);
        continue;
      }
      v = Number(raw);
      if (!Number.isFinite(v)) {
        errors.push(`${f.label}: expected a number, not ${raw}`);
        continue;
      }
    } else if (f.type === "tri") {
      if (raw !== "true" && raw !== "false") {
        errors.push(`${f.label}: expected true or false, not ${raw}`);
        continue;
      }
      v = raw === "true";
    } else {
      v = raw;
    }
    // Only a valid value clears the old copies. A bad edit must not erase the setting it could not parse.
    if (!shared) {
      delete s.entry[f.key];
      delete s.engine[f.key];
      delete s.server[f.key];
    }
    s[where][f.key] = v;
  }
  return { cfg, errors };
}

function invalidateProfileLoad() {
  profileGeneration += 1;
  profileRequest = "";
}

function applyConfig(cfg) {
  invalidateProfileLoad();
  base = cfg;
  for (const f of FIELDS) {
    const input = inputOf(f);
    if (f.type === "select" || f.type === "tri") {
      // a value the form does not offer (an imported setting outside its list) stays offered, so saving keeps it
      for (const o of [...input.options]) if (o.dataset.extra) o.remove();
      const v = readValue(cfg, f);
      if (v && ![...input.options].some((o) => o.value === v)) {
        const o = el("option", null, `${v} (kept from the file)`);
        o.value = v;
        o.dataset.extra = "1";
        input.append(o);
      }
    }
    input.value = readValue(cfg, f);
  }
  fillPlaceholders();
  showKept();
  onFieldChange();
  fetchModelInfo();
}

/* The settings an imported file keeps but the form does not edit: listed, never touched. */
function showKept() {
  const kept = $("#kept");
  kept.textContent = "";
  if (!base) return;
  const s = fieldSection(base);
  const known = new Set(FIELDS.map((f) => f.key));      // every key the form reads, wherever the file put it
  for (const [where, section] of Object.entries(s)) {
    for (const [k, v] of Object.entries(section)) {
      if (known.has(k)) continue;
      kept.append(el("div", null, `${SECTIONS[where]}.${k} = ${JSON.stringify(v)}`));
    }
  }
  for (let i = 1; i < (Array.isArray(base.models) ? base.models.length : 0); i++) {
    kept.append(el("div", null, `models[${i}]: kept untouched; the form edits the first model only`));
  }
  for (const [k, v] of Object.entries(base)) {
    if (!["version", "models", "engine", "server"].includes(k)) kept.append(el("div", null, `${k} = ${JSON.stringify(v)}`));
  }
}

/* Placeholders say what Basalt or the pack keeps when the field is empty; the pack's own sampling defaults,
   read from the file, stand in for the engine's. */
function fillPlaceholders() {
  const pack = (modelInfo && modelInfo.sampling) || {};
  const byKey = { temperature: "temperature", "top-p": "top_p", "top-k": "top_k", "min-p": "min_p",
                  "repetition-penalty": "repetition_penalty", "penalty-last-n": "penalty_last_n" };
  for (const f of FIELDS) {
    const input = inputOf(f);
    if (f.type === "select" || f.type === "tri") continue;
    const pk = byKey[f.key];
    if (pk && pack[pk] !== undefined && pack[pk] !== null) input.placeholder = `the model's: ${pack[pk]}`;
    else if (f.key === "alias" && modelInfo && modelInfo.name) input.placeholder = modelInfo.name;
  }
}

/* ---- warnings over the form: what Basalt will refuse, and what is worth a word before it runs ---- */
function setHint(f, cls, text) {
  const h = hintOf(f);
  h.className = "hint" + (cls ? " " + cls : "");
  h.textContent = text || f.hint;
}

function onFieldChange() {
  const byKey = Object.fromEntries(FIELDS.map((f) => [f.key, f]));
  const v = (k) => (inputOf(byKey[k]).value || "").trim();
  // the model file
  const mf = byKey.model;
  if (modelInfo && modelInfo.error) setHint(mf, "err", modelInfo.error);
  else if (modelInfo && modelInfo.exists) {
    const bits = [modelInfo.arch, modelInfo.size ? giB(modelInfo.size) : null].filter(Boolean);
    setHint(mf, "ok", `${modelInfo.name || "model file"} · ${bits.join(" · ")}`);
  } else setHint(mf, null, mf.hint);
  // vision against the pack
  const vis = byKey.vision;
  const mode = v("vision").toLowerCase();
  if (modelInfo && modelInfo.vision && mode && mode !== "off") {
    if (!modelInfo.vision.projector) setHint(vis, "err", "this model file has no vision projector; Basalt refuses vision at start");
    else if (modelInfo.vision.engine_only && mode !== "dynamic")
      setHint(vis, "warn", "this model family reads images with dynamic only");
    else setHint(vis, null, vis.hint);
  } else setHint(vis, null, vis.hint);
  // a large context
  const ctx = Number(v("max-context"));
  setHint(byKey["max-context"], ctx > BIG_CONTEXT ? "warn" : null,
          ctx > BIG_CONTEXT
            ? `A context of ${ctx} tokens is large: the KV cache grows with it and one long conversation can hold most of the pool. Basalt's memory floors still apply.`
            : byKey["max-context"].hint);
  // the GPU rules Basalt checks at start: a mode needs two or more cards named, shares need two or more
  // cards, and gpu "all" leaves the card count to the engine, so it warns of nothing
  const gpu = v("gpu"), mode2 = v("gpu-mode"), share = v("gpu-share");
  const cards = gpu === "all" ? null : (gpu ? gpu.split(",").filter(Boolean).length : 1);
  const shown = gpu || "0";
  const modeBad = cards !== null && cards > 1 && !mode2
    ? `gpu names ${cards} cards: Basalt needs a gpu-mode (peer, split, tensor or pool)`
    : cards === 1 && mode2
      ? `gpu-mode ${mode2}: gpu names one card (gpu "${shown}"); a mode needs two or more`
      : null;
  setHint(byKey["gpu-mode"], modeBad ? "err" : null, modeBad || byKey["gpu-mode"].hint);
  const shareBad = cards === 1 && share
    ? `gpu-share: gpu names one card (gpu "${shown}"); shares need two or more`
    : mode2 === "pool" && share
      ? "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica"
      : null;
  setHint(byKey["gpu-share"], shareBad ? "err" : null, shareBad || byKey["gpu-share"].hint);
  // the server's address
  const host = v("host");
  setHint(byKey.host, host && !["127.0.0.1", "localhost", "::1"].includes(host) ? "warn" : null,
          host && !["127.0.0.1", "localhost", "::1"].includes(host)
            ? "This listens beyond this PC: the server warns that it is open to the network without an API key, and the panel does not set one."
            : byKey.host.hint);
  // the port
  const port = Number(v("port"));
  setHint(byKey.port, Number.isInteger(port) && port === state.controller_port ? "err" : null,
          Number.isInteger(port) && port === state.controller_port
            ? `That is the panel's own port (${state.controller_port}); give the server another, or move the panel with the port control in the header`
            : byKey.port.hint);
  updateSummary();
  updateNotes();
  updateOverview();
}

/* ---- the shell: one page at a time, and where each field's section lives ---- */
function showPage(name) {
  currentPage = name;
  for (const b of document.querySelectorAll(".ctl-nav-b")) {
    if (b.dataset.page === name) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  for (const p of document.querySelectorAll(".ctl-page")) p.hidden = p.id !== "page-" + name;
  history.replaceState(null, "", "#" + name);
  $(".ctl-main").scrollTop = 0;
  if (name === "logs") $("#log").scrollTop = $("#log").scrollHeight;   // a terminal opens at its newest line
  if (name === "logs" || ["starting", "loading", "stopping"].includes(state.state)) pollLogs();
}

/* ---- the overview: the model card, the configuration summary and the recent activity, from real state ---- */
function updateOverview() {
  if (!FIELDS.length) return;
  const v = (k) => (document.getElementById("f-" + k)?.value || "").trim();
  const byKey = Object.fromEntries(FIELDS.map((f) => [f.key, f]));
  const model = v("model");
  $("#ov-name").textContent = (modelInfo && modelInfo.name) || (model ? baseName(model) : "no model yet");
  $("#ov-path").textContent = model || "—";
  const chips = $("#ov-chips");
  chips.textContent = "";
  if (modelInfo && modelInfo.error) chips.append(el("span", "chip err", modelInfo.error));
  else if (modelInfo && modelInfo.exists) {
    if (modelInfo.arch) chips.append(el("span", "chip", modelInfo.arch));
    if (modelInfo.size) chips.append(el("span", "chip", giB(modelInfo.size)));
    if (modelInfo.vision && modelInfo.vision.projector) chips.append(el("span", "chip ok", "vision projector"));
  }
  const rows = $("#ov-rows");
  rows.textContent = "";
  const addRow = (label, value, key) => {
    rows.append(el("dt", null, label), el("dd", null, value));
    const b = el("button", "ctl-btn plain small");
    b.type = "button";
    b.textContent = "edit";
    b.addEventListener("click", () => showPage(key && byKey[key] ? PAGE_OF[byKey[key].group] : "server"));
    rows.append(b);
  };
  addRow("GPU", v("gpu") || "default", "gpu");
  addRow("Context", v("max-context") ? `${v("max-context")} tokens` : "default 8192", "max-context");
  addRow("Concurrency", v("max-running") || "the model's most", "max-running");
  addRow("KV format", v("kv") || "the model's", "kv");
  addRow("Endpoint", `http://${urlHost(v("host") || "127.0.0.1")}:${v("port") || "8080"}/`, "port");
}

/* ---- the summary strip ---- */
function urlHost(h) {
  const x = !h || h === "0.0.0.0" || h === "::" ? "127.0.0.1" : h;
  return x.includes(":") && !x.startsWith("[") ? `[${x}]` : x;
}

function updateSummary() {
  const v = (k) => (document.getElementById("f-" + k)?.value || "").trim();
  const model = v("model");
  $("#s-model").textContent = model ? baseName(model) : "none";
  $("#s-gpu").textContent = v("gpu") || "default";
  $("#s-ctx").textContent = v("max-context") ? `${v("max-context")} tokens` : "default 8192";
  const host = v("host") || "127.0.0.1", port = v("port") || "8080";
  $("#s-end").textContent = `http://${urlHost(host)}:${port}/`;
}

function updateNotes() {
  const note = $("#s-note");
  const cfgJson = stableJson(buildConfig().cfg);
  const running = state.state === "starting" || state.state === "loading" || state.state === "ready" || state.state === "stopping";
  if (running && runningJson && cfgJson !== runningJson) {
    note.hidden = false;
    note.className = "note";
    note.textContent = "the settings changed: stop and start again to apply them";
  } else if (!running && savedJson && cfgJson !== savedJson) {
    note.hidden = false;
    note.className = "note";
    note.textContent = "unsaved changes to this profile";
  } else {
    note.hidden = true;
  }
}

/* ---- messages ---- */
function bannerIcon(kind) {
  const ic = document.createElementNS(SVGNS, "svg");
  ic.setAttribute("class", "ic");
  ic.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVGNS, "use");
  use.setAttribute("href", "#" + (kind === "ok" ? "i-check" : kind === "err" ? "i-x" : "i-warn"));
  ic.append(use);
  return ic;
}

function showMsg(kind, title, items) {
  const m = $("#msg");
  m.hidden = false;
  m.dataset.k = kind;
  m.textContent = "";
  const bd = el("div", "bd");
  bd.append(el("b", null, title));
  if (items && items.length) {
    const ul = el("ul");
    for (const x of items) ul.append(el("li", null, String(x)));
    bd.append(ul);
  }
  m.append(bannerIcon(kind), bd);
}
function hideMsg() { $("#msg").hidden = true; }

/* ---- registered models: the dropdown on the overview, the register row on the model page ---- */
let MODELS = [];
async function loadModels() {
  try { MODELS = (await api("GET", "/api/models")).models || []; } catch { MODELS = []; }
  const sel = $("#model-select");
  const keep = sel.value;
  sel.textContent = "";
  sel.append(new Option("— none registered —", ""));
  for (const m of MODELS) sel.append(new Option(m.name, m.name));
  if (MODELS.some((m) => m.name === keep)) sel.value = keep;
  $("#forget-model").disabled = !sel.value;
}
async function registerModel() {
  const name = $("#reg-name").value.trim();
  const built = buildConfig();
  if (built.errors.length) return showMsg("err", "the form has mistakes", built.errors);
  if (!name) return showMsg("err", "a registered model needs a name", []);
  try {
    await api("POST", "/api/models", { name, config: built.cfg });
    $("#reg-name").value = "";
    await loadModels();
    $("#model-select").value = name;
    $("#forget-model").disabled = false;
    showMsg("ok", `registered ${name}`, ["the dropdown on the overview now carries it"]);
  } catch (e) {
    showMsg("err", "cannot register the model", e.errors || [e.message]);
  }
}

/* ---- the API ---- */
async function api(method, url, body) {
  const opt = { method, headers: {} };
  // every mutation answers only JSON: the header goes with DELETE too, which carries no body
  if (method !== "GET") opt.headers["Content-Type"] = "application/json";
  if (body !== undefined) opt.body = JSON.stringify(body);
  const r = await fetch(url, opt);
  let obj = null;
  try { obj = await r.json(); } catch { /* no body */ }
  if (!r.ok) {
    const err = obj && (obj.errors || (obj.error && obj.error.message)) ? (obj.errors || [obj.error.message]) : [`HTTP ${r.status}`];
    throw Object.assign(new Error(Array.isArray(err) ? err.join("\n") : String(err)), { errors: Array.isArray(err) ? err : [err], status: r.status });
  }
  return obj;
}

/* ---- the model file's own words ---- */
let infoTimer = null;
function currentModelPath() {
  const field = FIELDS.find((f) => f.key === "model");
  return field ? (inputOf(field).value || "").trim() : "";
}
function fetchModelInfo() {
  clearTimeout(infoTimer);
  infoTimer = null;
  const generation = ++infoGeneration;
  const path = currentModelPath();
  modelInfo = null;                       // clear old pack words as soon as the path changes
  fillPlaceholders();
  onFieldChange();
  if (!path) return;
  infoTimer = setTimeout(async () => {
    infoTimer = null;
    let info;
    try {
      info = await api("GET", "/api/model-info?path=" + encodeURIComponent(path));
    } catch (e) {
      info = { error: e.message };
    }
    if (generation !== infoGeneration || path !== currentModelPath()) return;
    modelInfo = info;
    fillPlaceholders();
    onFieldChange();
  }, 350);
}

/* ---- profiles, import, export ---- */
async function refreshProfiles(select) {
  const r = await api("GET", "/api/profiles");
  const sel = $("#prof");
  const keep = sel.value;
  sel.textContent = "";
  const first = el("option", null, "New settings (not saved)");
  first.value = "";
  sel.append(first);
  for (const p of r.profiles || []) {
    const o = el("option", null, p.error ? `${p.name} (unreadable)` : `${p.name} — ${p.alias || (p.model ? baseName(p.model) : "no model")}:${p.port}`);
    o.value = p.name;
    sel.append(o);
  }
  const want = select !== undefined ? select : keep;
  sel.value = want;
  if (sel.value !== want) sel.value = keep;      // the wanted name is gone: back to what was selected
  $("#del").disabled = !sel.value;
}

async function loadProfile(name) {
  const generation = ++profileGeneration;
  profileRequest = name;
  let r;
  try {
    r = await api("GET", "/api/profile?name=" + encodeURIComponent(name));
  } catch (e) {
    if (generation === profileGeneration && profileRequest === name) throw e;
    return;
  }
  if (generation !== profileGeneration || profileRequest !== name) return;
  // applyConfig invalidates this request as a config replacement; keep it outside the fetch catch so a
  // malformed answer is still reported instead of looking like a stale response.
  applyConfig(r.config);
  // the note compares the form's canonical rebuild against what was loaded: a file that keeps a form key
  // somewhere else, or in another order, is the same settings, and must not read as unsaved changes
  savedJson = stableJson(buildConfig().cfg);
  updateNotes();
  $("#pname").value = name;
  hideMsg();
}

async function saveProfile() {
  const name = ($("#pname").value || "").trim();
  const built = buildConfig();
  if (built.errors.length) return showMsg("err", "the form has mistakes", built.errors);
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(name))
    return showMsg("err", "name the profile", ["1..64 letters, digits, dots, dashes or underscores, starting with a letter or digit"]);
  try {
    await api("POST", "/api/profiles", { name, config: built.cfg });
  } catch (e) {
    return showMsg("err", "Basalt refused the config", e.errors || [e.message]);
  }
  base = built.cfg;
  savedJson = stableJson(built.cfg);
  await refreshProfiles(name);
  showMsg("ok", "saved", [`profile ${name} saved; Basalt validates it on every start`]);
}

async function deleteProfile() {
  const name = $("#prof").value;
  if (!name) return;
  if (!confirm(`Delete the profile ${name}? The model pack is not touched.`)) return;
  try {
    await api("DELETE", "/api/profiles?name=" + encodeURIComponent(name));
  } catch (e) {
    return showMsg("err", "cannot delete", e.errors || [e.message]);
  }
  $("#pname").value = "";
  // the deleted profile is gone from the dropdown and must not stay in the form either: back to new settings
  savedJson = null;
  applyConfig(defaultsCfg ? JSON.parse(JSON.stringify(defaultsCfg)) : { version: 2, models: [{}] });
  await refreshProfiles("");
  showMsg("ok", "deleted", [`profile ${name} deleted`]);
}

async function importConfig() {
  const path = ($("#imp").value || "").trim();
  if (!path) return showMsg("err", "name the config file", ["enter the local path of a v2 Basalt config JSON"]);
  let r;
  try {
    r = await api("POST", "/api/config/import", { path });
  } catch (e) {
    return showMsg("err", "cannot import", e.errors || [e.message]);
  }
  applyConfig(r.config);
  // the import is new settings: it must not stay tied to the profile that was selected, or a later Save
  // would overwrite that profile with the imported config
  const stem = baseName(path).replace(/\.json$/i, "").replace(/[^A-Za-z0-9._-]/g, "_");
  $("#prof").value = "";
  $("#del").disabled = true;
  $("#pname").value = stem.slice(0, 64);
  savedJson = stableJson(buildConfig().cfg);
  updateNotes();
  showMsg("ok", "imported", (r.notes && r.notes.length ? r.notes : ["the config loaded; settings the form does not edit are kept"]));
}

async function exportConfig(overwrite) {
  const path = ($("#exp").value || "").trim();
  if (!path) return showMsg("err", "name the export file", ["enter a local path ending in .json"]);
  if (!path.toLowerCase().endsWith(".json")) return showMsg("err", "the export file", ["the path must end in .json"]);
  const built = buildConfig();
  if (built.errors.length) return showMsg("err", "the form has mistakes", built.errors);
  try {
    const r = await api("POST", "/api/config/export", { path, config: built.cfg, overwrite: !!overwrite });
    showMsg("ok", "exported", [`${r.exported} is a v2 config: bin/basalt serve --config ${r.exported}`]);
  } catch (e) {
    if (e.status === 409 && !overwrite && confirm(`${e.message}\n\nReplace it?`)) return exportConfig(true);
    showMsg("err", "cannot export", e.errors || [e.message]);
  }
}

async function movePanel() {
  if (busy) return showMsg("warn", "one action at a time", ["the panel is busy with another action; wait for it to finish"]);
  const port = Number($("#panel-port").value);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return showMsg("err", "the panel's port", ["a whole number 1..65535"]);
  busy = true;
  renderButtons();
  try {
    const r = await api("POST", "/api/panel-port", { port });
    if (r.moved) {
      showMsg("ok", "the panel moves", [`http://${urlHost(location.hostname)}:${port}/ -- this page reopens there; a pinned icon keeps the old address`]);
      setTimeout(() => { location.href = `http://${urlHost(location.hostname)}:${port}/`; }, 1600);
    } else {
      showMsg("ok", "already there", [`the panel listens on ${port}`]);
    }
  } catch (e) {
    showMsg("err", "the panel cannot move", e.errors || [e.message]);
  } finally {
    busy = false;
    renderButtons();
  }
}

/* ---- start, stop, the state ---- */
async function startServer() {
  if (busy) return showMsg("warn", "one action at a time", ["the panel is busy with another action; wait for it to finish"]);
  const built = buildConfig();
  const problems = [...built.errors];
  const model = (inputOf(FIELDS.find((f) => f.key === "model")).value || "").trim();
  if (!model) problems.push("name the model file first");
  if (problems.length) return showMsg("err", "the form has mistakes", problems);
  busy = true;
  renderButtons();
  try {
    const r = await api("POST", "/api/start", { config: built.cfg, name: $("#prof").value || $("#pname").value.trim() });
    hideMsg();
    // the panel resolved the form's relative paths into the run config: the form keeps what it runs, so a
    // clean start does not read as changed settings
    const run = r && r.status && r.status.running_config;
    if (run && Array.isArray(run.models) && run.models[0] && typeof run.models[0].model === "string" && run.models[0].model) {
      base = run;
      inputOf(FIELDS.find((f) => f.key === "model")).value = run.models[0].model;
    } else {
      base = built.cfg;
    }
    onFieldChange();
    await poll();
  } catch (e) {
    showMsg("err", "Basalt refused the start", e.errors || [e.message]);
  } finally {
    busy = false;
    renderButtons();
  }
}

async function stopServer() {
  if (busy) return showMsg("warn", "one action at a time", ["the panel is busy with another action; wait for it to finish"]);
  busy = true;
  renderButtons();
  try {
    await api("POST", "/api/stop", {});
  } catch (e) {
    showMsg("err", "cannot stop", e.errors || [e.message]);
  } finally {
    busy = false;
    await poll();
  }
}

const STATE_TEXT = { stopped: "Stopped", starting: "Starting", loading: "Loading", ready: "Ready",
                     stopping: "Stopping", failed: "Failed", offline: "Controller offline" };

function renderButtons() {
  const s = state.state;
  const running = ["starting", "loading", "ready", "stopping"].includes(s);
  const mid = ["starting", "loading", "stopping"].includes(s);
  $("#start").disabled = busy || running || s === "offline";
  $("#stop").disabled = busy || !["starting", "loading", "ready"].includes(s);
  $("#start-t").textContent = s === "failed" ? "Start again" : "Start Basalt";
  $("#out-sum").textContent = s === "stopped" ? "" : `${STATE_TEXT[s] || s}${state.pid ? ` · pid ${state.pid}` : ""}`;
}

function renderState(st) {
  state = st;
  const s = st.state || "stopped";
  const word = $("#state");
  word.textContent = STATE_TEXT[s] || s;
  word.dataset.s = s;
  $("#state-chip").dataset.s = s;
  const ovState = $("#ov-state");
  ovState.textContent = STATE_TEXT[s] || s;
  ovState.dataset.s = s;
  const pct = st.load && st.load.percent;
  const loading = s === "loading" && typeof pct === "number";
  $("#pct").hidden = !loading;
  $("#pbar").hidden = !loading;
  if (loading) {
    $("#pct").textContent = `${Math.round(pct)}%`;
    const t = `loading the model: ${Math.round(pct)}%`;
    $("#prog-t").textContent = t;
    $("#ov-prog-t").textContent = t;
    $("#prog-bar").hidden = false;
    $("#ov-prog-bar").hidden = false;
    $("#prog-bar i").style.width = `${pct}%`;
    $("#ov-prog-bar i").style.width = `${pct}%`;
  } else {
    $("#prog-bar").hidden = true;
    $("#ov-prog-bar").hidden = true;
    const t = s === "stopped" ? "the server is stopped"
      : s === "starting" ? "starting the server…"
      : s === "stopping" ? "stopping the server…"
      : s === "failed" ? `the server ended (exit status ${st.exit_code ?? "?"})${st.error ? `: ${st.error}` : ""}`
      : s === "ready" ? `ready${st.pid ? ` (pid ${st.pid})` : ""}`
      : STATE_TEXT[s] || s;
    $("#prog-t").textContent = t;
    $("#ov-prog-t").textContent = t;
  }
  const live = st.endpoint && ["loading", "ready"].includes(s);
  $("#dash").hidden = !live;
  if (live) $("#dash").href = st.endpoint;
  const tabNote = $("#s-tab-note");
  if (["starting", "loading", "ready", "stopping"].includes(s)) {
    tabNote.hidden = false;
    tabNote.textContent = "closing this tab does not stop the server: it stays in the background; stop it with the Stop button";
  } else {
    tabNote.hidden = true;
  }
  const pp = $("#panel-port");
  if (st.controller_port && document.activeElement !== pp) pp.value = String(st.controller_port);
  const pw = $("#portwarn");
  if (st.port_warning && !portWarnDismissed) {
    $("#portwarn-t").textContent = st.port_warning;
    pw.hidden = false;
  } else {
    pw.hidden = true;
  }
  const meta = [];
  if (st.endpoint) meta.push(`API: ${st.endpoint}v1`);
  if (st.engine_bin) meta.push(`engine: ${st.engine_bin}${st.engine_bin_found ? "" : " (missing: build Basalt first)"}`);
  if (st.data_dir) meta.push(`profiles: ${st.data_dir}`);
  if (s === "failed" && st.error) meta.push(st.error);
  $("#meta").textContent = meta.join("   ·   ");
  runningJson = st.running_config ? stableJson(st.running_config) : null;
  renderButtons();
  updateNotes();
}

async function poll() {
  try {
    const st = await api("GET", "/api/state");
    renderState(st);
  } catch (e) {
    state = { state: "offline" };
    renderState(state);
    return;
  }
  await pollLogs();                              // always: the overview's activity card reads the same lines
}

/* ---- the log ---- */
const MAXLOG = 400;
let logBusy = false;                 // one poll at a time: two overlapping ones would append the same lines twice
function logLine(e) {
  const d = el("div", e.lvl === "info" ? "" : e.lvl);
  d.append(el("i", null, clock(e.t * 1000)), el("u", null, e.src), el("span", null, e.msg));
  d.title = e.msg;
  return d;
}

async function pollLogs() {
  if (logBusy) return;
  logBusy = true;
  try {
    let r;
    try {
      const url = logCursor ? `/api/logs?after=${logCursor}&limit=300` : "/api/logs?limit=300";
      r = await api("GET", url);
    } catch { return; }
    const last = Number.isInteger(r.last) ? r.last : logCursor;
    if (!r.lines || !r.lines.length) { logCursor = last; return; }
    const log = $("#log");
    log.querySelector(".empty")?.remove();
    const follow = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
    log.append(...r.lines.map(logLine));
    while (log.childElementCount > MAXLOG) log.firstChild.remove();
    logCursor = last;
    if (follow) log.scrollTop = log.scrollHeight;
    RECENT.push(...r.lines);
    while (RECENT.length > 20) RECENT.shift();
    renderActivity();
  } finally {
    logBusy = false;
  }
}

function renderActivity() {
  const box = $("#ov-activity");
  box.textContent = "";
  if (!RECENT.length) { box.append(el("span", "dim", "no output yet")); return; }
  for (const e of RECENT.slice(-6).reverse()) {
    const d = el("div", e.lvl === "info" ? "" : e.lvl);
    d.append(el("i", null, clock(e.t * 1000)), el("span", null, e.msg));
    box.append(d);
  }
}

/* ---- wiring ---- */
function init() {
  (async () => {
    try {
      FIELDS = (await api("GET", "/api/fields")).fields;
    } catch (e) {
      return showMsg("err", "the panel's fields did not load", e.errors || [e.message]);
    }
    try {
      const d = await api("GET", "/api/defaults");
      defaultsCfg = d.config;
      defaultsError = d.error || "";
    } catch {
      defaultsCfg = null;                       // no defaults file: an empty form
    }
    buildForm();
    applyConfig(defaultsCfg ? JSON.parse(JSON.stringify(defaultsCfg)) : { version: 2, models: [{}] });
    if (defaultsError)
      showMsg("warn", "the defaults file could not be read",
              [defaultsError, "the form opens empty; repair it in the data dir or remove it"]);
    loadModels();
  $("#model-select").addEventListener("change", () => {
    const m = MODELS.find((x) => x.name === $("#model-select").value);
    $("#forget-model").disabled = !m;
    if (m) {
      applyConfig(JSON.parse(JSON.stringify(m.config)));
    }
  });
  $("#reg-model").addEventListener("click", registerModel);
  $("#forget-model").addEventListener("click", async () => {
    const name = $("#model-select").value;
    if (!name || !confirm(`forget ${name}? the registered settings go with it`)) return;
    try {
      await api("DELETE", `/api/models?name=${encodeURIComponent(name)}`);
    } catch (e) {
      return showMsg("err", "cannot forget the model", e.errors || [e.message]);
    }
    await loadModels();
    showMsg("ok", `forgot ${name}`, []);
  });
  $("#save").addEventListener("click", saveProfile);
  $("#del").addEventListener("click", deleteProfile);
  $("#import").addEventListener("click", importConfig);
  $("#export").addEventListener("click", () => exportConfig(false));
  $("#start").addEventListener("click", startServer);
  $("#stop").addEventListener("click", stopServer);
  $("#panel-move").addEventListener("click", movePanel);
  $("#portwarn-x").addEventListener("click", () => {
    portWarnDismissed = true;
    $("#portwarn").hidden = true;
  });
  $("#panel-port").addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); movePanel(); } });
  $("#prof").addEventListener("change", async (ev) => {
    const name = ev.target.value;
    $("#del").disabled = !name;
    if (!name) {
      savedJson = null;
      applyConfig(defaultsCfg ? JSON.parse(JSON.stringify(defaultsCfg)) : { version: 2, models: [{}] });
      $("#pname").value = "";
      hideMsg();
      return;
    }
    try { await loadProfile(name); } catch (e) { showMsg("err", "cannot load the profile", e.errors || [e.message]); }
  });
  $("#form").addEventListener("submit", (ev) => ev.preventDefault());
  for (const id of ["imp", "exp"]) $(`#${id}`).addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") { ev.preventDefault(); $(`#${id === "imp" ? "#import" : "#export"}`).click(); }
  });
  $("#pname").addEventListener("keydown", (ev) => { if (ev.key === "Enter") { ev.preventDefault(); saveProfile(); } });
  for (const b of document.querySelectorAll(".ctl-nav-b")) b.addEventListener("click", () => showPage(b.dataset.page));
  for (const b of document.querySelectorAll("[data-goto]")) b.addEventListener("click", () => showPage(PAGE_OF[b.dataset.goto] || b.dataset.goto));
  const closeIo = () => { $("#io-pop").hidden = true; $("#io-menu").setAttribute("aria-expanded", "false"); };
  $("#io-menu").addEventListener("click", () => {
    const open = $("#io-pop").hidden;
    $("#io-pop").hidden = !open;
    $("#io-menu").setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (ev) => {
    if (!$("#io-pop").hidden && !ev.target.closest("#io-pop") && !ev.target.closest("#io-menu")) closeIo();
  });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && !$("#io-pop").hidden) closeIo(); });
  updateSummary();
  refreshProfiles();
  poll();
  const want = location.hash.slice(1);
  showPage(PAGE_IDS.includes(want) ? want : "overview");
  setInterval(poll, 1500);
  })();
}

document.addEventListener("DOMContentLoaded", init);