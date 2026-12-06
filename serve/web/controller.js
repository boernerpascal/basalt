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

/* One field: the config key (as Basalt writes it), the section it lives in, and its control. `ph` is the
   placeholder, which says the default Basalt or the pack keeps when the field is left empty; never a value. */
const FIELDS = [
  { key: "model", where: "entry", type: "text", group: "model", wide: true, label: "Model file (.basalt)",
    ph: "/path/to/pack.basalt", hint: "A local path. The panel reads the pack in place; it never uploads or copies it." },
  { key: "alias", where: "entry", type: "text", group: "model", label: "Alias",
    hint: "The model name the API reports. Empty: the name stored in the model file." },
  { key: "gpu", where: "entry", type: "text", group: "model", label: "GPU", ph: "0",
    hint: "Cards as nvidia-smi numbers them: 0, a list like 0,1 (the first is the main card), or all." },
  { key: "gpu-mode", where: "entry", type: "select", group: "model", label: "GPU mode",
    options: [["", "default"], ["peer", "peer"], ["split", "split"], ["tensor", "tensor"], ["pool", "pool"]],
    hint: "What two or more cards do together. Required when gpu names two or more; an error with one." },
  { key: "gpu-share", where: "entry", type: "text", group: "model", label: "GPU shares", ph: "3,1",
    hint: "Relative shares, one positive number per card. Empty: by the mode." },
  { key: "max-context", where: "engine", type: "int", group: "model", label: "Max context", unit: "tokens", ph: "8192",
    hint: "The longest context; every slot reaches it. The KV cache grows with it." },
  { key: "max-running", where: "entry", type: "int", group: "model", label: "Max running requests", ph: "the model's most",
    hint: "1..64. The rest wait in arrival order. A model of one slot refuses it." },
  { key: "kv", where: "engine", type: "select", group: "model", label: "KV format",
    options: [["", "default (the model's)"], ["fp16", "fp16"], ["fp8", "fp8"], ["int8", "int8"], ["nvfp4", "nvfp4"],
              ["q4_0", "q4_0"], ["k8v4", "k8v4"], ["k8v5", "k8v5"]],
    hint: "Each model takes its own values; Basalt refuses the others at start, and the panel shows that error." },
  { key: "vision", where: "entry", type: "text", group: "model", label: "Vision", ph: "off",
    hint: "off (the default), dynamic, cpu or a GPU number. Needs a model file with a vision projector." },

  { key: "temperature", where: "entry", type: "float", group: "sample", label: "Temperature",
    hint: "0 is greedy; higher is more random. Empty: the model file's, else the engine's." },
  { key: "top-p", where: "entry", type: "float", group: "sample", label: "Top-p",
    hint: "Nucleus cutoff, 0 < value <= 1 (1 = off)." },
  { key: "top-k", where: "entry", type: "int", group: "sample", label: "Top-k",
    hint: "Keep the K likeliest tokens (0 or -1 = off: every token)." },
  { key: "min-p", where: "entry", type: "float", group: "sample", label: "Min-p",
    hint: "Drop tokens less likely than this times the likeliest, 0..1 (0 = off)." },
  { key: "presence-penalty", where: "entry", type: "float", group: "sample", label: "Presence penalty",
    hint: "Flat penalty on a token seen in the window (0 = off)." },
  { key: "frequency-penalty", where: "entry", type: "float", group: "sample", label: "Frequency penalty",
    hint: "Penalty growing with how often a token was seen (0 = off)." },
  { key: "repetition-penalty", where: "entry", type: "float", group: "sample", label: "Repetition penalty",
    hint: "Multiplicative penalty on seen tokens, > 0 (1 = off)." },
  { key: "penalty-last-n", where: "entry", type: "int", group: "sample", label: "Penalty window", unit: "tokens",
    ph: "64", hint: "How far back the penalties look, 0..4096." },
  { key: "reasoning-effort", where: "entry", type: "select", group: "sample", label: "Reasoning effort",
    options: [["", "default (the template's)"], ["none", "none"], ["low", "low"], ["medium", "medium"],
              ["high", "high"], ["xhigh", "xhigh"], ["max", "max"]],
    hint: "The default for requests that name no effort. Unset, the model's template decides." },
  { key: "reasoning-budget-tokens", where: "entry", type: "int", group: "sample", label: "Reasoning budget", unit: "tokens",
    ph: "0", hint: "The default thinking budget for requests that name none (0 = none)." },
  { key: "thinking-loop-tokens", where: "entry", type: "int", group: "sample", label: "Thinking-loop limit", unit: "tokens",
    ph: "256", hint: "End the thinking when one token repeats this many times in a row (0 = never)." },

  { key: "host", where: "server", type: "text", group: "server", label: "Host", ph: "127.0.0.1",
    hint: "The server's listen address: 127.0.0.1 is this PC only." },
  { key: "port", where: "server", type: "int", group: "server", label: "Port", ph: "8080",
    hint: "The server's TCP port. The panel's own port is separate." },

  { key: "vram-reserve-mib", where: "engine", type: "int", group: "mem", label: "VRAM reserve", unit: "MiB", ph: "700",
    hint: "VRAM kept free on the main card. The floor is 256 on Windows and WSL2, 128 on Linux; models differ." },
  { key: "ram-reserve-mib", where: "engine", type: "int", group: "mem", label: "RAM reserve", unit: "MiB", ph: "2048",
    hint: "RAM left free for the rest of the system. 0 turns the guard off." },
  { key: "resident-experts", where: "engine", type: "tri", group: "mem", label: "Resident experts",
    options: [["", "default"], ["true", "on"], ["false", "off"]],
    hint: "Keep experts the GPU does not hold in page-locked RAM. The models that take it: those with a resident tier." },
  { key: "resident-budget-gib", where: "engine", type: "float", group: "mem", label: "Resident budget", unit: "GiB",
    hint: "At most this many GiB of experts in RAM. Empty: automatic." },
  { key: "conversation-cache-mib", where: "engine", type: "int", group: "mem", label: "Conversation cache", unit: "MiB",
    ph: "0", hint: "RAM budget for parked conversations (0 = off)." },
  { key: "conversation-cache-slots", where: "engine", type: "int", group: "mem", label: "Cache conversations", ph: "4",
    hint: "Most parked conversations." },
  { key: "conversation-cache-min-free-mib", where: "engine", type: "int", group: "mem", label: "Cache min free", unit: "MiB",
    ph: "2560", hint: "Physical RAM kept free when parking." },
  { key: "conversation-cache-min-tokens", where: "engine", type: "int", group: "mem", label: "Cache min tokens",
    ph: "0", hint: "Park only conversations of at least this many tokens." },
  { key: "conversation-cache-disk-mib", where: "engine", type: "int", group: "mem", label: "Disk cache", unit: "MiB",
    ph: "0", hint: "Disk budget for parked conversations (0 = off)." },

  { key: "spec", where: "engine", type: "int", group: "draft", label: "Spec", unit: "tokens",
    hint: "Verify drafting windows of at most N tokens; 0 or 1 turns it off. The default is the model's." },
  { key: "prefill", where: "engine", type: "text", group: "draft", label: "Prefill", ph: "auto",
    hint: "Prompt chunk size: auto, auto:N or a token count. A model without the flag skips it." },
  { key: "prompt-cache", where: "engine", type: "int", group: "draft", label: "Prompt cache", ph: "6",
    hint: "Conversation checkpoints a conversation keeps (0 = off)." },
  { key: "checkpoint-pool-mib", where: "engine", type: "int", group: "draft", label: "Checkpoint pool", unit: "MiB",
    ph: "4096", hint: "Page-locked RAM the checkpoints of every slot share." },
];
const GROUPS = { model: "#g-model", sample: "#g-sample", server: "#g-server", mem: "#g-mem", draft: "#g-draft" };
const SECTIONS = { entry: "models[0]", engine: "engine", server: "server" };
const BIG_CONTEXT = 131072;                    // above this, the KV cache and a long conversation are worth a word

let base = null;                 // the config object the form edits (imported or loaded), kept for preservation
let savedJson = null;            // the config as last saved or loaded, for the unsaved note
let runningJson = null;          // the config the running server was started with
let modelInfo = null;            // what /api/model-info last said about the model field
let busy = false;                // an action is in flight: no second click
let portWarnDismissed = false;   // the taken-port banner, dismissed by hand for this visit
let state = { state: "stopped" };
let logCursor = 0;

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
      input.type = f.type === "int" ? "number" : "text";
      if (f.type === "int") input.step = "1";
      if (f.type === "float") input.step = "any";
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
   precedence. Absent everywhere: "" (omitted). */
function readValue(cfg, f) {
  const s = fieldSection(cfg);
  let v;
  if (f.where === "entry") v = s.entry[f.key];
  else v = (f.key in s.entry) ? s.entry[f.key] : s[f.where][f.key];
  if (v === undefined || v === null) return "";
  if (f.type === "tri") return v === true ? "true" : v === false ? "false" : String(v);
  if (typeof v === "boolean") return String(v);
  return String(v);
}

/* The config as the form says it: the loaded object with every form field cleared from every section and the
   fields with values set at their canonical one, so a stale copy of a key cannot win over the form. */
function buildConfig() {
  const cfg = base ? JSON.parse(JSON.stringify(base)) : { version: 2, models: [{}] };
  if (cfg.version === undefined) cfg.version = 2;
  const s = fieldSection(cfg);
  const errors = [];
  for (const f of FIELDS) {
    delete s.entry[f.key];
    delete s.engine[f.key];
    delete s.server[f.key];
    const input = inputOf(f);
    const raw = (input.value || "").trim();
    if (!raw) continue;
    let v;
    if (f.type === "int") {
      v = Number(raw);
      if (!Number.isInteger(v)) errors.push(`${f.label}: expected a whole number, not ${raw}`);
    } else if (f.type === "float") {
      v = Number(raw);
      if (!Number.isFinite(v)) errors.push(`${f.label}: expected a number, not ${raw}`);
    } else if (f.type === "tri") {
      v = raw === "true";
    } else {
      v = raw;
    }
    if (v === undefined || errors.length) continue;
    s[f.where][f.key] = v;
  }
  return { cfg, errors };
}

function applyConfig(cfg) {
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
}

/* The settings an imported file keeps but the form does not edit: listed, never touched. */
function showKept() {
  const kept = $("#kept");
  kept.textContent = "";
  if (!base) return;
  const s = fieldSection(base);
  const known = { entry: new Set(), engine: new Set(), server: new Set() };
  for (const f of FIELDS) known[f.where].add(f.key);
  for (const [where, section] of Object.entries(s)) {
    for (const [k, v] of Object.entries(section)) {
      if (known[where].has(k)) continue;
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
  // the GPU rules Basalt checks at start
  const gpu = v("gpu"), mode2 = v("gpu-mode");
  const cards = gpu === "all" ? -1 : gpu ? gpu.split(",").filter(Boolean).length : 1;
  setHint(byKey["gpu-mode"], cards > 1 && !mode2 ? "err" : null,
          cards > 1 && !mode2 ? `gpu names ${cards === -1 ? "every card" : cards + " cards"}: Basalt needs a gpu-mode (peer, split, tensor or pool)` : byKey["gpu-mode"].hint);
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
}

/* ---- the summary strip ---- */
function urlHost(h) {
  const x = !h || h === "0.0.0.0" || h === "::" ? "127.0.0.1" : h;
  return x.includes(":") && !x.startsWith("[") ? `[${x}]` : x;
}

function updateSummary() {
  const v = (k) => (document.getElementById("f-" + k)?.value || "").trim();
  const model = v("model");
  $("#s-model").textContent = model ? model.split("/").pop() : "none";
  $("#s-gpu").textContent = v("gpu") || "default";
  $("#s-ctx").textContent = v("max-context") ? `${v("max-context")} tokens` : "default 8192";
  const host = v("host") || "127.0.0.1", port = v("port") || "8080";
  $("#s-end").textContent = `http://${urlHost(host)}:${port}/`;
}

function updateNotes() {
  const note = $("#s-note");
  const cfgJson = JSON.stringify(buildConfig().cfg);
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
function showMsg(kind, title, items) {
  const m = $("#msg");
  m.hidden = false;
  m.dataset.k = kind;
  m.textContent = "";
  m.append(el("div", "t", title));
  const ul = el("ul");
  for (const x of items || []) ul.append(el("li", null, String(x)));
  if (!items || !items.length) ul.append(el("li", null, ""));
  m.append(ul);
}
function hideMsg() { $("#msg").hidden = true; }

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
function fetchModelInfo() {
  clearTimeout(infoTimer);
  infoTimer = setTimeout(async () => {
    const path = (inputOf(FIELDS.find((f) => f.key === "model")).value || "").trim();
    modelInfo = null;
    fillPlaceholders();
    if (!path) { onFieldChange(); return; }
    try {
      modelInfo = await api("GET", "/api/model-info?path=" + encodeURIComponent(path));
    } catch (e) {
      modelInfo = { error: e.message };
    }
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
    const o = el("option", null, p.error ? `${p.name} (unreadable)` : `${p.name} — ${p.alias || (p.model ? p.model.split("/").pop() : "no model")}:${p.port}`);
    o.value = p.name;
    sel.append(o);
  }
  const want = select !== undefined ? select : keep;
  sel.value = want;
  if (sel.value !== want) sel.value = keep;      // the wanted name is gone: back to what was selected
  $("#del").disabled = !sel.value;
}

async function loadProfile(name) {
  const r = await api("GET", "/api/profile?name=" + encodeURIComponent(name));
  applyConfig(r.config);
  savedJson = JSON.stringify(r.config);
  $("#pname").value = name;
  hideMsg();
  fetchModelInfo();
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
  savedJson = JSON.stringify(built.cfg);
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
  const stem = path.split("/").pop().replace(/\.json$/i, "").replace(/[^A-Za-z0-9._-]/g, "_");
  if (!$("#pname").value.trim()) $("#pname").value = stem.slice(0, 64);
  savedJson = JSON.stringify(r.config);
  fetchModelInfo();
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
  if (busy) return;
  const port = Number($("#panel-port").value);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return showMsg("err", "the panel's port", ["a whole number 1..65535"]);
  busy = true;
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
  }
}

/* ---- start, stop, the state ---- */
async function startServer() {
  if (busy) return;
  const built = buildConfig();
  const problems = [...built.errors];
  const model = (inputOf(FIELDS.find((f) => f.key === "model")).value || "").trim();
  if (!model) problems.push("name the model file first");
  if (problems.length) return showMsg("err", "the form has mistakes", problems);
  busy = true;
  $("#start").disabled = true;
  try {
    await api("POST", "/api/start", { config: built.cfg, name: $("#prof").value || $("#pname").value.trim() });
    hideMsg();
    base = built.cfg;
    await poll();
  } catch (e) {
    showMsg("err", "Basalt refused the start", e.errors || [e.message]);
  } finally {
    busy = false;
    renderButtons();
  }
}

async function stopServer() {
  if (busy) return;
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
  $("#start").textContent = s === "failed" ? "Start again" : "Start Basalt";
  $("#out-sum").textContent = s === "stopped" ? "" : `${STATE_TEXT[s] || s}${state.pid ? ` · pid ${state.pid}` : ""}`;
}

function renderState(st) {
  state = st;
  const s = st.state || "stopped";
  const word = $("#state");
  word.textContent = STATE_TEXT[s] || s;
  word.dataset.s = s;
  const pct = st.load && st.load.percent;
  const loading = s === "loading" && typeof pct === "number";
  $("#pct").hidden = !loading;
  $("#pbar").hidden = !loading;
  if (loading) {
    $("#pct").textContent = `${Math.round(pct)}%`;
    $("#prog-t").textContent = `loading the model: ${Math.round(pct)}%`;
    $("#prog-bar").hidden = false;
    $("#prog-bar i").style.width = `${pct}%`;
  } else {
    $("#prog-bar").hidden = true;
    $("#prog-t").textContent = s === "stopped" ? "the server is stopped"
      : s === "starting" ? "starting the server…"
      : s === "stopping" ? "stopping the server…"
      : s === "failed" ? `the server ended (exit status ${st.exit_code ?? "?"})${st.error ? `: ${st.error}` : ""}`
      : s === "ready" ? `ready${st.pid ? ` (pid ${st.pid})` : ""}`
      : STATE_TEXT[s] || s;
  }
  const live = st.endpoint && ["loading", "ready"].includes(s);
  $("#dash").hidden = !live;
  if (live) $("#dash").href = st.endpoint;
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
  runningJson = st.running_config ? JSON.stringify(st.running_config) : null;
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
  const active = ["starting", "loading", "stopping"].includes(state.state);
  if ($("#out").open || active) await pollLogs();
}

/* ---- the log ---- */
const MAXLOG = 400;
function logLine(e) {
  const d = el("div", e.lvl === "info" ? "" : e.lvl);
  d.append(el("i", null, clock(e.t * 1000)), el("u", null, e.src), el("span", null, e.msg));
  d.title = e.msg;
  return d;
}

async function pollLogs() {
  let r;
  try {
    r = await api("GET", `/api/logs?after=${logCursor}&limit=300`);
  } catch { return; }
  if (!r.lines || !r.lines.length) { logCursor = r.last || logCursor; return; }
  const log = $("#log");
  log.querySelector(".empty")?.remove();
  const follow = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
  log.append(...r.lines.map(logLine));
  while (log.childElementCount > MAXLOG) log.firstChild.remove();
  logCursor = r.last;
  if (follow) log.scrollTop = log.scrollHeight;
}

/* ---- wiring ---- */
function init() {
  buildForm();
  applyConfig({ version: 2, models: [{}] });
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
      applyConfig({ version: 2, models: [{}] });
      savedJson = null;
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
  $("#out").addEventListener("toggle", () => { if ($("#out").open) pollLogs(); });
  updateSummary();
  refreshProfiles();
  poll();
  setInterval(poll, 1500);
}

document.addEventListener("DOMContentLoaded", init);