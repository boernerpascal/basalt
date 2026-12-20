"use strict";
/* The control page's logic without a browser: controller.js runs in a vm over a minimal DOM, and the form
   rules that need no layout are checked -- one bad field must not drop the ones after it, the notes must not
   cry wolf over a config that differs only in key order or section placement, and two overlapping log polls
   must not append the same lines twice. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "controller.js"), "utf8");

/* ---- a DOM small enough for the form, not enough to argue with ---- */
function makeDom() {
  const ids = new Map();
  const bySelector = new Map();
  function fakeEl(tag) {
    const e = {
      tagName: tag, children: [], options: [], dataset: {}, style: {}, parent: null,
      textContent: "", title: "", hidden: false, value: "", type: "", className: "", inputMode: "",
      placeholder: "", htmlFor: "", disabled: false, step: "",
      scrollTop: 0, scrollHeight: 0, clientHeight: 0,
      append(...cs) {
        for (const c of cs) {
          c.parent = e;
          e.children.push(c);
          if (c.tagName === "option" && e.tagName === "select") e.options.push(c);
        }
      },
      remove() {
        const p = e.parent;
        if (!p) return;
        const i = p.children.indexOf(e);
        if (i >= 0) p.children.splice(i, 1);
        const j = p.options.indexOf(e);
        if (j >= 0) p.options.splice(j, 1);
        e.parent = null;
      },
      querySelector() { return null; },
      setAttribute() {}, getAttribute() { return null; }, removeAttribute() {},
      addEventListener() {},
      get childElementCount() { return e.children.length; },
      get firstChild() { return e.children[0] || null; },
    };
    let id = "";
    Object.defineProperty(e, "id", {
      get: () => id,
      set: (v) => { id = String(v); ids.set(id, e); },
    });
    return e;
  }
  const document = {
    createElement: (t) => fakeEl(t),
    createElementNS: (ns, t) => fakeEl(t),
    getElementById: (id) => ids.get(id) || null,
    querySelector: (s) => {
      if (!bySelector.has(s)) bySelector.set(s, fakeEl("div"));
      return bySelector.get(s);
    },
    querySelectorAll: () => [],
    addEventListener: () => {},
  };
  return { document, ids };
}

function makeCtx(fetchStub) {
  const { document } = makeDom();
  const sandbox = {
    document, fetch: fetchStub, setTimeout, clearTimeout, setInterval: () => 0, console,
    Option: class { constructor(text, value) { this.textContent = text; this.value = value; this.dataset = {}; } },
  };
  vm.createContext(sandbox);
  vm.runInContext(SRC + `
    globalThis.__t = {
      setFields: (f) => { FIELDS = f; },
      setBase: (c) => { base = c; },
      getSaved: () => savedJson,
      setState: (s) => { state = s; },
      buildConfig, stableJson, applyConfig, loadProfile, updateNotes, pollLogs, readValue, onFieldChange,
      fetchModelInfo, getModelInfo: () => modelInfo, invalidateProfileLoad, movePanel,
      getLogCursor: () => logCursor,
    };`, sandbox, { filename: "controller.js" });
  return sandbox;
}

const FIELDS = [
  { key: "model", where: "entry", type: "text", group: "model", label: "Model file" },
  { key: "gpu", where: "entry", type: "text", group: "model", label: "GPU" },
  { key: "gpu-mode", where: "entry", type: "select", group: "model", label: "GPU mode",
    options: [["", "default"], ["peer", "peer"]] },
  { key: "gpu-share", where: "entry", type: "text", group: "model", label: "GPU shares" },
  { key: "max-context", where: "engine", type: "int", group: "model", label: "Max context" },
  { key: "kv", where: "engine", type: "select", group: "model", label: "KV",
    options: [["", "default"], ["int8", "int8"]] },
  { key: "vision", where: "entry", type: "select", group: "model", label: "Vision",
    options: [["", "default (off)"], ["off", "off"], ["dynamic", "dynamic"], ["cpu", "cpu"], ["0", "GPU 0"]] },
  { key: "host", where: "server", type: "text", group: "server", label: "Host" },
  { key: "port", where: "server", type: "int", group: "server", label: "Port" },
  { key: "spec", where: "engine", type: "int", group: "draft", label: "Spec" },
];

/* one bad field must not drop the ones after it */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  t.setFields(FIELDS);
  // buildForm is not run here: the inputs are what the form reads, so stand them up directly
  const dom = ctx.document;
  for (const f of FIELDS) {
    const input = dom.createElement(f.type === "select" ? "select" : "input");
    input.id = "f-" + f.key;
    const hint = dom.createElement("div");
    hint.id = "h-" + f.key;
    if (f.type === "select") for (const [v, txt] of f.options) {
      const o = dom.createElement("option");
      o.value = v; o.textContent = txt;
      input.append(o);
    }
  }
  dom.getElementById("f-max-context").value = "lots";
  dom.getElementById("f-spec").value = "8";
  dom.getElementById("f-kv").value = "int8";
  dom.getElementById("f-model").value = "/m.basalt";
  const { cfg, errors } = t.buildConfig();
  assert.equal(errors.length, 1, "only the bad field errors");
  assert.match(errors[0], /whole number/);
  assert.equal(cfg.engine.spec, 8, "the field after the bad one survives");
  assert.equal(cfg.engine.kv, "int8");
  assert.equal(cfg.models[0].model, "/m.basalt");
}

/* vision uses the same select mapping as KV, including an imported GPU outside the detected list */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  t.setFields(FIELDS);
  const dom = standUpForm(ctx);
  const dynamic = { version: 2, models: [{ vision: "dynamic" }], engine: {}, server: {} };
  t.setBase(dynamic);
  t.applyConfig(dynamic);
  assert.equal(dom.getElementById("f-vision").value, "dynamic");
  assert.equal(t.buildConfig().cfg.models[0].vision, "dynamic");
  const importedGpu = { version: 2, models: [{ vision: "7" }], engine: {}, server: {} };
  t.setBase(importedGpu);
  t.applyConfig(importedGpu);
  const vision = dom.getElementById("f-vision");
  assert.equal(vision.value, "7");
  assert.equal([...vision.options].some((o) => o.value === "7" && o.dataset.extra), true);
  assert.equal(t.buildConfig().cfg.models[0].vision, "7");
}

/* invalid form values are errors, not silent type conversions or deleted settings */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  const fields = [
    FIELDS.find((f) => f.key === "max-context"),
    { key: "temperature", where: "entry", type: "float", group: "sample", label: "Temperature" },
    { key: "resident-experts", where: "engine", type: "tri", group: "mem", label: "Resident experts",
      options: [["", "default"], ["true", "on"], ["false", "off"]] },
  ];
  t.setFields(fields);
  const dom = standUpForm(ctx, fields);
  t.setBase({ version: 2, models: [{ temperature: 0.2 }],
              engine: { "max-context": 512, "resident-experts": "maybe" } });
  dom.getElementById("f-max-context").value = "0x10";
  dom.getElementById("f-temperature").value = "nan";
  dom.getElementById("f-resident-experts").value = "maybe";
  let built = t.buildConfig();
  assert.equal(built.errors.length, 3);
  assert.equal(built.cfg.engine["max-context"], 512);
  assert.equal(built.cfg.engine["resident-experts"], "maybe");
  assert.equal(built.cfg.models[0].temperature, 0.2);
  dom.getElementById("f-max-context").value = "1e3";
  dom.getElementById("f-temperature").value = "0x10";
  dom.getElementById("f-resident-experts").value = "true";
  built = t.buildConfig();
  assert.equal(built.cfg.engine["max-context"], 512);
  assert.equal(built.cfg.models[0].temperature, 0.2);
  assert.equal(built.errors.length, 2);
  dom.getElementById("f-max-context").value = "16";
  dom.getElementById("f-temperature").value = "1e3";
  dom.getElementById("f-resident-experts").value = "false";
  built = t.buildConfig();
  assert.equal(built.errors.length, 0);
  assert.equal(built.cfg.engine["max-context"], 16);
  assert.equal(built.cfg.models[0].temperature, 1000);
  assert.equal(built.cfg.engine["resident-experts"], false);
}

/* stableJson: key order is not meaning */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  assert.equal(ctx.__t.stableJson({ b: 1, a: { y: 2, x: 3 } }),
               ctx.__t.stableJson({ a: { x: 3, y: 2 }, b: 1 }));
  assert.equal(ctx.__t.stableJson([1, { b: 2, a: 3 }]), ctx.__t.stableJson([1, { a: 3, b: 2 }]));
}

/* stand the form's inputs up for a block of tests */
function standUpForm(ctx, fields = FIELDS) {
  const dom = ctx.document;
  for (const f of fields) {
    const input = dom.createElement(f.type === "select" ? "select" : "input");
    input.id = "f-" + f.key;
    const hint = dom.createElement("div");
    hint.id = "h-" + f.key;
    if (f.type === "select") for (const [v, txt] of f.options) {
      const o = dom.createElement("option");
      o.value = v; o.textContent = txt;
      input.append(o);
    }
  }
  return dom;
}

/* bugs.md #1: an entry-section field reads the shared engine when the entry carries no key of its own */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  t.setFields(FIELDS);
  standUpForm(ctx);
  const gpu = FIELDS.find((f) => f.key === "gpu");
  t.setBase({ version: 2, models: [{}], engine: { gpu: "0,1" }, server: {} });
  assert.equal(t.readValue({ version: 2, models: [{}], engine: { gpu: "0,1" }, server: {} }, gpu), "0,1",
               "the shared engine value shows in the entry-section field");
  t.setBase({ version: 2, models: [{ gpu: "0" }], engine: { gpu: "0,1" }, server: {} });
  assert.equal(t.readValue({ version: 2, models: [{ gpu: "0" }], engine: { gpu: "0,1" }, server: {} }, gpu), "0",
               "the entry's own key still wins");
}

/* bugs.md #2: with several models a form key keeps the section the file put it in */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  t.setFields(FIELDS);
  const dom = standUpForm(ctx);
  dom.getElementById("f-model").value = "/m.basalt";
  dom.getElementById("f-max-context").value = "4096";
  dom.getElementById("f-kv").value = "int8";          // what applyConfig would have shown from the engine
  t.setBase({ version: 2,
              models: [{ model: "/m.basalt", "max-context": 4096 }, { model: "/n.basalt" }],
              engine: { kv: "int8" }, server: { port: 8080 } });
  const { cfg, errors } = t.buildConfig();
  assert.equal(errors.length, 0);
  assert.equal(cfg.models[0]["max-context"], 4096, "the first model's key stayed with it");
  assert.equal(cfg.engine["max-context"], undefined, "the engine gained no copy that models[1] would inherit");
  assert.equal(cfg.engine.kv, "int8", "the shared value stayed shared");
  assert.equal(cfg.models[1].model, "/n.basalt", "the other model is untouched");
  dom.getElementById("f-max-context").value = "";
  const cleared = t.buildConfig().cfg;
  assert.equal(cleared.models[0]["max-context"], undefined, "clearing omits it from its own section");
}

/* the GPU warnings are what Basalt's own check_gpu refuses, and nothing else (bugs.md #15) */
{
  const ctx = makeCtx(async () => { throw new Error("unused"); });
  const t = ctx.__t;
  t.setFields(FIELDS);
  const dom = standUpForm(ctx);
  const hintCls = (k) => dom.getElementById("h-" + k).className;
  const set = (k, v) => { dom.getElementById("f-" + k).value = v; };
  set("gpu", "0,1");
  t.onFieldChange();
  assert.match(hintCls("gpu-mode"), /err/, "two cards with no mode: Basalt needs a gpu-mode");
  set("gpu", "all");
  t.onFieldChange();
  assert.doesNotMatch(hintCls("gpu-mode"), /err/, "gpu all leaves the card count to the engine: no warning");
  set("gpu", "0");
  set("gpu-mode", "peer");
  t.onFieldChange();
  assert.match(hintCls("gpu-mode"), /err/, "one card with a mode: Basalt refuses it");
  set("gpu-mode", "");
  set("gpu-share", "3,1");
  t.onFieldChange();
  assert.match(hintCls("gpu-share"), /err/, "one card with shares: Basalt refuses it");
  set("gpu-share", "");
  set("gpu", "0,1");
  set("gpu-mode", "pool");
  set("gpu-share", "3,1");
  t.onFieldChange();
  assert.match(hintCls("gpu-share"), /err/, "pool refuses shares");
  set("gpu", "0,1");
  set("gpu-mode", "peer");
  set("gpu-share", "3,1");
  t.onFieldChange();
  assert.doesNotMatch(hintCls("gpu-share"), /err/, "two cards with shares: fine");
}

/* a loaded profile that keeps a form key outside its canonical section reads as saved, not unsaved */
(async () => {
  const raw = { version: 2,
                models: [{ model: "/m.basalt", kv: "int8" }],      // kv where the file put it, not where the form keeps it
                engine: { spec: 8 },
                server: { port: 8080, host: "127.0.0.1" } };
  const ctx = makeCtx(async (url) => {
    if (url.startsWith("/api/profile?")) return { ok: true, json: async () => ({ config: raw }) };
    throw new Error("unexpected " + url);
  });
  const t = ctx.__t;
  t.setFields(FIELDS);
  for (const f of FIELDS) {
    const input = ctx.document.createElement(f.type === "select" ? "select" : "input");
    input.id = "f-" + f.key;
    const hint = ctx.document.createElement("div");
    hint.id = "h-" + f.key;
    if (f.type === "select") for (const [v, txt] of f.options) {
      const o = ctx.document.createElement("option");
      o.value = v; o.textContent = txt;
      input.append(o);
    }
  }
  await t.loadProfile("p");
  const note = ctx.document.querySelector("#s-note");
  assert.equal(note.hidden, true, "a loaded profile must not read as unsaved changes");
  const built = t.buildConfig();
  assert.equal(built.errors.length, 0);
  assert.equal(built.cfg.engine.kv, "int8", "the form keeps the file's kv at its canonical place");
  assert.equal(t.getSaved(), t.stableJson(t.buildConfig().cfg));
})().then(() => {
  /* two overlapping log polls append each line once */
  let calls = 0;
  const ctx = makeCtx(async (url) => {
    if (url.startsWith("/api/logs")) {
      calls += 1;
      await new Promise((r) => setTimeout(r, 30));
      return { ok: true, json: async () => ({ lines: [{ t: 1, src: "server", msg: "a", lvl: "info" }], last: 1 }) };
    }
    throw new Error("unexpected " + url);
  });
  return Promise.all([ctx.__t.pollLogs(), ctx.__t.pollLogs()]).then(() => {
    assert.equal(calls, 1, "the second poll waits, it does not re-fetch the same lines");
    assert.equal(ctx.document.querySelector("#log").childElementCount, 1);
    console.log("controller page logic ok");
  });
}).catch((e) => { console.error(e); process.exit(1); });

/* model-info answers from an old path cannot repaint a newer path */
(async () => {
  const reply = (obj) => ({ ok: true, json: async () => obj });
  let oldAnswer, newAnswer;
  const ctx = makeCtx((url) => new Promise((resolve) => {
    if (url.includes("old")) oldAnswer = () => resolve(reply({ name: "old pack" }));
    else if (url.includes("new")) newAnswer = () => resolve(reply({ name: "new pack" }));
    else throw new Error("unexpected " + url);
  }));
  const t = ctx.__t;
  t.setFields(FIELDS);
  const dom = standUpForm(ctx);
  const model = dom.getElementById("f-model");
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  model.value = "/old";
  t.fetchModelInfo();
  await sleep(380);
  assert.ok(oldAnswer, "the first debounced request started");
  model.value = "/new";
  t.fetchModelInfo();
  await sleep(380);
  assert.ok(newAnswer, "the second debounced request started");
  oldAnswer();
  await sleep(10);
  assert.equal(t.getModelInfo(), null, "the old answer is ignored while the new one is pending");
  newAnswer();
  await sleep(10);
  assert.equal(t.getModelInfo().name, "new pack");
})().catch((e) => { console.error(e); process.exit(1); });

/* an edit invalidates a profile answer before it can replace the edited form */
(async () => {
  let answer;
  const ctx = makeCtx((url) => new Promise((resolve) => {
    if (!url.startsWith("/api/profile?")) throw new Error("unexpected " + url);
    answer = () => resolve({ ok: true, json: async () => ({ config: { version: 2, models: [{ model: "/old" }] } }) });
  }));
  const t = ctx.__t;
  t.setFields(FIELDS);
  const dom = standUpForm(ctx);
  const model = dom.getElementById("f-model");
  model.value = "/edited";
  const loading = t.loadProfile("old");
  assert.ok(answer, "the profile request started");
  t.invalidateProfileLoad();
  answer();
  await loading;
  assert.equal(model.value, "/edited", "the stale profile did not replace the edit");
})().catch((e) => { console.error(e); process.exit(1); });

/* moving the panel always re-renders the action buttons, including an API error */
(async () => {
  const ctx = makeCtx(async () => ({ ok: false, status: 500, json: async () => ({ error: "no" }) }));
  const dom = ctx.document;
  for (const id of ["panel-port", "start", "stop", "start-t", "out-sum", "msg"]) {
    const e = dom.createElement("div");
    e.id = id;
  }
  dom.querySelector("#panel-port").value = "8081";
  await ctx.__t.movePanel();
  assert.equal(dom.querySelector("#start").disabled, false, "start is usable after the failed move");
  assert.equal(dom.querySelector("#stop").disabled, true);
})().catch((e) => { console.error(e); process.exit(1); });

/* a restarted log instance's zero cursor is not hidden by the old cursor */
(async () => {
  const urls = [];
  let call = 0;
  const ctx = makeCtx(async (url) => {
    urls.push(url);
    call += 1;
    if (call === 1) return { ok: true, json: async () => ({
      lines: [{ t: 1, src: "server", msg: "before restart", lvl: "info" }], last: 10 }) };
    return { ok: true, json: async () => ({ lines: [], last: 0 }) };
  });
  await ctx.__t.pollLogs();
  assert.equal(ctx.__t.getLogCursor(), 10);
  await ctx.__t.pollLogs();
  assert.equal(ctx.__t.getLogCursor(), 0);
  await ctx.__t.pollLogs();
  assert.equal(urls[2], "/api/logs?limit=300", "a zero cursor requests the initial tail again");
})().catch((e) => { console.error(e); process.exit(1); });
