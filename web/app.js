"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (t) => { t = Math.max(0, +t || 0); const m = Math.floor(t / 60), s = t - m * 60; return `${m}:${s.toFixed(1).padStart(4, "0")}`; };
const dur = (t) => { t = Math.round(+t || 0); const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60; return h ? `${h}h ${m}m` : `${m}m ${s}s`; };
const DEVANAGARI = /[ऀ-ॿ]/;

const state = {
  schema: [], specs: {}, defaults: {}, presets: {},
  current: null, project: null, jobs: new Map(),
  tab: "clips", sort: "score", capClip: null, capLines: [], fbPages: [], fbClip: null, trim: null, more: new Set(),
};

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body && typeof opts.body !== "string" ? JSON.stringify(opts.body) : opts.body });
  let data = null;
  try { data = await res.json(); } catch { /* empty */ }
  if (!res.ok) throw new Error((data && (data.detail?.[0]?.msg || data.detail)) || `HTTP ${res.status}`);
  return data;
}

function toast(msg, err = false) {
  const el = document.createElement("div");
  el.className = "toast" + (err ? " err" : "");
  el.textContent = msg;
  $("#toasts").appendChild(el);
  setTimeout(() => el.remove(), err ? 7000 : 4000);
}

function lsGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } }
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

/* ---------------------------------------------------------------- init */
document.addEventListener("DOMContentLoaded", async () => {
  bindUi();
  try {
    const o = await api("/api/options");
    state.schema = o.schema; state.defaults = o.defaults; state.presets = o.length_presets; state.reelsPreset = o.reels_preset || {};
    state.specs = Object.fromEntries(o.schema.map((s) => [s.key, s]));
    $("#capScript").innerHTML = Object.entries(state.specs.script.options).map(([k, v]) => `<option value="${esc(k)}">${esc(v)}</option>`).join("");
  } catch (e) { toast("Could not reach the Flamingo server: " + e.message, true); }
  renderNewOptions();
  refreshStatus();
  await loadPages();
  const list = await loadProjects();
  connectEvents();
  const last = lsGet("flamingo.project");
  if (last && list && !list.some((p) => p.id === last)) lsSet("flamingo.project", "");  // it was deleted
  else if (last) openProject(last, true);
});

function bindUi() {
  $("#btnCreate").onclick = createProject;
  $("#source").addEventListener("keydown", (e) => { if (e.key === "Enter") createProject(); });
  $("#source").addEventListener("input", () => { $("#linkHint").hidden = !/^https?:\/\//i.test($("#source").value.trim()); });
  $("#btnBrowse").onclick = () => openBrowser();
  $("#btnGo").onclick = () => browse($("#browsePath").value);
  $("#browsePath").addEventListener("keydown", (e) => { if (e.key === "Enter") browse($("#browsePath").value); });
  $("#btnBrowseClose").onclick = () => $("#dlgBrowse").close();
  $("#btnSettings").onclick = openSettings;
  $("#btnSaveSettings").onclick = saveSettings;
  $("#btnTest").onclick = testSettings;
  $("#btnCapClose").onclick = () => $("#dlgCaptions").close();
  $("#btnCapSave").onclick = saveCaptions;
  $("#btnCapCheck").onclick = checkCaptions;
  $("#capScript").onchange = () => loadCaptions();
  $("#btnTrimClose").onclick = () => $("#dlgTrim").close();
  $("#btnTrimSave").onclick = saveTrim;
  $("#dlgTrim").addEventListener("close", () => { $("#trimScreen").innerHTML = ""; state.trim = null; });
  $("#btnFbClose").onclick = () => $("#dlgFacebook").close();
  $("#btnFbSend").onclick = sendToFacebook;
  $("#btnAddClose").onclick = () => $("#dlgAddClip").close();
  $("#btnAddSave").onclick = addClip;
}

/* ---------------------------------------------------------------- option fields (built from the server's schema) */
function fieldHtml(spec, value) {
  const k = esc(spec.key);
  const label = esc(spec.label);
  switch (spec.type) {
    case "select":
      return `<div class="field"><label class="lbl">${label}</label><select data-k="${k}">${Object.entries(spec.options)
        .map(([v, t]) => `<option value="${esc(v)}" ${String(value) === v ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></div>`;
    case "range":
      return `<div class="field"><label class="lbl">${label}<output data-out="${k}">${esc(value)}${esc(spec.unit || "")}</output></label>
        <input type="range" data-k="${k}" min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${esc(value)}"></div>`;
    case "number":
      return `<div class="field"><label class="lbl">${label}</label><div class="unit" data-unit="${esc(spec.unit || "")}">
        <input type="number" data-k="${k}" min="${spec.min}" max="${spec.max}" step="${spec.step}" value="${esc(value)}"></div></div>`;
    case "toggle":
      return `<label class="switch"><input type="checkbox" data-k="${k}" ${value ? "checked" : ""}> ${label}</label>`;
    case "color":
      return `<div class="field"><label class="lbl">${label}</label><input type="color" data-k="${k}" value="${esc(value)}"></div>`;
    case "pages": {
      const on = splitPages(value), all = [...new Set([...state.fbPages, ...on])];
      return `<div class="field"><label class="lbl">${label}</label><input type="hidden" data-k="${k}" value="${esc(value)}">${all.map((p) =>
        `<label class="check"><input type="checkbox" data-page="${esc(p)}" ${on.includes(p) ? "checked" : ""}> ${esc(p)}${state.fbPages.includes(p) ? "" : " (folder not found)"}</label>`).join("")
        || `<p class="hint">No Pages yet. Choose PostGenie's main folder in ⚙ Settings (top right).</p>`}</div>`;
    }
    default:
      return `<div class="field"><label class="lbl">${label}</label><input type="text" data-k="${k}" maxlength="${spec.max_len || 200}"
        placeholder="${esc(spec.placeholder || "")}" value="${esc(value)}"></div>`;
  }
}

function lengthHtml(o) {
  const chips = Object.entries(state.presets).map(([name, [a, b]]) =>
    `<button type="button" class="pchip ${o.min_len === a && o.max_len === b ? "on" : ""}" data-preset="${a},${b}">${a}–${b}s</button>`).join("");
  const s1 = state.specs.min_len, s2 = state.specs.max_len;
  return `<div class="field"><label class="lbl">Clip length</label><div class="presets">${chips}</div>
    <div class="lenrow">
      <div class="unit" data-unit="s"><input type="number" data-k="min_len" min="${s1.min}" max="${s1.max}" step="1" value="${o.min_len}" title="${esc(s1.label)}"></div>
      <span>to</span>
      <div class="unit" data-unit="s"><input type="number" data-k="max_len" min="${s2.min}" max="${s2.max}" step="1" value="${o.max_len}" title="${esc(s2.label)}"></div>
    </div></div>`;
}

function groupHtml(group, o, skip = []) {
  return state.schema.filter((s) => s.group === group && !skip.includes(s.key)).map((s) => fieldHtml(s, o[s.key])).join("");
}

function readField(el) {
  const spec = state.specs[el.dataset.k];
  if (spec.type === "toggle") return el.checked;
  if (spec.type === "number" || spec.type === "range") return +el.value;
  return el.value;
}

/** Wire every [data-k] control inside `root`; `onChange(key, value)` is called on edits. */
function bindFields(root, onChange) {
  $$("[data-k]", root).forEach((el) => {
    const ev = el.type === "range" || el.type === "color" || el.type === "text" ? "input" : "change";
    el.addEventListener(ev, () => {
      const out = $(`[data-out="${el.dataset.k}"]`, root);
      if (out) out.textContent = el.value + (state.specs[el.dataset.k].unit || "");
      onChange(el.dataset.k, readField(el));
    });
  });
  $$("[data-page]", root).forEach((box) => box.addEventListener("change", () => {
    const field = box.closest(".field"), inp = $("[data-k]", field);
    inp.value = $$("[data-page]:checked", field).map((x) => x.dataset.page).join("|");
    inp.dispatchEvent(new Event("change"));
  }));
  $$("[data-preset]", root).forEach((b) => b.onclick = () => {
    const [a, c] = b.dataset.preset.split(",").map(Number);
    $('[data-k="min_len"]', root).value = a; $('[data-k="max_len"]', root).value = c;
    $$("[data-preset]", root).forEach((x) => x.classList.toggle("on", x === b));
    onChange("min_len", a); onChange("max_len", c);
  });
}

/* ---------------------------------------------------------------- new project options (sidebar) */
// Only the settings the user chose differently are remembered, so improved app defaults still reach
// future projects. Older saves (a full copy of every setting) keep just the sidebar choices.
// Where a video is posted is chosen for each video and never remembered, so none lands on the wrong Page.
const PER_VIDEO = ["auto_facebook", "facebook_pages"];
const SIDEBAR_KEYS = ["language", "max_clips", "focus", "script"];
function saveDefaults(opts) {
  const diff = { _v: 2 };
  for (const [k, v] of Object.entries(opts)) if (k in state.defaults && !PER_VIDEO.includes(k) && v !== state.defaults[k]) diff[k] = v;
  lsSet("flamingo.defaults", JSON.stringify(diff));
}

function newDefaults() {
  let saved = {};
  try { saved = JSON.parse(lsGet("flamingo.defaults") || lsGet("flamingo.options") || "{}"); } catch { /* ignore */ }
  if (saved._v !== 2) saved = Object.fromEntries(SIDEBAR_KEYS.filter((k) => k in saved).map((k) => [k, saved[k]]));
  const o = { ...state.defaults };
  for (const k of Object.keys(o)) if (saved[k] !== undefined && !PER_VIDEO.includes(k)) o[k] = saved[k];
  if (saved.length && saved.min_len === undefined && state.presets[saved.length]) [o.min_len, o.max_len] = state.presets[saved.length];
  return o;
}

function renderNewOptions() {
  if (!state.schema.length) return;
  const o = newDefaults();
  for (const k of PER_VIDEO) if (state.newOpts?.[k] !== undefined) o[k] = state.newOpts[k];  // keep what is ticked now
  state.newOpts = o;
  const fields = (...keys) => keys.filter((k) => state.specs[k]).map((k) => fieldHtml(state.specs[k], o[k])).join("");
  const open = $("#newOptions details")?.open;
  $("#newOptions").innerHTML = `${fields("mode")}${lengthHtml(o)}${fields("max_clips")}
    <details class="fold" ${open ? "open" : ""}><summary>More options</summary>
      ${fields("focus", "language", "script", "captions", "top_text", "ai_look", "auto_export")}</details>
    ${state.fbPages.length || o.auto_facebook ? `<details class="fold" ${o.facebook_pages || o.auto_facebook ? "open" : ""}><summary>Facebook</summary>
      ${fields("auto_facebook", "facebook_pages")}</details>` : ""}`;
  bindFields($("#newOptions"), (k, v) => {
    state.newOpts[k] = v;
    if (k === "min_len" || k === "max_len")
      $$("[data-preset]", $("#newOptions")).forEach((b) => b.classList.toggle("on", b.dataset.preset === `${state.newOpts.min_len},${state.newOpts.max_len}`));
    saveDefaults({ ...newDefaults(), ...state.newOpts });
  });
}

/* ---------------------------------------------------------------- status */
async function refreshStatus() {
  try {
    const s = await api("/api/status");
    const names = { gemini: "Gemini", groq: "Groq", openai: "your own AI" };
    const good = [s.nvenc ? "GPU" : "CPU", s.ai.length ? "AI: " + s.ai.map((x) => names[x] || x).join(" + ") : ""].filter(Boolean).join(" · ");
    const how = `Speech: ${s.groq ? "Groq Whisper" : s.cuda_whisper ? "local Whisper on the GPU" : "local Whisper on the CPU"}`;
    $("#chips").innerHTML = (s.ffmpeg ? `<span class="chip on" title="${esc(how)}">${esc(good)}</span>` : `<span class="chip off">FFmpeg is missing</span>`)
      + (s.ai.length ? "" : `<span class="chip off">Add an AI key for better picks</span>`);
    if (!s.ffmpeg) toast("FFmpeg not found. Install it with: winget install Gyan.FFmpeg", true);
  } catch { /* server down */ }
}

/* ---------------------------------------------------------------- live job events */
function connectEvents() {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    const job = JSON.parse(ev.data);
    const prev = state.jobs.get(job.id);
    state.jobs.set(job.id, job);
    renderJobs();
    if (job.status === "running" && prev?.status !== "running" && job.project_id === state.current && job.kind === "analyze")
      openProject(state.current, true);  // show "analysing" instead of a stale error
    const finished = ["done", "error", "cancelled"].includes(job.status);
    if (finished && prev?.status !== job.status) {
      if (job.status === "error") toast(job.message, true);
      else if (job.status === "done") toast(job.kind === "analyze" ? "Clips are ready" : (job.label || "").startsWith("Cover") ? "Cover updated" : (job.label || "").startsWith("Preview") ? "Preview ready" : "Clip exported");
      setTimeout(() => { state.jobs.delete(job.id); renderJobs(); }, job.status === "error" ? 8000 : 2500);
      loadProjects();
      if (job.project_id && job.project_id === state.current) openProject(state.current, true);
    }
  };
  es.onerror = () => { es.close(); setTimeout(connectEvents, 3000); };
}

function renderJobs() {
  const list = [...state.jobs.values()];
  $("#jobBar").innerHTML = list.map((j) => `
    <div class="job">
      <div class="top"><b>${esc(j.label)}</b><span class="spacer"></span><span>${Math.round(j.progress)}%</span>
        ${["queued", "running"].includes(j.status) ? `<button class="btn small ghost" data-cancel="${j.id}">Cancel</button>` : ""}</div>
      <div class="bar"><i style="width:${j.progress}%"></i></div>
      <div class="msg">${esc(j.status === "queued" ? "Waiting in queue…" : j.message)}</div>
    </div>`).join("");
  $$("[data-cancel]", $("#jobBar")).forEach((b) => b.onclick = () => api(`/api/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }));
}

const projectBusy = (p) => [...state.jobs.values()].some((j) => j.project_id === p.id && ["queued", "running"].includes(j.status));

/* ---------------------------------------------------------------- projects */
async function createProject() {
  const source = $("#source").value.trim();
  if (!source) { toast("Paste a YouTube link or pick a video file first.", true); return; }
  if (state.newOpts?.auto_facebook && !state.newOpts.facebook_pages) { toast("Tick the Facebook Pages for this video, or turn off automatic posting.", true); return; }
  const btn = $("#btnCreate");
  btn.disabled = true; btn.textContent = "Checking source…";
  try {
    const options = { ...newDefaults(), ...state.newOpts };
    const { project, job } = await api("/api/projects", { method: "POST", body: { source, options } });
    state.jobs.set(job.id, job); renderJobs();
    $("#source").value = ""; $("#linkHint").hidden = true;
    state.newOpts.facebook_pages = ""; renderNewOptions();  // the next video gets its own Pages
    await loadProjects();
    state.tab = "clips";
    openProject(project.id);
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = "Find clips"; }
}

async function loadProjects() {
  try {
    const list = await api("/api/projects");
    $("#projectList").innerHTML = list.length ? list.map((p) => `
      <button class="pitem ${p.id === state.current ? "active" : ""}" data-id="${p.id}" title="${esc(p.title)}">
        <span class="pic" ${/^https:\/\/[^"'()\s]+$/.test(p.thumbnail || "") ? `style="background-image:url('${esc(p.thumbnail)}')"` : ""}>${p.thumbnail ? "" : "▶"}</span>
        <span class="t"><div>${esc(p.title)}</div><div class="m">${dur(p.duration)} · ${p.clips} clip${p.clips === 1 ? "" : "s"}${p.pages ? " · → " + esc(splitPages(p.pages).join(", ")) : ""}</div></span>
        <span class="badge ${esc(p.status)}">${esc({ analyzing: "Working", error: "Failed", new: "New" }[p.status] || p.status)}</span>
      </button>`).join("") : `<div class="empty">No projects yet.</div>`;
    $$(".pitem", $("#projectList")).forEach((el) => el.onclick = () => openProject(el.dataset.id));
    return list;
  } catch { return null; }
}

async function openProject(id, quiet = false) {
  try {
    const p = await api(`/api/projects/${id}`);
    if (state.current !== id) state.tab = "clips";
    state.current = id; state.project = p;
    lsSet("flamingo.project", id);
    renderProject();
    $$(".pitem").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  } catch (e) { if (!quiet) toast(e.message, true); }
}

function analysisOutdated(p) {
  const used = p.analysed_with;
  if (!used || p.status !== "ready") return false;
  return Object.keys(used).some((k) => String(used[k]) !== String(p.options[k]));
}

function renderProject() {
  const p = state.project;
  const busy = projectBusy(p);
  const langName = { en: "English", hi: "Hindi", hinglish: "Hinglish" }[p.language] || "—";
  const methodName = { gemini: "Gemini", groq: "Groq", openai: "your own AI", heuristic: "the built-in scorer", action: "motion and sound" }[p.method] || "—";
  const silent = p.status === "ready" && !p.engine && p.clips.some((c) => c.parts);
  const selected = p.clips.filter((c) => c.selected !== false).length;
  $("#projectView").innerHTML = `
    <div class="phead">
      <h1>${esc(p.title)}</h1>
      <button class="btn" id="btnReanalyze" ${busy ? "disabled" : ""} title="Find clips again with this project's settings">Find clips again</button>
      <button class="btn" id="btnFolder">Open exports</button>
      <button class="btn ghost danger" id="btnDelete">Delete</button>
    </div>
    <div class="pmeta">
      <span>${dur(p.source.duration)}</span><span>${p.source.width}×${p.source.height}</span>
      ${p.status !== "ready" ? "" : silent ? `<span>No talking, picked by picture (${esc(methodName)})</span>`
        : `<span>${esc(langName)}</span><span title="Transcribed by ${esc(p.engine)}">Picked by ${esc(methodName)}</span>`}
    </div>
    ${p.error ? `<div class="perr">${esc(p.error)}</div>` : ""}
    <div id="bannerSlot"></div>
    <div class="tabs">
      <button class="tab ${state.tab === "clips" ? "on" : ""}" data-tab="clips">Clips (${p.clips.length})</button>
      <button class="tab ${state.tab === "settings" ? "on" : ""}" data-tab="settings">Settings</button>
    </div>
    <div id="tabBody"></div>`;
  $("#btnReanalyze").onclick = () => reanalyse();
  $("#btnFolder").onclick = () => api(`/api/projects/${p.id}/open-folder`, { method: "POST" }).catch((e) => toast(e.message, true));
  $("#btnDelete").onclick = deleteProject;
  $$(".tab").forEach((t) => t.onclick = () => { state.tab = t.dataset.tab; renderProject(); });
  updateBanner();
  if (state.tab === "settings") renderSettingsTab(); else renderClipsTab(selected);
}

function updateBanner() {
  const slot = $("#bannerSlot");
  if (!slot) return;
  const p = state.project;
  slot.innerHTML = analysisOutdated(p) ? `<div class="banner">Clip-finding settings changed since the last analysis.
    <span class="spacer"></span><button class="btn small" id="btnReanalyze2" ${projectBusy(p) ? "disabled" : ""}>Find clips again</button></div>` : "";
  if ($("#btnReanalyze2")) $("#btnReanalyze2").onclick = () => reanalyse(true);
}

/* ---------------------------------------------------------------- clips tab */
function sortedClips() {
  const list = [...state.project.clips];
  if (state.sort === "time") list.sort((a, b) => a.start - b.start);
  else list.sort((a, b) => (b.score || 0) - (a.score || 0));
  return list;
}

function renderClipsTab(selected) {
  const p = state.project;
  const body = $("#tabBody");
  if (p.status === "analyzing" || p.status === "new") { body.innerHTML = `<div class="empty">Analysing… clips will appear here.</div>`; return; }
  body.innerHTML = `
    <div class="toolbar">
      <label class="check" style="margin:0"><input type="checkbox" id="btnAll" ${p.clips.length && selected === p.clips.length ? "checked" : ""}> Select all</label>
      <select id="sortBy"><option value="score">Best first</option><option value="time">Timeline order</option></select>
      <button class="btn small" id="btnAdd" ${p.status !== "ready" ? "disabled" : ""}>＋ Add clip</button>
      <span class="spacer"></span><span class="count">${selected} of ${p.clips.length} selected</span>
      <button class="btn primary" id="btnRenderSel" ${!selected ? "disabled" : ""}>Export selected</button>
    </div>
    ${p.clips.length ? "" : `<div class="empty">No clips. Try a wider clip length in Settings, then press Find clips again.</div>`}
    <div class="clips">${sortedClips().map(clipCard).join("")}</div>`;
  $("#sortBy").value = state.sort;
  $("#sortBy").onchange = (e) => { state.sort = e.target.value; renderProject(); };
  $("#btnAll").onchange = (e) => selectAll(e.target.checked);
  $("#btnAdd").onclick = openAddClip;
  $("#btnRenderSel").onclick = () => renderClips(p.clips.filter((c) => c.selected !== false).map((c) => c.id));
  p.clips.forEach(bindClip);
}

async function selectAll(on) {
  const p = state.project;
  await Promise.all(p.clips.filter((c) => (c.selected !== false) !== on).map((c) =>
    api(`/api/projects/${p.id}/clips/${c.id}`, { method: "PATCH", body: { selected: on } }).then(() => { c.selected = on; })))
    .catch((e) => toast(e.message, true));
  renderProject();
}

const clipLen = (c) => c.parts ? c.parts.reduce((t, [a, b]) => t + b - a, 0) : c.end - c.start;
const youtube = (from, to, play = false) => `<iframe loading="lazy" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen
  src="https://www.youtube-nocookie.com/embed/${encodeURIComponent(state.project.source.video_id)}?start=${Math.floor(from)}&end=${Math.ceil(to)}&rel=0&autoplay=${play ? 1 : 0}"></iframe>`;

function preview(c) {
  const p = state.project;
  const [from, to] = c.parts ? c.parts[0] : [c.start, c.end];
  if (p.source.kind === "url" && p.source.is_youtube) return youtube(from, to);
  if (p.source.kind === "file") return `<video preload="metadata" controls src="/api/projects/${p.id}/media#t=${from}"></video>`;
  return `<div class="empty">Preview not available</div>`;
}

/** Play only these ranges of a source video, one after another. */
function playRanges(v, ranges) {
  let i = 0;
  v.addEventListener("play", () => {
    const at = ranges.findIndex(([a, b]) => v.currentTime >= a - 0.3 && v.currentTime < b - 0.05);
    if (at >= 0) i = at; else { i = 0; v.currentTime = ranges[0][0]; }
  });
  v.addEventListener("timeupdate", () => {
    if (v.paused || v.seeking || v.currentTime < ranges[i][1]) return;
    if (i + 1 < ranges.length) v.currentTime = ranges[++i][0]; else v.pause();
  });
}

function previewShape() {
  const s = state.project.source;
  if (s.kind === "file" && s.width && s.height && s.height > s.width)
    return `aspect-ratio:${s.width}/${s.height};max-height:440px;width:auto;margin:0 auto;`;
  return "";
}

function clipCard(c) {
  const r = c.render;
  const pv = c.preview;
  const o = state.project.options;
  const len = clipLen(c);
  const outOfRange = len < o.min_len - 1 || len > o.max_len + 3;
  const said = c.text || c.sees || "";
  const names = { hook: ["Hook", "Would a stranger stop scrolling?"], payoff: ["Payoff", "Does the ending deliver?"],
    clear: ["Clear", "Does it make sense on its own?"], feeling: ["Feeling", "Funny, surprising, moving or useful?"] };
  return `
  <article class="clip ${c.selected === false ? "unselected" : ""}" data-clip="${c.id}">
    <div class="preview" style="${previewShape()}">${preview(c)}</div>
    <div class="cbody">
      <div class="tagline">
        <input type="checkbox" data-f="selected" title="Include in Export selected" aria-label="Include in Export selected" ${c.selected === false ? "" : "checked"}>
        ${c.source === "manual" ? `<span>Added by you</span>` : `<span class="score" title="Predicted strength out of 100">${c.score}</span>`}
        <span class="${outOfRange ? "bad" : ""}" title="${outOfRange ? "Outside the clip length in Settings" : "Clip length"}">${len.toFixed(1)} s</span>
        <span class="spacer"></span><span>${c.parts ? `${c.parts.length} shot${c.parts.length > 1 ? "s" : ""}` : `${fmt(c.start)} – ${fmt(c.end)}`}</span></div>
      <input class="title" data-f="title" value="${esc(c.title)}" title="Title (also the file name)" aria-label="Title">
      <input class="hook" data-f="hook" value="${esc(c.hook)}" placeholder="Text at the top of the video" title="Text at the top of the video" aria-label="Text at the top of the video">
      ${c.ratings ? `<div class="ratings" title="Rated by the AI, 0 to 10">${Object.entries(names).map(([k, [n, why]]) =>
        `<span title="${why}">${n} ${c.ratings[k]}<i style="--v:${c.ratings[k] * 10}%"></i></span>`).join("")}</div>` : ""}
      ${c.reason && c.source !== "manual" ? `<div class="reason">${esc(c.reason)}</div>` : ""}
      ${said ? `<div class="ctext" title="Click to show all">${c.text ? "" : "Shows: "}${esc(said)}</div>` : ""}
      <div class="cactions">
        <button class="btn small" data-act="trim" title="${c.parts ? "Choose the shots" : "Set the start and end by clicking words"}">${c.parts ? "Shots" : "Trim"}</button>
        <button class="btn small" data-act="quick" title="Quick small render of the final cut, to check before exporting">Preview</button>
        <span class="spacer"></span>
        <button class="btn small primary" data-act="render">${r ? "Export again" : "Export"}</button>
      </div>
      <details class="fold more" ${state.more.has(c.id) ? "open" : ""}><summary>More</summary>
        ${o.cover === "designed" ? `<label class="lbl">Cover text (*word* = coloured)</label><input data-f="cover_text" value="${esc(c.cover_text || "")}" maxlength="60"
          placeholder="The AI writes it on export" title="Big text on the cover image. 2-4 words work best.">` : ""}
        ${ideaChips(c, "hooks", "hook", "Top text")}
        ${o.cover === "designed" ? ideaChips(c, "covers", "cover_text", "Cover") : ""}
        <div class="tools">
          <button class="btn small ghost" data-act="ideas" title="AI writes 3 top texts${o.cover === "designed" ? " and 3 cover titles" : ""} to pick from">💡 Ideas</button>
          <button class="btn small ghost" data-act="post" title="AI writes a YouTube title, caption and hashtags">📝 Post text</button>
          ${c.parts ? "" : `<button class="btn small ghost" data-act="captions">✎ Captions</button>`}
          <button class="btn small ghost danger" data-act="delete">Remove clip</button>
        </div></details>
      ${postBox(c)}
    </div>
    ${pv ? `<div class="rendered quickcut"><video controls preload="metadata" src="${esc(pv.url)}?v=${Math.round(pv.at || 0)}"></video>
      <div class="info"><b>Quick preview</b><span>A small copy to check, not the export</span>
      <span>${(+pv.seconds).toFixed(1)}s · ${esc(pv.layout || "")} · made ${new Date(pv.at * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
      ${pv.own_subs ? `<span>📝 Video has its own subtitles: full frame</span>` : ""}
      <span>Changed something? Press Preview again.</span></div></div>` : ""}
    ${r ? `<div class="rendered"><video controls preload="metadata" src="${esc(r.url)}?v=${Math.round(r.at || 0)}"></video>
      ${r.cover ? `<a href="${esc(r.cover)}?v=${Math.round(r.at || 0)}" target="_blank" title="Open the cover image"><img class="cover" alt="Cover" src="${esc(r.cover)}?v=${Math.round(r.at || 0)}"></a>` : ""}
      <div class="info"><b>Exported</b><span>${esc(r.file)}</span>
      <span>${r.size_mb} MB · ${esc(r.layout)} · ${esc(r.script)}${r.resolution ? " · " + esc(r.resolution) + "p" : ""}</span>
      ${r.own_subs ? `<span title="Change this under Framing → Video has its own subtitles">📝 Video has its own subtitles: full frame${r.script === "none" ? ", our captions skipped" : ""}</span>` : ""}
      ${r.seconds ? `<span>${(+r.seconds).toFixed(1)}s${r.cold_open ? " · cold open" : ""}${r.cuts ? ` · ${r.cuts} pause${r.cuts > 1 ? "s" : ""} cut out` : ""}</span>` : ""}
      <div class="row"><a class="btn small" href="${esc(r.url)}" download>Download</a>
        ${r.cover ? `<a class="btn small ghost" href="${esc(r.cover)}?v=${Math.round(r.at || 0)}" download title="Cover image for the Reel">Cover</a>` : ""}
        <button class="btn small" data-act="facebook" title="Send this clip and its post text to your Facebook Pages">Send to Facebook</button></div>
      ${sentPages(c).length ? `<span>Sent to ${esc(sentPages(c).join(", "))} ✔ See PostGenie for the posting times.</span>` : ""}
      ${c.facebook?.error ? `<span style="color:var(--err)">Not sent to Facebook: ${esc(c.facebook.error)}</span>` : ""}
      ${o.cover === "designed" ? `<div class="row"><button class="btn small ghost" data-act="cover" title="Remake the cover with the current cover text">Update cover</button>
        <button class="btn small ghost" data-act="cover-next" title="Try the next-best moment">Next picture</button></div>` : ""}</div></div>` : ""}
  </article>`;
}

function bindClip(c) {
  const el = document.querySelector(`[data-clip="${c.id}"]`);
  if (!el) return;
  $$("[data-f]", el).forEach((inp) => inp.addEventListener("change", async () => {
    const f = inp.dataset.f;
    const value = f === "selected" ? inp.checked : inp.value;
    try {
      const updated = await api(`/api/projects/${state.current}/clips/${c.id}`, { method: "PATCH", body: { [f]: value } });
      Object.assign(c, updated);
      if (f === "selected") renderProject();
    } catch (e) { toast(e.message, true); inp.value = c[f]; }
  }));
  const words = $(".ctext", el);
  if (words) words.onclick = () => words.classList.toggle("open");
  $(".more", el).ontoggle = (e) => state.more[e.target.open ? "add" : "delete"](c.id);
  $('[data-act="trim"]', el).onclick = () => openTrim(c);
  $('[data-act="render"]', el).onclick = () => renderClips([c.id]);
  const cap = $('[data-act="captions"]', el);
  if (cap) cap.onclick = () => openCaptions(c);
  $('[data-act="post"]', el).onclick = (e) => getPost(c, e.currentTarget);
  $$("[data-copy]", el).forEach((b) => b.onclick = () => copyText(postText(c.post, b.dataset.copy)));
  $('[data-act="quick"]', el).onclick = () => quickPreview(c);
  $('[data-act="ideas"]', el).onclick = (e) => getIdeas(c, e.currentTarget);
  $$("[data-idea]", el).forEach((b) => b.onclick = () => {
    const inp = $(`[data-f="${b.dataset.idea}"]`, el);
    if (!inp) return;
    inp.value = b.dataset.text;
    inp.dispatchEvent(new Event("change"));
    $$(`[data-idea="${b.dataset.idea}"]`, el).forEach((x) => x.classList.toggle("on", x === b));
    if (b.dataset.idea === "cover_text" && c.render) toast("Cover text set. Press Update cover to apply it.");
  });
  $('[data-act="delete"]', el).onclick = () => deleteClip(c);
  const fb = $('[data-act="facebook"]', el);
  if (fb) fb.onclick = () => openFacebook(c);
  for (const [act, next] of [["cover", false], ["cover-next", true]]) {
    const b = $(`[data-act="${act}"]`, el);
    if (b) b.onclick = () => redoCover(c, next);
  }
  const v = $(".preview video", el);
  if (v) playRanges(v, c.parts || [[c.start, c.end]]);
}

function redrawClip(c) {
  const el = document.querySelector(`[data-clip="${c.id}"]`);
  if (el) { el.outerHTML = clipCard(c); bindClip(c); }
}

/* ---------------------------------------------------------------- start and end (or the shots of a wordless clip) */
async function openTrim(c) {
  const t = state.trim = { clip: c, start: c.start, end: c.end, parts: c.parts ? c.parts.map((p) => [...p]) : null, words: [], pick: "start" };
  $("#trimTitle").textContent = t.parts ? "Choose the shots" : "Set start and end";
  $("#trimHint").textContent = t.parts ? "The first shot is what people see first, so put the strongest one there."
    : "Click the word the clip should start with, then the word it should end with.";
  $("#trimBody").innerHTML = `<div class="empty">Loading…</div>`;
  $("#trimEdges").innerHTML = "";
  $("#dlgTrim").showModal();
  playPiece(t.parts ? t.parts[0][0] : c.start, t.parts ? t.parts[0][1] : c.end, false);
  if (!t.parts) {
    try { t.words = (await api(`/api/projects/${state.current}/clips/${c.id}/words`)).words; }
    catch (e) { toast(e.message, true); }
    if (state.trim !== t) return;  // closed, or another clip was opened
  }
  drawTrim();
  $("#trimBody .in")?.scrollIntoView({ block: "center" });
}

function playPiece(from, to, play = true) {
  const src = state.project.source, box = $("#trimScreen");
  if (src.kind === "url") { box.innerHTML = src.is_youtube ? youtube(from, to, play) : ""; return; }
  let v = $("video", box);
  if (!v) {
    box.innerHTML = `<video controls preload="metadata" src="/api/projects/${state.current}/media"></video>`;
    v = $("video", box);
    v.addEventListener("timeupdate", () => { if (v.currentTime >= +v.dataset.to) { v.pause(); v.dataset.to = Infinity; } });
  }
  v.dataset.to = to;
  v.currentTime = from;
  if (play) v.play().catch(() => { /* the browser can't play this file type */ });
}

function drawTrim() {
  const t = state.trim;
  const len = clipLen(t);
  $("#trimLen").textContent = `${len.toFixed(1)} s`;
  if (t.parts) {
    $("#trimBody").innerHTML = t.parts.map(([a, b], i) => `<div class="shot"><b>${i + 1}</b><span>${fmt(a)} – ${fmt(b)}</span>
      <span class="muted">${(b - a).toFixed(1)} s</span><span class="spacer"></span>
      <button class="btn small ghost" data-play="${i}">Play</button>
      ${i ? `<button class="btn small ghost" data-top="${i}">Put first</button>` : ""}
      ${t.parts.length > 1 ? `<button class="btn small ghost danger" data-drop="${i}">Remove</button>` : ""}</div>`).join("");
    $$("[data-play]").forEach((b) => b.onclick = () => playPiece(...t.parts[b.dataset.play]));
    $$("[data-top]").forEach((b) => b.onclick = () => { t.parts.unshift(...t.parts.splice(b.dataset.top, 1)); drawTrim(); });
    $$("[data-drop]").forEach((b) => b.onclick = () => { t.parts.splice(b.dataset.drop, 1); drawTrim(); });
    return;
  }
  const edge = (k, name) => `<div class="edge ${t.pick === k ? "on" : ""}" data-edge="${k}">
    <div class="row" style="margin:0"><b>${name}</b><span class="spacer"></span><button class="btn small" data-hear="${k}">▶ Listen</button></div>
    <div class="row">${[-0.5, -0.1].map((d) => `<button class="btn" data-move="${k}" data-by="${d}" title="${d} s">${d}</button>`).join("")}
      <input type="number" step="0.1" min="0" value="${t[k].toFixed(2)}" data-time="${k}" aria-label="${name} in seconds">
      ${[0.1, 0.5].map((d) => `<button class="btn" data-move="${k}" data-by="${d}" title="+${d} s">+${d}</button>`).join("")}</div></div>`;
  $("#trimEdges").innerHTML = edge("start", "Start") + edge("end", "End");
  const max = state.project.source.duration || 1e9;
  const set = (k, v) => { if (isFinite(v)) t[k] = Math.max(0, Math.min(max, +v.toFixed(2))); drawTrim(); };
  $$("[data-edge]").forEach((b) => b.onclick = () => { t.pick = b.dataset.edge; drawTrim(); });
  $$("[data-move]").forEach((b) => b.onclick = (e) => { e.stopPropagation(); set(b.dataset.move, t[b.dataset.move] + +b.dataset.by); });
  $$("[data-time]").forEach((b) => { b.onclick = (e) => e.stopPropagation(); b.onchange = () => set(b.dataset.time, +b.value); });
  $$("[data-hear]").forEach((b) => b.onclick = (e) => {
    e.stopPropagation();
    if (b.dataset.hear === "start") playPiece(t.start, Math.min(t.end, t.start + 4)); else playPiece(Math.max(t.start, t.end - 4), t.end);
  });

  const body = $("#trimBody");
  if (!t.words.length) { body.innerHTML = `<div class="empty">No words here. Use the buttons to move the start and end.</div>`; return; }
  const inside = t.words.map((w) => { const mid = (w.from + w.to) / 2; return mid > t.start && mid < t.end; });
  const first = inside.indexOf(true), last = inside.lastIndexOf(true), top = body.scrollTop;
  body.innerHTML = t.words.map((w, i) => `<button data-w="${i}" class="${inside[i] ? "in" : ""}${i === first ? " first" : ""}${i === last ? " last" : ""}">${esc(w.w)}</button>${w.pause ? `<span class="gap" title="Pause">|</span>` : " "}`).join("");
  body.scrollTop = top;
  $$("[data-w]", body).forEach((b) => b.onclick = () => {
    const w = t.words[b.dataset.w];
    if (t.pick === "start") {
      const keep = t.end - t.start;
      t.start = w.from;
      if (t.end - t.start < 1) t.end = Math.min(max, t.start + keep);
      t.pick = "end";
    } else if (w.to - t.start < 1) { toast("The last word must come after the first one.", true); return; }
    else t.end = w.to;
    drawTrim();
  });
}

async function saveTrim() {
  const t = state.trim, c = t.clip;
  if (!t.parts && t.end - t.start < 1) { toast("The end must be after the start.", true); return; }
  try {
    const got = await api(`/api/projects/${state.current}/clips/${c.id}`, { method: "PATCH", body: t.parts ? { parts: t.parts } : { start: t.start, end: t.end } });
    for (const k of Object.keys(c)) if (!(k in got)) delete c[k];
    Object.assign(c, got);
    $("#dlgTrim").close();
    redrawClip(c);
    toast(c.render ? "Saved. Export again to use the new cut." : "Saved");
  } catch (e) { toast(e.message, true); }
}

async function renderClips(ids) {
  if (!ids.length) { toast("Select at least one clip.", true); return; }
  try {
    const { jobs } = await api(`/api/projects/${state.current}/render`, { method: "POST", body: { clip_ids: ids } });
    jobs.forEach((j) => state.jobs.set(j.id, j)); renderJobs();
    toast(`Exporting ${ids.length} clip${ids.length > 1 ? "s" : ""}…`);
  } catch (e) { toast(e.message, true); }
}

function ideaChips(c, key, field, label) {
  const list = (c.ideas && c.ideas[key]) || [];
  if (!list.length) return "";
  return `<div class="idea-row"><span class="lbl">${label}:</span>${list.map((t) =>
    `<button class="idea-chip${(c[field] || "") === t ? " on" : ""}" data-idea="${field}" data-text="${esc(t)}" title="Use this">${esc(t)}</button>`).join("")}</div>`;
}

async function getIdeas(c, btn) {
  btn.disabled = true; btn.textContent = "💡 Thinking…";
  try {
    c.ideas = await api(`/api/projects/${state.current}/clips/${c.id}/ideas`, { method: "POST" });
    redrawClip(c);
  } catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = "💡 Ideas"; }
}

function postText(post, part) {
  return part === "title" ? post.youtube_title : `${post.caption}\n\n${post.hashtags.join(" ")}`;
}

function postBox(c) {
  if (!c.post) return "";
  return `<div class="post">
    <div class="row"><b>YouTube title</b><span class="spacer"></span><button class="btn small ghost" data-copy="title">Copy</button></div>
    <div>${esc(c.post.youtube_title)}</div>
    <div class="row"><b>Caption + hashtags</b><span class="spacer"></span><button class="btn small ghost" data-copy="caption">Copy</button></div>
    <div class="cap">${esc(postText(c.post, "caption"))}</div></div>`;
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast("Copied"); }
  catch { toast("Couldn't copy. Select the text and press Ctrl+C.", true); }
}

async function getPost(c, btn) {
  btn.disabled = true; btn.textContent = "📝 Writing…";
  try {
    c.post = await api(`/api/projects/${state.current}/clips/${c.id}/post`, { method: "POST" });
    redrawClip(c);
  } catch (e) { toast(e.message, true); btn.disabled = false; btn.textContent = "📝 Post text"; }
}

const splitPages = (v) => String(v || "").split("|").filter(Boolean);
const sentPages = (c) => Object.keys(c.facebook?.sent || {});

async function loadPages() {
  const before = state.fbPages.join("|");
  try { state.fbPages = (await api("/api/facebook/pages")).pages; } catch { state.fbPages = []; }
  if (state.fbPages.join("|") !== before) renderNewOptions();
}

async function openFacebook(c) {
  await loadPages();
  if (!state.fbPages.length) { toast("No Facebook Pages found. Choose PostGenie's main folder in ⚙ Settings.", true); return; }
  const chosen = splitPages(state.project.options.facebook_pages), sent = sentPages(c);
  state.fbClip = c;
  $("#fbPages").innerHTML = state.fbPages.map((p) => `<label class="check"><input type="checkbox" value="${esc(p)}"
    ${chosen.includes(p) && !sent.includes(p) ? "checked" : ""}> ${esc(p)}${sent.includes(p) ? " (already sent, tick to send again)" : ""}</label>`).join("");
  $("#dlgFacebook").showModal();
}

async function sendToFacebook() {
  const c = state.fbClip, btn = $("#btnFbSend");
  const pages = $$("#fbPages input:checked").map((x) => x.value);
  if (!pages.length) { toast("Tick at least one Page.", true); return; }
  btn.disabled = true;
  try {
    const again = pages.some((p) => sentPages(c).includes(p));
    c.facebook = await api(`/api/projects/${state.current}/clips/${c.id}/facebook`, { method: "POST", body: { pages, again } });
    $("#dlgFacebook").close();
    redrawClip(c);
    if (c.facebook.error) toast("Not sent to " + c.facebook.error, true); else toast(`Sent to ${pages.length} Page${pages.length > 1 ? "s" : ""} ✔`);
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; }
}

async function quickPreview(c) {
  try {
    const { job } = await api(`/api/projects/${state.current}/clips/${c.id}/preview`, { method: "POST" });
    state.jobs.set(job.id, job); renderJobs();
    toast("Making a quick preview…");
  } catch (e) { toast(e.message, true); }
}

async function redoCover(c, next) {
  try {
    const { job } = await api(`/api/projects/${state.current}/clips/${c.id}/cover`, { method: "POST", body: { next } });
    state.jobs.set(job.id, job); renderJobs();
    toast(state.project.options.cover_intro ? "Making a new cover… (Re-export to update the first frame too)" : "Making a new cover…");
  } catch (e) { toast(e.message, true); }
}

async function deleteClip(c) {
  if (!confirm(`Remove “${c.title}” from this project? (An exported file stays in the exports folder.)`)) return;
  try {
    await api(`/api/projects/${state.current}/clips/${c.id}`, { method: "DELETE" });
    state.project.clips = state.project.clips.filter((x) => x.id !== c.id);
    renderProject(); loadProjects();
  } catch (e) { toast(e.message, true); }
}

function parseTime(s) {
  s = String(s || "").trim();
  if (!s) return NaN;
  return s.split(":").reverse().reduce((acc, part, i) => acc + (parseFloat(part) || 0) * 60 ** i, 0);
}

function openAddClip() {
  const p = state.project;
  const last = [...p.clips].sort((a, b) => b.end - a.end)[0];
  const start = last ? Math.min(last.end, p.source.duration - 5) : 0;
  $("#newStart").value = fmt(start);
  $("#newEnd").value = fmt(Math.min(p.source.duration, start + (p.options.min_len + p.options.max_len) / 2));
  $("#newTitle").value = "";
  $("#dlgAddClip").showModal();
}

async function addClip() {
  const start = parseTime($("#newStart").value), end = parseTime($("#newEnd").value);
  if (!(end > start)) { toast("End must be after start.", true); return; }
  try {
    const clip = await api(`/api/projects/${state.current}/clips`, { method: "POST", body: { start, end, title: $("#newTitle").value } });
    state.project.clips.push(clip);
    $("#dlgAddClip").close();
    renderProject(); loadProjects();
    toast("Clip added");
  } catch (e) { toast(e.message, true); }
}

async function reanalyse(skipConfirm = false) {
  if (!skipConfirm && state.project.clips.length && !confirm("Find clips again with this project's settings? Current clips will be replaced.")) return;
  try {
    const { job } = await api(`/api/projects/${state.current}/analyze`, { method: "POST", body: {} });
    state.jobs.set(job.id, job); renderJobs();
    state.tab = "clips";
  } catch (e) { toast(e.message, true); }
}

async function deleteProject() {
  if (!confirm("Delete this project? Exported clips stay in the exports folder.")) return;
  try {
    await api(`/api/projects/${state.current}`, { method: "DELETE" });
    state.current = null; state.project = null;
    lsSet("flamingo.project", "");
    $("#projectView").innerHTML = `<div class="welcome"><h1>Project deleted</h1></div>`;
    loadProjects();
  } catch (e) { toast(e.message, true); }
}

/* ---------------------------------------------------------------- settings tab */
const GROUP_NOTES = { "Find clips": "press Find clips again to apply", Captions: "applies on export", "Top text": "applies on export",
  Framing: "applies on export", Output: "applies on export", "Reels boost": "applies on export",
  Facebook: "posts publicly through PostGenie" };

function renderSettingsTab() {
  const o = state.project.options;
  const groups = [...new Set(state.schema.map((s) => s.group))];
  $("#tabBody").innerHTML = `
    <div class="setwrap">
      <div>
        <div class="setgrid">${groups.map((g) => `
          <section class="card"><h3>${esc(g)} <small>${esc(GROUP_NOTES[g] || "")}</small></h3>
            ${g === "Find clips" ? fieldHtml(state.specs.language, o.language) + lengthHtml(o) + groupHtml(g, o, ["language", "min_len", "max_len"])
              : groupHtml(g, o)}
          </section>`).join("")}
        </div>
        <div class="setactions">
          <button class="btn primary" id="btnReels" title="Dead-air cuts, cold open, zooms, key words, progress bar, 15-35 s clips">Apply Reels settings</button>
          <button class="btn" id="btnMakeDefault" title="New projects start with these settings">Use for new projects</button>
          <button class="btn ghost" id="btnResetOpts">Reset to defaults</button>
          <span class="saved" id="savedTick">Saved ✓</span>
        </div>
      </div>
      <div class="previewcol">
        <div class="phone" id="phone"></div>
        <div class="hint">Live preview of captions and top text. Export a clip to see the real result.</div>
      </div>
    </div>`;
  const save = debounce(saveOptions, 350);
  bindFields($("#tabBody"), (k, v) => {
    const opts = state.project.options;
    opts[k] = v;
    if (k === "min_len" || k === "max_len")
      $$("[data-preset]", $("#tabBody")).forEach((b) => b.classList.toggle("on", b.dataset.preset === `${opts.min_len},${opts.max_len}`));
    pendingOpts[k] = v;
    drawPhone();
    save();
  });
  $("#btnMakeDefault").onclick = () => { saveDefaults(state.project.options); renderNewOptions(); toast("New projects will use these settings"); };
  $("#btnReels").onclick = async () => {
    Object.assign(pendingOpts, state.reelsPreset); await saveOptions(); renderProject();
    toast("Reels settings applied. Re-export clips to see them (for the clip length, press Find clips again).");
  };
  $("#btnResetOpts").onclick = async () => {
    if (!confirm("Reset all of this project's settings to the defaults?")) return;
    Object.assign(pendingOpts, state.defaults); await saveOptions(); renderProject();
  };
  drawPhone();
}

const pendingOpts = {};
async function saveOptions() {
  const body = { ...pendingOpts };
  for (const k of Object.keys(pendingOpts)) delete pendingOpts[k];
  if (!Object.keys(body).length) return;
  try {
    const saved = await api(`/api/projects/${state.current}/options`, { method: "PATCH", body });
    state.project.options = saved;
    const tick = $("#savedTick");
    if (tick) { tick.classList.add("show"); setTimeout(() => tick.classList.remove("show"), 1200); }
    // values may have been corrected by the server (e.g. min > max)
    for (const [k, v] of Object.entries(saved)) {
      const el = $(`#tabBody [data-k="${k}"]`);
      if (el && document.activeElement !== el && String(readField(el)) !== String(v)) {
        if (el.type === "checkbox") el.checked = v; else el.value = v;
      }
    }
    updateBanner();
  } catch (e) { toast(e.message, true); }
}

function sampleWords() {
  const c = state.project?.clips?.[0];
  const text = (c?.text || "This is how your captions will look on the video").split(/\s+/).slice(0, 12);
  return text.length ? text : ["Your", "captions", "here"];
}

function drawPhone() {
  const phone = $("#phone");
  if (!phone) return;
  const o = state.project.options;
  const scale = phone.clientWidth / 1080;
  const words = sampleWords();
  const deva = words.some((w) => DEVANAGARI.test(w));
  const upperDefault = o.style === "karaoke" || o.style === "neon";
  const upper = !deva && (o.uppercase === "on" || (o.uppercase === "auto" && upperDefault));
  const n = +o.words_per_line || (upperDefault ? 3 : 4);
  const line = words.slice(0, n).map((w, i) => {
    const t = esc(upper ? w.toUpperCase() : w);
    const hi = (o.style === "karaoke" || o.style === "neon") && i === Math.min(1, n - 1);
    if (hi) return `<span style="color:${esc(o.highlight)}">${t}</span>`;
    return o.keyword_pop && i === n - 1 && n > 2 ? `<span style="color:${esc(o.keyword_colour)}">${t}</span>` : t;
  }).join(" ");
  const size = (deva ? 94 : 80) * (o.caption_size / 100) * scale;
  const thumb = state.project.source.thumbnail;
  phone.style.backgroundImage = thumb ? `linear-gradient(rgba(0,0,0,.15), rgba(0,0,0,.15)), url("${thumb.replace(/"/g, "")}")` : "";
  const first = state.project.clips?.[0] || {};
  const hook = (o.top_source === "title" ? first.title : first.hook || first.title) || "Your top text";
  phone.innerHTML = `
    ${o.top_text !== "off" ? `<div class="ph-hook ${o.top_look === "dark" ? "dark" : ""}" style="top:${o.top_pos === "low" ? 50 : 12}%"><span style="font-size:${(DEVANAGARI.test(hook) ? 78 : 64) * scale}px">${esc(hook)}</span></div>` : ""}
    ${o.captions ? `<div class="ph-cap ${o.style === "boxed" ? "box" : ""}" style="bottom:${o.caption_pos}%;font-size:${size}px;
      font-weight:${o.style === "clean" ? 700 : 900}"><span class="line">${line}</span></div>` : ""}
    ${o.progress_bar ? `<div class="ph-bar" style="background:${esc(o.highlight)}"></div>` : ""}
    <div class="ph-safe" title="Bottom area is often covered by app buttons"></div>`;
  phone.querySelectorAll(".ph-cap, .ph-hook span").forEach((el) => {  // exports shrink long words to fit; so does this
    const box = el.closest(".ph-cap, .ph-hook");
    if (box.scrollWidth > box.clientWidth) el.style.fontSize = `${parseFloat(el.style.fontSize) * box.clientWidth / box.scrollWidth}px`;
  });
}
window.addEventListener("resize", () => drawPhone());

/* ---------------------------------------------------------------- captions editor */
async function openCaptions(c) {
  state.capClip = c;
  $("#capScript").value = state.project.options.script;
  $("#dlgCaptions").showModal();
  loadCaptions();
}

async function loadCaptions() {
  const c = state.capClip;
  $("#capLines").innerHTML = `<div class="empty">Loading captions… (Hinglish / English may take a few seconds)</div>`;
  try {
    const data = await api(`/api/projects/${state.current}/clips/${c.id}/captions?script=${encodeURIComponent($("#capScript").value)}`);
    state.capLines = data.lines; state.capResolved = data.script;
    $("#capInfo").textContent = `${data.lines.length} lines · edits apply to “${data.script}” captions`;
    $("#capLines").innerHTML = data.lines.map((l, i) => `
      <div class="capline"><span class="tm">${fmt(l.s)} – ${fmt(l.e)}</span><input data-i="${i}" value="${esc(l.text)}"></div>`).join("")
      || `<div class="empty">No speech in this clip.</div>`;
  } catch (e) { $("#capLines").innerHTML = `<div class="perr">${esc(e.message)}</div>`; }
}

async function checkCaptions() {
  const btn = $("#btnCapCheck"), clip = state.capClip;
  const inputs = $$("#capLines input");
  if (!inputs.length) return;
  btn.disabled = true; btn.textContent = "🔎 Checking…";
  try {
    const { fixes } = await api(`/api/projects/${state.current}/clips/${clip.id}/captions/check`,
      { method: "POST", body: { lines: inputs.map((i) => i.value) } });
    if (state.capClip !== clip || inputs[0] !== $("#capLines input")) return;  // another clip or script was opened
    $$("#capLines .fix").forEach((x) => x.remove());
    for (const f of fixes) {
      const inp = inputs[f.line];
      const b = document.createElement("button");
      b.className = "fix"; b.type = "button";
      b.textContent = f.right ? `${f.wrong} → ${f.right}` : `${f.wrong}: sounds wrong?`;
      b.title = f.right ? "Click to use this" : "The AI isn't sure what was said. Listen and type it in.";
      b.onclick = () => { if (f.right) { inp.value = inp.value.replace(f.wrong, f.right); b.remove(); } inp.focus(); };
      inp.after(b);
    }
    $("#capInfo").textContent = fixes.length ? `${fixes.length} word${fixes.length > 1 ? "s" : ""} to check` : "Nothing looks misheard";
    $("#capLines .fix")?.scrollIntoView({ block: "center" });
  } catch (e) { toast(e.message, true); }
  finally { btn.disabled = false; btn.textContent = "🔎 Check words"; }
}

async function saveCaptions() {
  const lines = state.capLines.map((l, i) => ({ ...l, text: $(`#capLines input[data-i="${i}"]`)?.value ?? l.text }));
  try {
    await api(`/api/projects/${state.current}/clips/${state.capClip.id}/captions`, { method: "PUT", body: { script: state.capResolved, lines } });
    $("#dlgCaptions").close();
    toast("Captions saved. Export the clip to apply them.");
  } catch (e) { toast(e.message, true); }
}

/* ---------------------------------------------------------------- file browser */
function openBrowser() {
  $("#dlgBrowse").showModal();
  browse(lsGet("flamingo.browse") || "");
}

async function browse(path) {
  try {
    const d = await api("/api/browse", { method: "POST", body: { path } });
    $("#browsePath").value = d.path;
    if (d.path) lsSet("flamingo.browse", d.path);
    const join = (name) => d.absolute ? name : d.path.replace(/[\\/]+$/, "") + "\\" + name;
    const rows = [];
    if (d.path) rows.push(`<div class="fitem" data-dir="${esc(d.parent)}">⬆ ..</div>`);
    d.dirs.forEach((n) => rows.push(`<div class="fitem" data-dir="${esc(join(n))}">📁 ${esc(n)}</div>`));
    d.videos.forEach((v) => rows.push(`<div class="fitem" data-file="${esc(join(v.name))}">🎬 ${esc(v.name)}<span class="sz">${v.size_mb} MB</span></div>`));
    $("#browseList").innerHTML = rows.join("") || `<div class="empty">No videos or folders here.</div>`;
    $$("[data-dir]", $("#browseList")).forEach((el) => el.onclick = () => browse(el.dataset.dir));
    $$("[data-file]", $("#browseList")).forEach((el) => el.onclick = () => {
      $("#source").value = el.dataset.file; $("#linkHint").hidden = true; $("#dlgBrowse").close();
    });
  } catch (e) { toast(e.message, true); }
}

/* ---------------------------------------------------------------- app settings (keys, engines) */
async function openSettings() {
  try {
    const s = await api("/api/settings");
    const f = $("#formSettings");
    for (const [k, v] of Object.entries(s)) {
      const el = f.elements[k];
      if (!el) continue;
      if (el.type === "checkbox") el.checked = !!v; else el.value = v ?? "";
    }
    $("#testResult").textContent = "";
    $("#dlgSettings").showModal();
  } catch (e) { toast(e.message, true); }
}

function settingsBody() {
  const body = {};
  [...$("#formSettings").elements].forEach((el) => { if (el.name) body[el.name] = el.type === "checkbox" ? el.checked : el.value; });
  return body;
}

async function storeSettings() {
  // Save the form, then show the stored (masked) values so it's clear the keys were kept.
  const s = await api("/api/settings", { method: "POST", body: settingsBody() });
  const f = $("#formSettings");
  for (const k of ["groq_api_key", "gemini_api_key", "openai_api_key"]) if (f.elements[k]) f.elements[k].value = s[k] ?? "";
  refreshStatus();
  await loadPages();
}

async function saveSettings() {
  try {
    await storeSettings();
    toast("Settings saved");
    $("#dlgSettings").close();
    if (state.project) renderProject();  // the Page list may have changed
  } catch (e) { showSettingsError(e.message); }
}

function showSettingsError(msg) {
  // Keep the reason visible inside the dialog (a toast is easy to miss).
  const el = $("#testResult");
  el.textContent = "Not saved: " + msg;
  el.style.color = "var(--err)";
  toast(msg, true);
}

async function testSettings() {
  $("#testResult").textContent = "Saving and testing…";
  $("#testResult").style.color = "";
  try {
    await storeSettings();
    const r = await api("/api/settings/test", { method: "POST" });
    $("#testResult").textContent = Object.entries(r).map(([k, v]) => `${k}: ${v}`).join("  ·  ");
  } catch (e) { showSettingsError(e.message); }
}
