/* ScanForge web app — vanilla JS, no build step. Talks to the reconstruction server on the PC. */
"use strict";

const CHUNK = 8 * 1024 * 1024;
const $view = document.getElementById("view");
const $conn = document.getElementById("conn");
let pollTimer = null;

// ------------------------------------------------------------------ utilities
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtBytes = (n) => n > 1e9 ? (n / 1e9).toFixed(2) + " GB" : n > 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.round(n / 1e3) + " kB";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
const sha256 = async (buf) => hex(await crypto.subtle.digest("SHA-256", buf));

async function api(path, opts = {}) {
  const res = await fetch(path, { credentials: "same-origin", ...opts,
    headers: { ...(opts.body && !(opts.body instanceof ArrayBuffer) ? { "Content-Type": "application/json" } : {}), ...(opts.headers || {}) } });
  if (res.status === 401) { showPairing(); throw new Error("not paired"); }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) { const e = new Error((data && data.detail) || res.statusText); e.status = res.status; e.data = data; throw e; }
  return data;
}

function stopPolling() { if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; } }

// ------------------------------------------------------------------ speech (optional)
function attachDictation(button, input) {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) { button.hidden = true; return; }
  let rec = null;
  button.addEventListener("click", () => {
    if (rec) { rec.stop(); return; }
    rec = new SR();
    rec.lang = "en-US"; rec.interimResults = true; rec.maxAlternatives = 1;
    button.classList.add("on");
    rec.onresult = (e) => { input.value = [...e.results].map((r) => r[0].transcript).join(" ").trim(); };
    rec.onerror = (e) => { if (e.error !== "aborted") alert("Voice input didn't work (" + e.error + "). Please type instead."); };
    rec.onend = () => { button.classList.remove("on"); rec = null; };
    try { rec.start(); } catch { button.classList.remove("on"); rec = null; }
  });
}

// ------------------------------------------------------------------ pairing
function showPairing(message) {
  stopPolling();
  $conn.textContent = "not paired";
  $view.innerHTML = `
    <h1>Connect to your PC</h1>
    <div class="card stack">
      <p>Open the <b>pairing link</b> shown by the ScanForge server on your PC once on this phone, or enter the pairing code:</p>
      <input id="code" type="password" placeholder="Pairing code" autocomplete="off">
      <button class="primary full" id="pairBtn">Connect</button>
      <p class="err small" id="pairErr">${esc(message || "")}</p>
    </div>`;
  document.getElementById("pairBtn").onclick = () => pair(document.getElementById("code").value.trim());
}

async function pair(token, next = "/") {
  try {
    const res = await fetch("/api/pair", { method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token }) });
    if (!res.ok) throw new Error("Wrong pairing code");
    // only allow in-app destinations (e.g. "/job/<id>" from the native app's "Follow progress")
    const dest = /^\/(job\/[\w-]+|new|tips|references)?$/.test(next) ? next : "/";
    history.replaceState(null, "", location.pathname + "#" + dest);
    route();
  } catch (e) { showPairing(e.message); }
}

// ------------------------------------------------------------------ router
async function route() {
  stopPolling();
  const h = location.hash || "#/";
  const pairMatch = h.match(/^#pair=([^&]+)(?:&next=(.+))?$/);
  if (pairMatch) return pair(decodeURIComponent(pairMatch[1]), decodeURIComponent(pairMatch[2] || "/"));
  try { await api("/api/me"); $conn.textContent = "connected"; } catch (e) { if (e.message !== "not paired") $conn.textContent = "offline"; return; }
  if (h === "#/new") return renderNew();
  if (h === "#/references") { location.replace("/references.html"); return; }
  if (h === "#/tips") return renderTips();
  const m = h.match(/^#\/job\/([\w-]+)$/);
  if (m) return renderJob(m[1]);
  return renderHome();
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ home
async function renderHome() {
  const jobs = await api("/api/jobs");
  const pending = JSON.parse(localStorage.getItem("sf_pending") || "null");
  $view.innerHTML = `
    <h1>Your scans</h1>
    <a class="btn primary full" href="#/new">＋ New scan</a>
    <a class="btn full" href="/references.html" style="margin-top:10px">Reference scans · static-object batch collection ↗</a>
    <a class="btn full" href="/pipeline.html" style="margin-top:10px">Pipeline inspector · frames, masks & 3D progress ↗</a>
    ${pending ? `<div class="card"><b>Unfinished upload:</b> ${esc(pending.name)}<br>
      <span class="muted small">Select the same ${pending.files.length} file(s) again to continue where it stopped.</span>
      <div class="row" style="margin-top:10px"><a class="btn grow" href="#/new">Resume</a>
      <button id="dropPending">Discard</button></div></div>` : ""}
    <div class="jobs" style="margin-top:14px">
      ${jobs.length ? jobs.map(jobCard).join("") : `<p class="muted">No scans yet. Put an object on a table and tap “New scan”.</p>`}
    </div>
    <h2>Accuracy helpers</h2>
    <div class="card stack small">
      <a href="/api/scale-sheet.pdf">📄 Print the ScanForge scale sheet (A4)</a>
      <span class="muted">Lay it next to the object: sizes then come out in real millimetres automatically.</span>
      <a href="#/tips">💡 How to capture for the most accurate model</a>
    </div>`;
  const drop = document.getElementById("dropPending");
  if (drop) drop.onclick = async () => {
    try { await api(`/api/jobs/${pending.jobId}`, { method: "DELETE" }); } catch {}
    localStorage.removeItem("sf_pending"); renderHome();
  };
  if (jobs.some((j) => ["running", "queued"].includes(j.status))) pollTimer = setTimeout(renderHome, 4000);
}

function jobCard(j) {
  const pct = Math.round((j.progress || 0) * 100);
  const label = { done: "ready", failed: "failed", review: "check object", running: `${pct}%`, queued: "queued",
                  uploading: "uploading", cancelled: "cancelled", stored: "lab recording" }[j.status] || j.status;
  return `<a class="job" href="#/job/${j.id}">
    ${j.thumbnail ? `<img src="/api/jobs/${j.id}/output/thumbnail.jpg" alt="">` : `<div class="ph"></div>`}
    <div class="grow"><b>${esc(j.name)}</b><br>
      <span class="pill ${j.status}">${esc(label)}</span>
      <span class="muted small">${esc(j.prompt || "")}</span></div></a>`;
}

// ------------------------------------------------------------------ tips
function renderTips() {
  $view.innerHTML = `<h1>Capture tips</h1>
  <div class="card"><b>For the most accurate model</b><ul class="hint-list">
    <li>Matte, textured objects work best. Shiny, transparent or plain single-colour objects are hard.</li>
    <li>Soft, even light. No harsh shadows, no flash.</li>
    <li>Put the printed scale sheet flat next to the object (not under it).</li>
    <li>Walk slowly all the way around: one circle low, one at eye level, one from above.</li>
    <li>Keep the object large in the frame. Every spot should appear in many photos.</li>
    <li>Don't move the object or the sheet while capturing.</li></ul></div>
  <div class="card"><b>Photos vs video</b><ul class="hint-list">
    <li><b>Photos</b>: highest detail. Take 60–150 photos with the Camera app (tap the shutter every step), then pick them all here.</li>
    <li><b>Video</b>: easiest. Record 1–2 minutes, moving slowly. ScanForge picks the sharpest frames.</li></ul></div>
  <a class="btn full" href="#/">Back</a>`;
}

// ------------------------------------------------------------------ new scan + upload
function renderNew() {
  const pending = JSON.parse(localStorage.getItem("sf_pending") || "null");
  const st = { type: pending?.type || "photos", quality: "high", confirm: true };
  $view.innerHTML = `
    <h1>${pending ? "Resume upload" : "New scan"}</h1>
    <div class="card stack">
      <div><label class="field">Name</label><input id="name" type="text" value="${esc(pending?.name || "Scan " + new Date().toLocaleString())}"></div>
      <div><label class="field">What should be scanned? (say or type; leave empty for “the object on the table”)</label>
        <div class="row"><input id="prompt" type="text" placeholder="e.g. the blue mug" value="${esc(pending?.prompt || "")}">
        <button class="mic" id="mic" aria-label="Speak">🎤</button></div></div>
    </div>
    <div class="choice" id="choice">
      <button data-type="photos"><b>📷 Photos</b><span>Most accurate. 60–150 photos from the Camera app.</span></button>
      <button data-type="video"><b>🎥 Video</b><span>Easiest. Slow 1–2 min walk around.</span></button>
      <button data-type="handheld"><b>◉ Handheld recording</b><span>Upload a ScanForge RGB-D recording ZIP.</span></button>
    </div>
    <div class="card">
      <div class="toggle"><span>Let me confirm the object before building</span><input type="checkbox" id="confirm" checked></div>
      <div class="toggle"><span>Maximum detail (slower)</span><input type="checkbox" id="max"></div>
    </div>
    <div class="card stack">
      <input id="files" type="file" hidden>
      <button class="full" id="pick">Choose photos</button>
      <div id="sel" class="muted small"></div>
      <button class="primary full" id="go" disabled>Upload & build 3D model</button>
      <div id="up" hidden><div class="bar"><div id="upbar" style="width:0%"></div></div><p id="uptext" class="small muted"></p></div>
    </div>`;
  attachDictation(document.getElementById("mic"), document.getElementById("prompt"));
  const $files = document.getElementById("files");
  const setType = (t) => {
    st.type = t;
    document.querySelectorAll("#choice button").forEach((b) => b.classList.toggle("sel", b.dataset.type === t));
    $files.accept = t === "handheld" ? ".zip,application/zip" : t === "video" ? "video/*" : "image/jpeg,image/*";
    $files.multiple = t === "photos";
    document.getElementById("pick").textContent = t === "handheld" ? "Choose RGB-D recording ZIP" : t === "video" ? "Choose or record a video" : "Choose photos";
    $files.value = ""; updateSel();
  };
  const updateSel = () => {
    const fs = [...$files.files];
    const total = fs.reduce((a, f) => a + f.size, 0);
    document.getElementById("sel").textContent = fs.length ? `${fs.length} file(s), ${fmtBytes(total)}` : "";
    const enough = st.type !== "photos" ? fs.length === 1 : fs.length >= 10;
    document.getElementById("go").disabled = !enough;
    if (st.type === "photos" && fs.length && fs.length < 10) document.getElementById("sel").textContent += " (need at least 10, ideally 60+)";
  };
  document.querySelectorAll("#choice button").forEach((b) => b.onclick = () => setType(b.dataset.type));
  document.getElementById("pick").onclick = () => $files.click();
  $files.onchange = updateSel;
  setType(st.type);
  document.getElementById("go").onclick = async () => {
    const files = [...$files.files];
    const opts = { name: document.getElementById("name").value.trim() || "Scan", prompt: document.getElementById("prompt").value.trim(),
      type: st.type, quality: document.getElementById("max").checked ? "max" : "high", confirm: document.getElementById("confirm").checked };
    document.getElementById("go").disabled = true; document.getElementById("pick").disabled = true;
    document.getElementById("up").hidden = false;
    // Re-read the saved upload each time so a retry continues the scan created by the first attempt.
    try { await uploadAll(files, opts, JSON.parse(localStorage.getItem("sf_pending") || "null")); }
    catch (e) { document.getElementById("uptext").innerHTML = `<span class="err">${esc(e.message)}</span> — tap Upload again to continue.`;
      document.getElementById("go").disabled = false; document.getElementById("pick").disabled = false; }
  };
}

async function fingerprint(file) {
  const head = await file.slice(0, 1 << 20).arrayBuffer();
  const tail = await file.slice(Math.max(0, file.size - (1 << 20))).arrayBuffer();
  // Content only: iOS hands out fresh temp copies (new names/dates) when photos are re-picked.
  const meta = new TextEncoder().encode(`|${file.size}`);
  const all = new Uint8Array(head.byteLength + tail.byteLength + meta.byteLength);
  all.set(new Uint8Array(head), 0); all.set(new Uint8Array(tail), head.byteLength); all.set(meta, head.byteLength + tail.byteLength);
  return sha256(all.buffer);
}

async function uploadAll(files, opts, pending) {
  const $bar = document.getElementById("upbar"), $text = document.getElementById("uptext");
  let jobId = pending?.jobId;
  if (jobId) {
    try {
      const j = await api(`/api/jobs/${jobId}`);
      if (j.status !== "uploading") {
        // Already started (e.g. the /start reply was lost): go there instead of uploading again.
        localStorage.removeItem("sf_pending");
        location.hash = `#/job/${jobId}`;
        return;
      }
    } catch (e) {
      if (e.status !== 404) throw e;   // only a scan that no longer exists gets replaced
      jobId = null;
    }
  }
  if (!jobId) {
    const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({ name: opts.name, input_type: opts.type,
      prompt: opts.prompt, quality: opts.quality, auto_confirm: !opts.confirm }) });
    jobId = job.id;
  }
  localStorage.setItem("sf_pending", JSON.stringify({ jobId, name: opts.name, prompt: opts.prompt, type: opts.type,
    files: files.map((f) => ({ name: f.name, size: f.size })) }));
  const total = files.reduce((a, f) => a + f.size, 0);
  const sent = new Map();
  const report = () => {
    const done = [...sent.values()].reduce((a, b) => a + b, 0);
    $bar.style.width = (100 * done / total).toFixed(1) + "%";
    $text.textContent = `Uploading ${fmtBytes(done)} of ${fmtBytes(total)}. Keep this page open.`;
  };
  $text.textContent = "Preparing files…";
  let next = 0, failed = null;
  const workerFn = async () => {
    while (next < files.length && !failed) {
      const f = files[next++];
      try { await uploadFile(jobId, f, (n) => { sent.set(f, n); report(); }); }
      catch (e) { failed = failed || e; }
    }
  };
  // at most 2 chunks in flight; wait for BOTH workers to stop before allowing a retry
  await Promise.allSettled([workerFn(), workerFn()]);
  if (failed) throw failed;
  $text.textContent = "Upload complete. Starting…";
  await api(`/api/jobs/${jobId}/start`, { method: "POST" });
  localStorage.removeItem("sf_pending");
  location.hash = `#/job/${jobId}`;
}

async function uploadFile(jobId, file, onProgress) {
  const fp = await fingerprint(file);
  let reg = await api(`/api/jobs/${jobId}/files`, { method: "POST", body: JSON.stringify({ name: file.name, size: file.size, fingerprint: fp }) });
  let offset = reg.received;
  onProgress(offset);
  if (reg.complete) { onProgress(file.size); return; }
  while (offset < file.size) {
    const buf = await file.slice(offset, Math.min(file.size, offset + CHUNK)).arrayBuffer();
    const hash = await sha256(buf);
    for (let attempt = 0; ; attempt++) {
      try {
        const r = await api(`/api/jobs/${jobId}/files/${reg.file_id}?offset=${offset}`,
          { method: "PUT", body: buf, headers: { "Content-Type": "application/octet-stream", "X-Chunk-SHA256": hash } });
        offset = r.received; break;
      } catch (e) {
        if (e.status === 409) { reg = await api(`/api/jobs/${jobId}/files`, { method: "POST", body: JSON.stringify({ name: file.name, size: file.size, fingerprint: fp }) }); offset = reg.received; break; }
        if (attempt >= 6) throw new Error("Upload keeps failing. Check the connection to your PC");
        await sleep(1000 * 2 ** attempt);
      }
    }
    onProgress(offset);
  }
  await api(`/api/jobs/${jobId}/files/${reg.file_id}/complete`, { method: "POST" });
  onProgress(file.size);
}

// ------------------------------------------------------------------ job page
const reviewPoints = {};
let modelShownFor = null;

// Sensor Lab recording (handheld Phase 0): stored + verified only, analysed on the PC.
function labCard(job) {
  // Every value is escaped: the recording's metadata comes from an uploaded file.
  const r = job.lab, t = r.timing || {}, tags = r.tags || {};
  const n = (v, d = 1) => (v == null || !Number.isFinite(Number(v)) ? "–" : Number(v).toFixed(d));
  const shapes = (r.depth_shapes || []).map((s) => `${n(s[1], 0)}×${n(s[0], 0)}`).join(", ");
  return `<div class="card stack">
    <p><b>Sensor Lab recording</b> · ${esc(r.mode)} · ${esc(tags.target)}${tags.distance_cm != null ? ` · ${n(tags.distance_cm, 0)} cm` : ""}${tags.angle_deg != null ? ` · ${n(tags.angle_deg, 0)}°` : ""}</p>
    <p class="small">${n(r.frames, 0)} frames (${n(r.rgb_frames, 0)} colour, ${n(r.depth_frames, 0)} depth) · ${n(r.duration_s)} s ·
      colour ${n(t.rgb_fps, 0)} fps · depth ${n(t.depth_fps, 0)} fps · depth ${esc(shapes)} ·
      colour–depth offset ${n(t.rgb_depth_offset_median_ms)} ms (max ${n(t.rgb_depth_offset_max_ms)}) · motion ${n(r.motion_hz, 0)} Hz</p>
    <p class="small ${r.ok ? "" : "err"}">${r.ok ? "Recording checked: consistent." : "Recording has errors (see warnings)."}</p>
    <p class="small muted">Analyse on the PC (server folder, ScanForge venv): <code>python -m scanforge_server.handheld.e0 %USERPROFILE%\ScanForgeServer\data\jobs\${esc(job.id)}</code></p>
  </div>`;
}

async function renderJob(id) {
  stopPolling();
  let job;
  try { job = await api(`/api/jobs/${id}`); } catch (e) { $view.innerHTML = `<p class="err">${esc(e.message)}</p><a href="#/">Back</a>`; return; }
  if (job.status === "done" && modelShownFor === id && document.getElementById("mv")) return;  // keep the viewer
  modelShownFor = null;
  const stageIdx = job.stages.findIndex((s) => s.name === job.stage);
  const doneUntil = job.status === "done" ? job.stages.length : stageIdx;
  $view.innerHTML = `
    <div class="row"><a href="#/">‹ Scans</a><span class="grow"></span><span class="pill ${job.status}">${esc(job.status)}</span></div>
    <h1>${esc(job.name)}</h1>
    ${job.input_type === "handheld" ? document.getElementById("handheld-heading").innerHTML : ""}
    ${job.input_type === "handheld" ? `<a class="btn full" href="/pipeline.html?run=${encodeURIComponent(job.id)}">Inspect frames, segmentation & 3D progress ↗</a>` : ""}
    ${job.prompt ? `<p class="muted">Target: “${esc(job.prompt)}”</p>` : ""}
    <div id="main"></div>
    ${job.lab ? labCard(job) : ""}
    ${(job.status !== "done" && job.status !== "stored") || job.input_type === "handheld" ? `<div class="card"><div class="bar"><div style="width:${Math.round(job.progress * 100)}%"></div></div>
      <p class="small">${esc(job.stage_text || "")}${job.queue_busy ? " (waiting for another scan to finish)" : ""}</p>
      <ul class="stages">${job.stages.map((s, i) => `<li class="${i < doneUntil ? "done" : i === stageIdx ? "now" : "todo"}">${esc(s.label)}</li>`).join("")}</ul></div>` : ""}
    ${(job.warnings || []).map((w) => `<p class="warn">⚠︎ ${esc(w)}</p>`).join("")}
    ${job.error ? `<div class="card stack"><p class="err">${esc(job.error)}</p>
      ${job.input_type !== "handheld" && job.keyframes?.keyframes?.length && ["allmasks", "dense", "mesh"].includes(job.stage)
        ? `<button class="primary" id="reopen">Fix the object outline (tap it)</button><button id="retry">Try again unchanged</button>`
        : `<button class="primary" id="retry">Try again</button>`}</div>` : ""}
    ${job.input_type === "handheld" && job.handheld?.mask_revision && ["failed", "cancelled"].includes(job.status)
      ? `<button id="hhReopen">Review the object outline</button>` : ""}
    ${job.mask_thumbs?.length ? `<h2>Object outline in each photo</h2><div class="thumbs">${job.mask_thumbs.map((t) => `<img loading="lazy" src="/api/jobs/${id}/thumbs/${t}">`).join("")}</div>` : ""}
    <div class="row" style="margin-top:18px">
      ${["running", "queued"].includes(job.status) ? `<button id="cancel">Cancel</button>` : ""}
      <button class="danger" id="del">Delete</button>
      <span class="grow"></span><button id="logBtn">Log</button></div>
    <pre class="log" id="log" hidden></pre>`;
  const main = document.getElementById("main");
  if (job.status === "review") (job.input_type === "handheld" ? renderHandheldReview : renderReview)(main, job);
  if (job.status === "done") (job.input_type === "handheld" ? renderHandheldResult : renderResult)(main, job);
  const on = (idSel, fn) => { const el = document.getElementById(idSel); if (el) el.onclick = fn; };
  on("retry", async () => { await api(`/api/jobs/${id}/retry`, { method: "POST" }); renderJob(id); });
  on("reopen", async () => { await api(`/api/jobs/${id}/review`, { method: "POST", body: JSON.stringify({ action: "reopen" }) }); renderJob(id); });
  on("hhReopen", () => handheldEdit(job, "review", { action: "reopen" }));
  on("cancel", async () => { await api(`/api/jobs/${id}/cancel`, { method: "POST" }); renderJob(id); });
  on("del", async () => { if (confirm("Delete this scan?")) { await api(`/api/jobs/${id}`, { method: "DELETE" }); location.hash = "#/"; } });
  on("logBtn", async () => { const el = document.getElementById("log"); el.hidden = !el.hidden; if (!el.hidden) el.textContent = await api(`/api/jobs/${id}/log`); });
  if (["running", "queued"].includes(job.status)) pollTimer = setTimeout(() => renderJob(id), 2500);
}

// ------------------------------------------------------------------ handheld
// Pixel coordinates use integer pixel centres. native_norm is (x + .5) / W,
// (y + .5) / H in the original landscape image, before upright display rotation.
function displayPixelToNativeNorm(x, y, width, height, rotateCW) {
  switch (rotateCW) {
    case 90: return [(y + 0.5) / width, 1 - (x + 0.5) / height];
    case 180: return [1 - (x + 0.5) / width, 1 - (y + 0.5) / height];
    case 270: return [1 - (y + 0.5) / width, (x + 0.5) / height];
    default: return [(x + 0.5) / width, (y + 0.5) / height];
  }
}

function nativeNormToDisplayNorm(u, v, rotateCW) {
  switch (rotateCW) {
    case 90: return [1 - v, u];
    case 180: return [1 - u, 1 - v];
    case 270: return [v, 1 - u];
    default: return [u, v];
  }
}

function reviewPointerToNativeNorm(clientX, clientY, rect, width, height, rotateCW) {
  if (!(rect.width > 0 && rect.height > 0 && width > 0 && height > 0)) return null;
  const u = (clientX - rect.left) / rect.width, v = (clientY - rect.top) / rect.height;
  if (u < 0 || u > 1 || v < 0 || v > 1) return null;
  const dw = rotateCW % 180 ? height : width, dh = rotateCW % 180 ? width : height;
  // A pointer fraction already measures from the pixel's left edge. Subtract
  // .5 before the centre conversion, avoiding an extra half-pixel shift.
  return displayPixelToNativeNorm(u * dw - 0.5, v * dh - 0.5, width, height, rotateCW);
}

const handheldEdits = new Set();
async function handheldEdit(job, endpoint, body) {
  if (handheldEdits.has(job.id)) return;
  const expected_revision = endpoint === "review" ? job.handheld?.mask_revision :
    endpoint === "component" && job.handheld?.selection_required ? job.handheld.selection_required.revision : job.handheld?.result_revision;
  const error = document.getElementById("hhError");
  if (!expected_revision) {
    if (error) error.textContent = "No editable revision yet. Reload the scan when processing finishes.";
    return;
  }
  handheldEdits.add(job.id);
  try {
    await api(`/api/jobs/${job.id}/${endpoint}`, { method: "POST", body: JSON.stringify({ ...body, expected_revision }) });
    modelShownFor = null;
    await renderJob(job.id);
  } catch (e) {
    if (e.status === 409) {
      alert(`${e.message}. Reloading the current scan; please review it before editing again.`);
      modelShownFor = null;
      await renderJob(job.id);
    } else if (error) error.textContent = e.message;
  } finally { handheldEdits.delete(job.id); }
}

function renderHandheldReview(main, job) {
  const hh = job.handheld || {}, gate = hh.review_gate || job.stage || "review";
  if (gate === "component" && hh.selection_required) {
    const pending = hh.selection_required;
    main.innerHTML = `<div class="card stack hh-review"><h2>Choose a reconstruction component</h2>
      <p>${esc(pending.reason)}</p><label class="field" for="hhComponent">Registered component</label>
      <div class="row hh-wrap"><select id="hhComponent">${pending.components.map((c) =>
        `<option value="${esc(c.id)}">Component ${esc(c.id)} · ${esc(c.frames)} frames</option>`).join("")}</select>
        <button id="hhChooseComponent">Use component</button></div>
      <p class="small muted">These parts could not be safely joined. Choose one to reconstruct.</p>
      <p id="hhError" class="err small" role="alert"></p></div>`;
    document.getElementById("hhChooseComponent").onclick = () => handheldEdit(job, "component", {
      component: Number(document.getElementById("hhComponent").value) });
    return;
  }
  const frames = (hh.review || []).filter((f) => Number.isInteger(f.id ?? f.frame));
  const points = JSON.parse(JSON.stringify(hh.clicks || {}));
  const changed = new Set();
  const loaded = new Set();
  let mode = "object", seed = null;
  const flags = Array.isArray(hh.geomcheck?.frames) ? hh.geomcheck.frames : [];
  const flagsById = new Map(flags.map((f) => [f.id ?? f.frame_id, f]));
  const candidates = [...new Set(frames.map((f) => f.tracklet_id).filter((id) => id != null))];
  main.innerHTML = `<div class="card stack hh-review">
    <b>${gate === "review2" ? "Review changes from the geometry check" : "Is the outline following the right object?"}</b>
    <p class="small muted">Tap the object, a hand or other occluder, or the background to correct the outline. Corrections reprocess the recording.</p>
    <p class="small muted">Mask revision: ${esc(hh.mask_revision || "not available")}</p>
    ${gate === "review2" ? `<details class="hh-flags" open><summary>Geometry check: ${esc(hh.geomcheck?.status || "review requested")}</summary>
      ${hh.geomcheck?.reason ? `<p>${esc(hh.geomcheck.reason)}</p>` : ""}
      ${flags.length ? `<ul>${flags.map((f) => `<li>Frame ${esc(f.id ?? f.frame_id)}: ${esc(geomcheckFrameText(f))}</li>`).join("")}</ul>` : `<p class="small">No per-frame flags were supplied.</p>`}</details>` : ""}
    <div class="row hh-wrap"><div class="seg hh-wrap" aria-label="Click label">
      <button class="sel" data-hh-mode="object" aria-pressed="true">＋ Object</button>
      <button data-hh-mode="occluder" aria-pressed="false">Hand / occluder</button>
      <button data-hh-mode="background" aria-pressed="false">Background</button>
      <button data-hh-mode="seed" aria-pressed="false">New seed</button></div>
      <button id="hhClear">Clear taps</button></div>
    <p id="hhTapStatus" class="small" role="status">Select a label, then tap a frame.</p>
    <div class="kfgrid">${frames.map((f, i) => `<div class="hh-frame">
      <div class="kf hh-image" data-hh-frame="${i}" role="img" aria-label="Tap to label frame ${esc(f.id ?? f.frame)}">
        <img src="/api/jobs/${job.id}/review/${encodeURIComponent(f.name || f.image?.split("/").pop())}?r=${encodeURIComponent(hh.mask_revision || job.updated)}"
          alt="Frame ${esc(f.id ?? f.frame)}, ${esc(f.kind || "review")}" draggable="false">
      </div><p class="small">Frame ${esc(f.id ?? f.frame)} · ${esc(f.kind || "review")}
        ${f.tracklet_id != null ? ` · Tracklet ${esc(f.tracklet_id)}` : ""}
        ${f.identity_status ? ` · ${esc(f.identity_status)}` : ""}
        ${gate === "review2" && flagsById.has(f.id ?? f.frame) ? `<span class="warn"> · Geometry flag</span>` : ""}</p>
    </div>`).join("")}</div>
    ${frames.length ? "" : `<p class="warn">Review images are not available yet. Reload when processing finishes.</p>`}
    <button id="hhConfirm" class="primary full" ${!hh.mask_revision || !frames.length ? "disabled" : ""}>Approve this mask revision</button>
    <button id="hhPoints" class="full" disabled>Use my taps</button>
    <button id="hhSeed" class="full" disabled>Use new seed</button>
    <details><summary>Reject a candidate or exclude frames</summary><div class="stack">
      <label class="field" for="hhTracklet">Candidate tracklet ID (shown under the frame)</label>
      <input id="hhTracklet" type="text" list="hhCandidates" placeholder="Tracklet ID">
      <datalist id="hhCandidates">${candidates.map((id) => `<option value="${esc(id)}"></option>`).join("")}</datalist>
      <button id="hhReject">Reject candidate</button>
      <div class="row"><div><label class="field" for="hhFrom">From frame</label><input id="hhFrom" type="number" min="0" step="1"></div>
        <div><label class="field" for="hhTo">Through frame</label><input id="hhTo" type="number" min="0" step="1"></div></div>
      <button id="hhExclude">Exclude interval</button></div></details>
    <p id="hhError" class="err small" role="alert"></p>
  </div>`;
  const status = document.getElementById("hhTapStatus");
  const drawDots = () => {
    main.querySelectorAll("[data-hh-frame]").forEach((el) => {
      const f = frames[Number(el.dataset.hhFrame)], id = f.id ?? f.frame;
      el.querySelectorAll(".dot").forEach((d) => d.remove());
      const dots = [...(points[id] || []), ...(seed?.frame_id === id ? [[seed.nx, seed.ny, "seed"]] : [])];
      dots.forEach(([u, v, label]) => {
        const [x, y] = nativeNormToDisplayNorm(u, v, f.rotate_cw || 0);
        const dot = document.createElement("span"); dot.className = `dot hh-${label}`;
        dot.style.left = `${x * 100}%`; dot.style.top = `${y * 100}%`; el.appendChild(dot);
      });
    });
    document.getElementById("hhPoints").disabled = !changed.size || !hh.mask_revision;
    document.getElementById("hhSeed").disabled = !seed || !hh.mask_revision;
    // Pending edits must be applied, or cleared, before approving what was shown.
    document.getElementById("hhConfirm").disabled = !!changed.size || !!seed || !hh.mask_revision || !frames.length || loaded.size !== frames.length;
  };
  main.querySelectorAll("[data-hh-mode]").forEach((button) => {
    button.onclick = () => {
      mode = button.dataset.hhMode;
      main.querySelectorAll("[data-hh-mode]").forEach((b) => {
        b.classList.toggle("sel", b === button); b.setAttribute("aria-pressed", String(b === button));
      });
      status.textContent = mode === "seed" ? "Tap the target in one frame, then choose Use new seed." : `Tap to label ${mode}.`;
    };
  });
  main.querySelectorAll("[data-hh-frame]").forEach((el) => {
    const f = frames[Number(el.dataset.hhFrame)], img = el.querySelector("img");
    const rotation = [0, 90, 180, 270].includes(f.rotate_cw) ? f.rotate_cw : 0;
    const layout = () => {
      const w = img.naturalWidth, h = img.naturalHeight;
      if (!w || !h) return;
      const sideways = rotation % 180 !== 0;
      el.style.aspectRatio = sideways ? `${h} / ${w}` : `${w} / ${h}`;
      img.style.width = `${sideways ? w / h * 100 : 100}%`;
      img.style.height = `${sideways ? h / w * 100 : 100}%`;
      img.style.transform = `translate(-50%, -50%) rotate(${rotation}deg)`;
      el.classList.add("loaded");
      loaded.add(f.id ?? f.frame); drawDots();
    };
    img.onload = layout;
    img.onerror = () => { loaded.delete(f.id ?? f.frame); drawDots(); status.textContent = `Frame ${f.id ?? f.frame} could not load. Reload before approving.`; };
    if (img.complete) layout();
    el.onclick = (e) => {
      const p = reviewPointerToNativeNorm(e.clientX, e.clientY, el.getBoundingClientRect(), img.naturalWidth, img.naturalHeight, rotation);
      if (!p) return;
      const id = f.id ?? f.frame;
      if (mode === "seed") seed = { frame_id: id, nx: p[0], ny: p[1], space: "native_norm" };
      else { (points[id] = points[id] || []).push([...p, mode]); changed.add(String(id)); }
      status.textContent = `${mode === "seed" ? "New seed" : mode} on frame ${id}. Apply your change below.`;
      drawDots();
    };
  });
  document.getElementById("hhClear").onclick = () => {
    for (const id of Object.keys(points)) { if (points[id].length) changed.add(id); points[id] = []; }
    seed = null; drawDots(); status.textContent = "Taps cleared. Use my taps to remove saved corrections too.";
  };
  const review = (body) => handheldEdit(job, "review", { gate, ...body });
  document.getElementById("hhConfirm").onclick = () => review({ action: "confirm" });
  document.getElementById("hhPoints").onclick = () => review({ action: "points", space: "native_norm", points: Object.fromEntries([...changed].map((id) => [id, points[id]])) });
  document.getElementById("hhSeed").onclick = () => { if (seed) review({ action: "seed", ...seed }); };
  document.getElementById("hhReject").onclick = () => {
    const raw = document.getElementById("hhTracklet").value.trim();
    if (!raw) { document.getElementById("hhError").textContent = "Enter the candidate's tracklet ID."; return; }
    const tracklet_id = candidates.find((id) => String(id) === raw) ?? (/^\d+$/.test(raw) ? Number(raw) : raw);
    review({ action: "reject_candidate", tracklet_id });
  };
  document.getElementById("hhExclude").onclick = () => {
    const first = document.getElementById("hhFrom").value, last = document.getElementById("hhTo").value;
    const from_id = Number(first), to_id = Number(last);
    if (!first || !last || !Number.isInteger(from_id) || !Number.isInteger(to_id) || from_id < 0 || from_id > to_id) {
      document.getElementById("hhError").textContent = "Enter an ordered interval of recording frame IDs."; return;
    }
    review({ action: "exclude", from_id, to_id });
  };
  drawDots();
}

function geomcheckFrameText(frame) {
  const changed = frame.changed_fraction ?? frame.change_fraction;
  const parts = [];
  if (Number.isFinite(changed)) parts.push(`Outline changed by ${(changed * 100).toFixed(1)}%`);
  if (frame.reason) parts.push(String(frame.reason));
  if (Array.isArray(frame.flags)) parts.push(...frame.flags.map((flag) => String(flag).replaceAll("_", " ")));
  if (frame.large_change) parts.push("Large change — check the object outline");
  return parts.join(" · ") || "Check this frame against the object outline";
}

function handheldScaleText(scale = {}) {
  if (scale.scale_status !== "metric") return "Unscaled — sizes unknown";
  if (scale.scale_source === "manual" || scale.validation_status === "manual_single_length") return "Manual scale from one length — not validated across the surface";
  if (scale.validation_status === "calibrated") return "Metric (calibrated)";
  return "Metric — surface accuracy not validated";
}

function renderHandheldResult(main, job) {
  const rep = job.report || {}, hh = job.handheld || {}, scale = rep.scale || hh.scale || {};
  const metric = scale.scale_status === "metric", base = `/api/jobs/${job.id}/output`;
  const counts = rep.evidence?.counts || hh.evidence || {};
  const components = rep.components || hh.components || [];
  const files = hh.files || rep.files || [];
  const evidenceAvailable = files.includes("model_evidence.glb");
  const dimensions = rep.dimensions;
  modelShownFor = job.id;
  main.innerHTML = `<model-viewer id="mv" src="${base}/model.glb?t=${job.updated}" camera-controls touch-action="pan-y" shadow-intensity="1"
    exposure="1.05" ${metric ? 'ar ar-modes="webxr scene-viewer quick-look" ar-scale="fixed"' : ""} auto-rotate interaction-prompt="none"
    alt="3D model of ${esc(job.name)}"></model-viewer>
    <div class="card stack hh-result">
      <span class="pill hh-scale ${metric ? "done" : "review"}">${esc(handheldScaleText(scale))}</span>
      ${scale.validation_status === "consistency_only" ? `<p class="small muted">Depth consistency checked; accuracy has not been calibrated.</p>` : ""}
      ${scale.note ? `<p class="small muted">${esc(scale.note)}</p>` : ""}
      ${metric && dimensions ? `<p><b>${(dimensions.length_mm != null ? [dimensions.length_mm, dimensions.width_mm, dimensions.height_mm] : [dimensions.width_mm, dimensions.depth_mm, dimensions.height_mm]).map((v) => Number.isFinite(v) ? v.toFixed(1) : "?").join(" × ")} mm</b></p>` : ""}
      <div class="seg" aria-label="Surface display"><button id="hhNormal" class="sel" aria-pressed="true">Normal</button>
        <button id="hhEvidence" aria-pressed="false" ${evidenceAvailable ? "" : "disabled"}>Evidence colours</button></div>
      ${evidenceAvailable ? "" : `<p class="small muted">Evidence-coloured model is not available yet.</p>`}
      <div class="hh-legend small" aria-label="Face evidence counts">
        ${[["observed", "Observed"], ["weak", "Weak"], ["inferred", "Inferred"]].map(([key, label]) => `<span><i class="hh-${key}"></i>${label}: ${Number.isFinite(counts[key]) ? counts[key].toLocaleString() : "unknown"}</span>`).join("")}</div>
      <p class="small muted">Observed: supported by several views. Weak: limited support. Inferred: no support or filled by an algorithm. Support is evidence, not a claim of measurement accuracy.</p>
      <p>Missing surfaces: covered by fingers or never shown</p>
      ${components.length > 1 ? `<label class="field" for="hhComponent">Registered component</label><div class="row hh-wrap">
        <select id="hhComponent">${components.map((c) => `<option value="${esc(c.id)}" ${c.id === hh.component ? "selected" : ""}>Component ${esc(c.id)}${c.frames != null ? ` · ${esc(c.frames)} frames` : ""}</option>`).join("")}</select>
        <button id="hhChooseComponent">Use component</button></div><p class="small muted">These parts could not be safely joined. Choose one to reconstruct.</p>` : ""}
      <button id="measure">📏 Measure / set scale</button>
      <div id="measureBox" hidden class="stack"><span class="small muted" id="mText">Tap two points on the model.</span>
        <div class="row" id="realRow" hidden><input id="realMm" type="number" min="0" inputmode="decimal" placeholder="Real length in mm" aria-label="Real length in millimetres">
          <button class="primary" id="applyScale">Apply</button></div></div>
      <details><summary>Correct which way is up</summary><p class="small muted">Choose the direction in the displayed model that should point upward.</p>
        <div class="row hh-wrap"><select id="hhUp" aria-label="Up direction">
          <option value="0,1,0">+Y (up)</option><option value="0,-1,0">−Y (down)</option>
          <option value="1,0,0">+X (right)</option><option value="-1,0,0">−X (left)</option>
          <option value="0,0,1">+Z (front)</option><option value="0,0,-1">−Z (back)</option></select><button id="hhOrient">Set up direction</button></div></details>
      <button id="hhReviewAgain">Review object outline</button>
      <p id="hhError" class="err small" role="alert"></p>
    </div><h2>Download</h2><div class="downloads">
      ${[["model.glb", "GLB (textured)"], ["model_evidence.glb", "GLB (evidence)"], ["model_obj.zip", "OBJ + texture"],
        ["model.stl", metric ? "STL (mm)" : "STL (unscaled)"], ["model.ply", "PLY + evidence"], ["report.json", "Report"], ["evidence.json", "Evidence sidecar"]]
        .filter(([file]) => files.includes(file)).map(([file, label]) => `<a class="btn" href="${base}/${file}?download=1">${label}</a>`).join("")}</div>`;
  const show = (evidence) => {
    document.getElementById("mv").src = `${base}/${evidence ? "model_evidence.glb" : "model.glb"}?t=${job.updated}`;
    for (const [id, selected] of [["hhNormal", !evidence], ["hhEvidence", evidence]]) {
      const button = document.getElementById(id); button.classList.toggle("sel", selected); button.setAttribute("aria-pressed", String(selected));
    }
  };
  document.getElementById("hhNormal").onclick = () => show(false);
  document.getElementById("hhEvidence").onclick = () => { if (evidenceAvailable) show(true); };
  if (components.length > 1) document.getElementById("hhChooseComponent").onclick = () => handheldEdit(job, "component", { component: Number(document.getElementById("hhComponent").value) });
  document.getElementById("hhOrient").onclick = () => handheldEdit(job, "orient", { up: document.getElementById("hhUp").value.split(",").map(Number) });
  document.getElementById("hhReviewAgain").onclick = () => handheldEdit(job, "review", { action: "reopen" });
  setupMeasure(job, { ...rep, scaled: metric });
}

function renderReview(main, job) {
  const kf = job.keyframes || { keyframes: [] };
  const notFound = kf.status === "not_found";
  reviewPoints[job.id] = reviewPoints[job.id] || {};
  const pts = reviewPoints[job.id];
  let mode = 1;
  main.innerHTML = `
    <div class="card stack">
      <b>${notFound ? `Couldn't find “${esc(kf.prompt || "the object")}”` : "Is the green area exactly the object you want?"}</b>
      <span class="muted small">${notFound ? "Describe it differently, or tap the object in two or more photos." :
        "If something is wrong, tap the object (and use “Not this” to tap things to exclude), then press “Use my taps”."}</span>
      <div class="row"><div class="seg"><button class="sel" id="mPos">＋ Object</button><button id="mNeg">− Not this</button></div>
        <span class="grow"></span><button id="clear">Clear taps</button></div>
      <div class="kfgrid">${kf.keyframes.map((k, i) => `<div class="kf" data-name="${esc(k.name)}"><img src="/api/jobs/${job.id}/review/${k.review}?t=${job.updated}" alt="view ${i + 1}"></div>`).join("")}</div>
      ${notFound ? "" : `<button class="primary full" id="ok">Yes, build the model</button>`}
      <button class="full" id="useTaps" disabled>Use my taps</button>
      <div class="row"><input id="newPrompt" type="text" placeholder="Describe the object differently" value="${esc(job.prompt || "")}">
        <button class="mic" id="mic2">🎤</button><button id="rePrompt">Search</button></div>
    </div>`;
  attachDictation(document.getElementById("mic2"), document.getElementById("newPrompt"));
  const drawDots = () => {
    document.querySelectorAll(".kf").forEach((el) => {
      el.querySelectorAll(".dot").forEach((d) => d.remove());
      (pts[el.dataset.name] || []).forEach(([x, y, l]) => {
        const d = document.createElement("span"); d.className = "dot " + (l ? "pos" : "neg");
        d.style.left = x * 100 + "%"; d.style.top = y * 100 + "%"; el.appendChild(d);
      });
    });
    document.getElementById("useTaps").disabled = !Object.values(pts).some((a) => a.some((p) => p[2] === 1));
  };
  document.querySelectorAll(".kf").forEach((el) => el.addEventListener("click", (e) => {
    // normalise against the displayed IMAGE (not the grid cell) so mixed portrait/landscape views map exactly
    const r = el.querySelector("img").getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width, ny = (e.clientY - r.top) / r.height;
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return;
    (pts[el.dataset.name] = pts[el.dataset.name] || []).push([nx, ny, mode]);
    drawDots();
  }));
  document.getElementById("mPos").onclick = () => { mode = 1; document.getElementById("mPos").classList.add("sel"); document.getElementById("mNeg").classList.remove("sel"); };
  document.getElementById("mNeg").onclick = () => { mode = 0; document.getElementById("mNeg").classList.add("sel"); document.getElementById("mPos").classList.remove("sel"); };
  document.getElementById("clear").onclick = () => { for (const k in pts) delete pts[k]; drawDots(); };
  const ok = document.getElementById("ok");
  if (ok) ok.onclick = async () => { await api(`/api/jobs/${job.id}/review`, { method: "POST", body: JSON.stringify({ action: "confirm" }) }); renderJob(job.id); };
  document.getElementById("useTaps").onclick = async () => {
    const withPos = Object.fromEntries(Object.entries(pts).filter(([, a]) => a.some((p) => p[2] === 1)));
    await api(`/api/jobs/${job.id}/review`, { method: "POST", body: JSON.stringify({ action: "points", points: withPos }) });
    delete reviewPoints[job.id]; renderJob(job.id);
  };
  document.getElementById("rePrompt").onclick = async () => {
    await api(`/api/jobs/${job.id}/review`, { method: "POST", body: JSON.stringify({ action: "prompt", prompt: document.getElementById("newPrompt").value.trim() }) });
    delete reviewPoints[job.id]; renderJob(job.id);
  };
  drawDots();
}

function renderResult(main, job) {
  const rep = job.report || {};
  const d = rep.dimensions;
  const base = `/api/jobs/${job.id}/output`;
  const scaleText = rep.scaled
    ? `Scale from ${esc({ aruco: "the scale sheet", arkit: "the iPhone's motion tracking", manual: "your measurement" }[rep.scale?.method] || rep.scale?.method)}${rep.scale?.rel_uncertainty ? ` (±${Math.max(0.1, rep.scale.rel_uncertainty * 100).toFixed(1)}% est.)` : ""}`
    : "Not to scale yet. Measure one known length below";
  modelShownFor = job.id;
  main.innerHTML = `
    <model-viewer id="mv" src="${base}/model_web.glb?t=${job.updated}" camera-controls touch-action="pan-y" shadow-intensity="1"
      exposure="1.05" ar ar-modes="webxr scene-viewer quick-look" ar-scale="fixed" auto-rotate interaction-prompt="none"
      alt="3D model of ${esc(job.name)}"></model-viewer>
    <div class="card stack">
      ${d ? (d.length_mm != null
        ? `<div><b>${d.length_mm.toFixed(1)} × ${d.width_mm.toFixed(1)} × ${d.height_mm.toFixed(1)} mm</b>
           <span class="muted small">(length × width × height)</span></div>
           ${d.above_base && (Math.abs(d.length_mm - d.above_base.length_mm) > Math.max(1.5, 0.02 * d.length_mm) || Math.abs(d.width_mm - d.above_base.width_mm) > Math.max(1.5, 0.02 * d.width_mm))
             ? `<div class="muted small">Footprint without the lowest ${d.above_base.cutoff_mm.toFixed(1)} mm:
                ${d.above_base.length_mm.toFixed(1)} × ${d.above_base.width_mm.toFixed(1)} mm (a thin rim of table may be included above)</div>` : ""}`
        : `<div><b>${(d.width_mm ?? 0).toFixed(1)} × ${(d.depth_mm ?? 0).toFixed(1)} × ${(d.height_mm ?? 0).toFixed(1)} mm</b>
           <span class="muted small">(box: width × depth × height)</span></div>`) : ""}
      <span class="muted small">${scaleText}. Check one dimension with a ruler before relying on it.</span>
      <button id="measure">📏 Measure / set scale</button>
      <div id="measureBox" hidden class="stack">
        <span class="small muted" id="mText">Tap two points on the model.</span>
        <div class="row" id="realRow" hidden><input id="realMm" type="number" inputmode="decimal" placeholder="Real length in mm">
          <button class="primary" id="applyScale">Apply</button></div>
      </div>
    </div>
    <h2>Download</h2>
    <div class="downloads">
      <a class="btn" href="${base}/model.glb?download=1">GLB (textured)</a>
      <a class="btn" href="${base}/model_obj.zip?download=1">OBJ + texture</a>
      <a class="btn" href="${base}/model.stl?download=1">STL ${rep.scaled ? "(mm)" : ""}</a>
      <a class="btn" href="${base}/model.ply?download=1">PLY</a>
    </div>
    <p class="muted small">${rep.faces ? `${rep.faces.toLocaleString()} triangles` : ""}${rep.sfm ? ` · ${rep.sfm.images_registered}/${rep.sfm.images_total} photos used` : ""}${rep.mesh_note ? ` · ${esc(rep.mesh_note)}` : ""}</p>`;
  setupMeasure(job, rep);
}

function setupMeasure(job, rep) {
  const mv = document.getElementById("mv");
  let active = false, points = [];
  document.getElementById("measure").onclick = () => {
    active = !active; points = [];
    mv.querySelectorAll(".hotspot").forEach((h) => h.remove());
    document.getElementById("measureBox").hidden = !active;
    document.getElementById("realRow").hidden = true;
    document.getElementById("mText").textContent = "Tap two points on the model.";
    mv.autoRotate = !active;
  };
  mv.addEventListener("click", (e) => {
    if (!active) return;
    const hit = mv.positionAndNormalFromPoint(e.clientX, e.clientY);
    if (!hit) return;
    if (points.length === 2) { points = []; mv.querySelectorAll(".hotspot").forEach((h) => h.remove()); }
    points.push(hit.position);
    const b = document.createElement("div");
    b.className = "hotspot"; b.slot = `hotspot-${points.length}-${Date.now()}`;
    b.dataset.position = `${hit.position.x} ${hit.position.y} ${hit.position.z}`;
    b.dataset.normal = `${hit.normal.x} ${hit.normal.y} ${hit.normal.z}`;
    mv.appendChild(b);
    if (points.length === 2) {
      const [a, c] = points;
      const dist = Math.hypot(a.x - c.x, a.y - c.y, a.z - c.z);
      document.getElementById("mText").textContent = rep.scaled ? `Distance: ${(dist * 1000).toFixed(1)} mm. Enter the true length to correct the scale:` :
        "Enter the real length between these two points:";
      document.getElementById("realRow").hidden = false;
      document.getElementById("applyScale").onclick = async () => {
        const real = parseFloat(document.getElementById("realMm").value);
        if (!(real > 0)) return;
        try {
          await api(`/api/jobs/${job.id}/scale`, { method: "POST", body: JSON.stringify({ model_distance: dist, real_mm: real,
            ...(job.input_type === "handheld" ? { expected_revision: job.handheld?.result_revision } : {}) }) });
        } catch (e) {
          // e.g. an older model being re-exported first: show why, then follow its progress
          alert(e.message);
          if (e.status !== 409) return;
        }
        modelShownFor = null; renderJob(job.id);
      };
    }
  });
}

// ------------------------------------------------------------------ start
route();
