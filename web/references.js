"use strict";
const escapeHTML = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let catalog = null;
let inspector = false;
let timer;
async function request(path, options = {}) {
  const r = await fetch(path, {credentials:"same-origin", ...options});
  const data = await r.json();
  if (!r.ok) throw new Error(r.status === 401 ? "Pair through the main ScanForge app first." : data.detail || r.statusText);
  return data;
}
function render() {
  if (!catalog) return;
  const selected = document.getElementById("filter").value;
  document.getElementById("summary").textContent = `${catalog.captures.length} reserved objects · ${Object.entries(catalog.counts).map(([s,n]) => `${n} ${s}`).join(" · ")} · ${(catalog.free_bytes / 1024**3).toFixed(1)} GiB free on PC${inspector ? " · read-only inspector" : ""}`;
  document.getElementById("captures").innerHTML = catalog.captures.filter(c => !selected || c.status === selected).map(c => {
    const assetURL = name => `/api/reference/captures/${encodeURIComponent(c.capture_id)}/assets/${name.split("/").map(encodeURIComponent).join("/")}`;
    return `<article><h2>${escapeHTML(c.name)}</h2><p>${escapeHTML(c.status)} · ${Math.round(c.progress*100)}% · ${escapeHTML(c.stage_text)}</p>
      <progress value="${Number(c.progress) || 0}" max="1"></progress>
      ${c.error ? `<p class="error">${escapeHTML(c.error)}</p>` : ""}
      ${(c.warnings || []).map(w => `<p>${escapeHTML(w)}</p>`).join("")}
      <a href="/#/job/${encodeURIComponent(c.id)}">Open scan / review</a>
      ${!inspector && c.source_sha256 && ["failed","cancelled"].includes(c.status) ? `<button data-retry="${escapeHTML(c.id)}">Retry reconstruction</button>` : ""}
      <details><summary>IDs, retained originals and full mesh / texture assets</summary>
        <p>Object <code>${escapeHTML(c.object_id)}</code><br>Capture <code>${escapeHTML(c.capture_id)}</code><br>${escapeHTML(c.capture_mode)} · ${escapeHTML(c.quality)}<br>Storage: <code>${escapeHTML(c.storage)}</code></p>
        <p>Source archive SHA-256: <code>${escapeHTML(c.source_sha256 || "not completely uploaded yet")}</code></p>
        <ul>${c.assets.map(a => `<li><a href="${assetURL(a)}">${escapeHTML(a)}</a></li>`).join("")}</ul>
      </details></article>`;
  }).join("") || "<p>No objects in this view.</p>";
}
async function refresh() {
  clearTimeout(timer);
  try {
    const [data, me] = await Promise.all([request("/api/reference"), request("/api/me")]);
    catalog = data; inspector = me.inspector_only;
    document.getElementById("error").textContent = "";
    render();
  } catch (e) { document.getElementById("error").textContent = e.message; }
  if (!document.hidden) timer = setTimeout(refresh, 5000);
}
document.getElementById("filter").onchange = render;
document.getElementById("refresh").onclick = refresh;
document.getElementById("captures").onclick = async e => {
  const button = e.target.closest("button[data-retry]");
  if (!button) return;
  button.disabled = true;
  try { await request(`/api/jobs/${encodeURIComponent(button.dataset.retry)}/retry`, {method:"POST"}); await refresh(); }
  catch (err) { document.getElementById("error").textContent = err.message; button.disabled = false; }
};
document.addEventListener("visibilitychange", () => { clearTimeout(timer); if (!document.hidden) refresh(); });
refresh();
