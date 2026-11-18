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
async function fingerprint(file) {
  const head = await file.slice(0, 1 << 20).arrayBuffer();
  const tail = await file.slice(Math.max(0, file.size - (1 << 20))).arrayBuffer();
  // Content only: iOS hands out fresh temp copies (new names/dates) when photos are re-picked.
  const meta = new TextEncoder().encode(`|${file.size}`);
  const all = new Uint8Array(head.byteLength + tail.byteLength + meta.byteLength);
  all.set(new Uint8Array(head), 0); all.set(new Uint8Array(tail), head.byteLength); all.set(meta, head.byteLength + tail.byteLength);
  return sha256(all.buffer);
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

async function route(){
 stopPolling();
 const fragment=location.hash ? location.hash.replace(/^#\/?/,'') : location.pathname.replace(/^\//,'');
 if(fragment.startsWith('pair=')){const q=new URLSearchParams(fragment);await pair(q.get('pair'),q.get('next')||'/');return;}
 try{await api('/api/me');$conn.textContent='connected';
 if(fragment.startsWith('job/'))await renderJob(fragment.slice(4));else await renderHome();}
 catch(e){if(e.status!==401)$view.textContent=e.message;}
}
async function renderHome(){
 const jobs=await api('/api/jobs');
 $view.innerHTML=`<h1>Handheld scans</h1><p>Ingest → segmentation → 3D model. Calibrated camera-frame observations and a metric model of the tapped object.</p>
 <form id="upload"><label>Upload a handheld recording archive <input id="recording" type="file" accept=".zip" required></label><button>Upload recording</button><p id="uploadStatus"></p></form>
 ${jobs.map(j=>`<div class="card"><a href="#/job/${encodeURIComponent(j.id)}">${esc(j.name)}</a><p>${esc(j.status)} · ${j.pipeline_version===3?'v2':'saved legacy scan'}</p></div>`).join('')}`;
 document.getElementById('upload').onsubmit=async e=>{e.preventDefault();const f=document.getElementById('recording').files[0];if(!f)return;
 const button=e.currentTarget.querySelector('button');button.disabled=true;const text=document.getElementById('uploadStatus');
 try{const fp=await fingerprint(f);let pending;try{pending=JSON.parse(localStorage.getItem('sf_v2_upload'));}catch{}
 if(!pending||pending.fp!==fp){const job=await api('/api/jobs',{method:'POST',body:JSON.stringify({name:f.name,input_type:'handheld'})});pending={fp,id:job.id};localStorage.setItem('sf_v2_upload',JSON.stringify(pending));}
 await uploadFile(pending.id,f,n=>{text.textContent=`Sent ${fmtBytes(n)} of ${fmtBytes(f.size)}`;});await api(`/api/jobs/${pending.id}/start`,{method:'POST'});localStorage.removeItem('sf_v2_upload');location.hash=`#/job/${pending.id}`;
 }catch(err){text.textContent=err.message;button.disabled=false;}};
}
async function edit(job,body){
 try{await api(`/api/jobs/${job.id}/segmentation/corrections`,{method:'POST',body:JSON.stringify({...body,expected_revision:job.handheld.mask_revision})});await renderJob(job.id);}
 catch(e){document.getElementById('reviewError').textContent=e.message;}
}
const ROLES={first:'first pass',flip:'flip pass (object turned over)',retake:'retake'};
function passesNote(job){
 // Recordings of the same object (the app's project). Each is processed on its own; nothing joins them yet.
 const list=job.passes||[], c=job.capture||{};
 const res=Array.isArray(c.rgb_size)?` · recorded at ${c.rgb_size.join(' × ')}`:'';
 if(list.length<2)return c.pass_index?`<p class="small">Pass ${c.pass_index}${c.pass_role?` (${esc(ROLES[c.pass_role]||c.pass_role)})`:''}${res}</p>`:(res?`<p class="small">${res.slice(3)}</p>`:'');
 return `<h2>Passes of this object</h2><ol class="small">${list.map(p=>`<li>${p.job_id===job.id?'<b>this scan</b>':`<a href="#/job/${encodeURIComponent(p.job_id)}">${esc(p.name||p.job_id)}</a>`} — ${esc(ROLES[p.pass_role]||'pass')}${p.superseded?' (replaced by a retake)':''}${Array.isArray(p.rgb_size)?` · ${p.rgb_size.join(' × ')}`:''} · ${esc(p.status||'')}</li>`).join('')}</ol><p class="small muted">Each pass is reconstructed on its own; joining the passes into one model is not available yet.</p>`;
}
async function renderJob(id){
 const job=await api(`/api/jobs/${encodeURIComponent(id)}`);
 $view.innerHTML=`<a href="#/">All scans</a><h1>${esc(job.name)}</h1><p>${esc(job.stage_text||job.status)}</p>${job.error?`<p class="err">${esc(job.error)}</p>`:''}
 <p>${job.stages.map(s=>esc(s.label)).join(' → ')}</p><p>Data publishes automatically; segmentation flags remain attached.</p><p><a href="/pipeline.html">Inspect RGB, depth and point clouds</a></p><section id="model"></section><section id="segmentation"></section>
 ${job.read_only?'<p>Saved legacy scan — read-only in v2. No stages will be rerun.</p>':`<p>Object poses: unresolved. Each frame has its own camera coordinate system.</p>`}
 ${job.saved_outputs.map(n=>`<p><a href="/api/jobs/${encodeURIComponent(id)}/output/${encodeURIComponent(n)}">Saved ${esc(n)}</a></p>`).join('')}
 ${job.status==='done'&&job.result?.kind?.startsWith('scanforge-segmented-observations-')?`<p><a href="/api/jobs/${encodeURIComponent(id)}/dataset">Segmented scan data manifest</a></p>`:''}
 <p><a href="/api/jobs/${encodeURIComponent(id)}/datasets">Saved observation dataset revisions</a></p>
 <p>${(job.warnings||[]).map(esc).join('<br>')}</p>${passesNote(job)}`;
 if(!job.read_only&&job.status==='done')renderModel(document.getElementById('model'),job);
 if(!job.read_only&&job.status==='done'&&job.handheld.mask_revision)renderSegmentation(document.getElementById('segmentation'),job);
 if(!job.read_only&&['queued','running','uploading'].includes(job.status))pollTimer=setTimeout(()=>renderJob(id).catch(e=>{$conn.textContent=e.message;}),2000);
}
const SEGMENTS={focus:'Tapped object',background:'Background',occluder:'Occluder'};
function modelQuality(s){
 const parts=[];
 if(Array.isArray(s.extent_mm))parts.push(s.extent_mm.map(v=>Math.round(v)).join(' × ')+' mm');
 if(s.frames_trusted!=null)parts.push(`${s.frames_trusted} of ${s.frames_registered??'?'} registered views used`);
 if(s.scale?.relative_mad!=null)parts.push(`scale spread ±${(s.scale.relative_mad*100).toFixed(1)} %`);
 if(s.support?.stereo!=null)parts.push(`${Math.round(s.support.stereo*100)} % of the surface stereo-supported`);
 return parts.join(' · ');
}
function stereoNote(s){
 // R11: depth that shapes the model without the check against the pose solve's own points.
 if(s.stereo_status==='not_checked')return `<p class="warn"><b>Stereo not checked.</b> ${esc(s.stereo_check?.reason||'The stereo depth was not compared with the pose solve.')}; only the outline guard judged it.</p>`;
 if(s.stereo_status==='refused')return '<p class="small">Stereo depth measured and refused: the model is the outline shape.</p>';
 if(s.stereo_status==='used'&&s.stereo_check?.checked)return `<p class="small">Stereo checked against the pose solve: ${Number(s.stereo_check.abs_median_mm).toFixed(2)} mm (limit ${Number(s.stereo_check.limit_mm).toFixed(2)} mm, ${s.stereo_check.points} points).</p>`;
 return '';
}
function renderModel(main,job){
 const m=job.model, id=encodeURIComponent(job.id), base=`/api/jobs/${id}/model/files/`, chosen=job.reconstruction?.segment||'focus';
 let body='';
 if(m?.status==='ready'){const f=m.files||{}, r=encodeURIComponent(m.revision);
  body=`<model-viewer src="${base}model.glb?r=${r}" ${f['thumbnail.jpg']?`poster="${base}thumbnail.jpg?r=${r}"`:''} camera-controls touch-action="pan-y" alt="3D model of ${esc(job.name)}"></model-viewer>
  <p class="small">${esc(SEGMENTS[m.segment]||m.segment)} · ${esc(modelQuality(m.summary||{}))}</p>
  ${stereoNote(m.summary||{})}
  <div class="downloads">${['model.glb','model.ply','model.stl'].filter(n=>f[n]).map(n=>`<a class="btn" href="${base}${n}?download=1">${n.split('.').pop().toUpperCase()}</a>`).join('')}</div>
  <ul class="hint-list" id="modelLimits"></ul>`;}
 else if(m?.status==='unavailable')body=`<p class="warn">No model could be built: ${esc(m.reason)}</p>`;
 else body='<p class="muted">No model has been built for this scan.</p>';
 main.innerHTML=`<h2>3D model</h2>${body}
 <div class="row hh-wrap"><label>Segment <select id="modelSegment">${Object.entries(SEGMENTS).map(([k,v])=>`<option value="${k}"${k===chosen?' selected':''}>${v}</option>`).join('')}</select></label><button id="rebuild">Rebuild model</button></div><p id="modelError" class="err small" role="alert"></p>`;
 if(m?.status==='ready')api(`/api/jobs/${id}/model`).then(d=>{document.getElementById('modelLimits').innerHTML=(d.report.limits||[]).map(l=>`<li>${esc(l)}</li>`).join('');}).catch(()=>{});
 document.getElementById('rebuild').onclick=async e=>{const button=e.currentTarget;button.disabled=true;
  try{await api(`/api/jobs/${id}/reconstruct`,{method:'POST',body:JSON.stringify({segment:document.getElementById('modelSegment').value})});await renderJob(job.id);}
  catch(err){document.getElementById('modelError').textContent=err.message;button.disabled=false;}};
}
function renderSegmentation(main,job){
 const hh=job.handheld, frames=hh.previews||[];let mode='object',points={};
 main.innerHTML=`<h2>Optional segmentation corrections</h2><p>The data is already available. Corrections rerun segmentation; they are not required. Occluders may be any object blocking the target.</p>
 <label>Tap label <select id="label"><option value="object">Object</option><option value="occluder">Occluder (any object)</option><option value="background">Background</option></select></label>
 <div class="kfgrid">${frames.map((f,i)=>`<div><img data-frame="${i}" alt="Frame ${esc(f.id)}" style="max-width:100%" src="/api/jobs/${job.id}/segmentation/preview/${encodeURIComponent(f.name)}?r=${hh.mask_revision}"><p>Frame ${esc(f.id)} · ${esc(f.kind||'')}</p></div>`).join('')}</div>
 <p id="tapCount">No new taps.</p><button id="apply" disabled>Apply corrections</button><p id="reviewError" role="alert"></p>`;

 document.getElementById('label').onchange=e=>mode=e.target.value;
 main.querySelectorAll('img[data-frame]').forEach(img=>{const f=frames[Number(img.dataset.frame)];
 img.onclick=e=>{const r=img.getBoundingClientRect();const q=reviewPointerToNativeNorm(e.clientX,e.clientY,r,img.naturalWidth,img.naturalHeight,0);if(!q)return;const [x,y]=q;
 (points[f.id]??=JSON.parse(JSON.stringify(hh.clicks[f.id]||[]))).push([x,y,mode]);document.getElementById('tapCount').textContent=`${Object.values(points).reduce((n,p)=>n+p.length,0)} taps pending`;document.getElementById('apply').disabled=false;};});
 document.getElementById('apply').onclick=()=>edit(job,{action:'points',space:'native_norm',points});
}
window.addEventListener('hashchange',route);
route();
