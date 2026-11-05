"use strict";
const $ = id => document.getElementById(id);
const state = { runs: [], run: null, data: null, geometry: null, index: 0, playing: false, timer: null, generation: 0, reportGeneration: 0, inspectorOnly: false };
const escapeHTML = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function fail(error) { $("error").textContent = error.message || String(error); $("error").hidden = false; }
async function api(path, options = {}) {
  const res = await fetch(path, { credentials: "same-origin", cache: "no-store", ...options });
  if (res.status === 401) { $("pairing").hidden = false; $("workspace").hidden = true; throw Error("Connect with the ScanForge pairing link first."); }
  if (!res.ok) { const data = await res.json().catch(() => ({})); throw Error(data.detail || `Request failed (${res.status})`); }
  return res;
}
const base = () => `/api/inspect/runs/${encodeURIComponent(state.run)}`;
const query = () => `view=${encodeURIComponent(state.data.view)}`;
const artifactURL = name => `${base()}/artifact?name=${encodeURIComponent(name)}&${query()}`;
async function connect(token) {
  await api("/api/pair", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({token}) });
  history.replaceState(null, "", location.pathname + location.search); await start();
}
$("pairForm").onsubmit = event => { event.preventDefault(); connect($("pairCode").value.trim()).catch(fail); };
function stop() { state.playing = false; clearTimeout(state.timer); $("play").textContent = "Play"; }
function fillRuns() {
  const available = state.runs.filter(r => $("references").checked || !r.reference);
  const groups = new Map();
  available.forEach(r => { const group = r.source === "scan" ? "Your scans" : "Saved synthetic development scans · historical"; if (!groups.has(group)) groups.set(group, []); groups.get(group).push(r); });
  $("runSelect").innerHTML = [...groups].map(([group, runs]) => `<optgroup label="${escapeHTML(group)}">${runs.map(r => `<option value="${r.id}">${escapeHTML(r.name)}${r.source !== "scan" ? " · " + escapeHTML(r.source.split(" · ").pop()) : ""}${r.reference ? " · PERFECT-MASK CONTROL" : ""}</option>`).join("")}</optgroup>`).join("");
  if (available.some(r => r.id === state.run)) $("runSelect").value = state.run;
  return available;
}
async function start() {
  const me = await (await api("/api/me")).json(); state.inspectorOnly = !!me.inspector_only;
  state.runs = await (await api("/api/inspect/runs")).json();
  $("pairing").hidden = true; $("workspace").hidden = false; $("error").hidden = true;
  const requested = new URLSearchParams(location.search).get("run");
  if (requested) {
    // Browser-generated links use the opaque ID. Native scan links may use a
    // normal job ID, but must never resolve to an archived development copy.
    const exact = state.runs.find(r => r.id === requested);
    const matches = state.runs.filter(r => r.source === "scan" && r.job_id === requested);
    const selected = exact || (matches.length === 1 ? matches[0] : null);
    if (!selected) { stop(); state.data = null; state.run = null; cloud.setData(null); throw Error("The requested scan is not available. It was not replaced by a saved development run. Refresh after the upload has created its job."); }
    state.run = selected.id;
  }
  if (state.runs.find(r => r.id === state.run)?.reference) $("references").checked = true;
  const available = fillRuns();
  const preferred = available.find(r => r.source === "scan") || available.find(r => r.name.includes("turntable_hand")) || available[0];
  if (!state.run || !available.some(r => r.id === state.run)) state.run = preferred?.id;
  if (!state.run) { $("notice").textContent = "No ingested handheld scans yet. Record a handheld scan on the phone, or upload a recording ZIP from New scan."; $("connection").textContent = "Connected"; return; }
  $("runSelect").value = state.run; await loadRun();
}
async function loadRun(keepIndex = false) {
  stop(); const generation = ++state.generation; state.reportGeneration++;
  state.data = null;
  $("frameTitle").textContent = "Waiting for frames"; $("identity").textContent = "Pending";
  $("frameInfo").textContent = ""; $("frameJson").textContent = ""; $("framePosition").textContent = "";
  $("scrub").max = 0; $("scrub").value = 0; $("time").textContent = "0.00 s";
  for (const id of ["rgb", "seg"]) { $(id).removeAttribute("src"); $(id).hidden = true; const message = $(id).parentElement.querySelector("p"); message.hidden = false; message.textContent = "Waiting for ingested frames."; }
  state.geometry = null; cloud.setData(null); $("cloudMessage").hidden = false; $("cloudMessage").textContent = "Loading saved observations…"; $("pointCount").textContent = "0 points";
  $("error").hidden = true;
  const data = await (await api(base())).json(); if (generation !== state.generation) return;
  state.data = data; state.index = keepIndex ? Math.min(state.index, Math.max(0, data.frames.length - 1)) : 0;
  history.replaceState(null, "", `${location.pathname}?run=${encodeURIComponent(state.run)}`);
  $("connection").textContent = data.source === "scan" ? `${state.inspectorOnly ? "Read-only viewer" : "Connected"} · ${data.status}` : `Saved replay · ${String(data.status || "").replaceAll("_"," ")}`;
  $("notice").textContent = `${data.reference ? "PERFECT-MASK CONTROL: this run uses synthetic reference masks, not automatic segmentation. " : ""}${data.note}${state.inspectorOnly ? " This server is read only; start the normal ScanForge server to upload, review or process a new scan." : ""}`;
  $("reviewLink").hidden = data.source !== "scan"; $("reviewLink").href = `/#/job/${encodeURIComponent(data.job_id)}`;
  $("stages").innerHTML = data.stages.map((s,i) => `<button class="stage ${s.state === "complete" ? "complete" : s.state === "pending" ? "" : "active"}" data-report="stage-${s.name}" title="${escapeHTML(s.state)}"><span>${String(i+1).padStart(2,"0")} · ${escapeHTML(s.state)}</span><b>${escapeHTML(s.title)}</b></button>`).join("");
  $("stages").querySelectorAll("button").forEach(button => button.onclick = () => {
    const names = {"stage-masks":"segmentation", "stage-identity":"geometry", "stage-scale":"scale", "stage-export":"export"};
    const report = data.artifacts.includes(button.dataset.report) ? button.dataset.report : names[button.dataset.report];
    if (data.artifacts.includes(report)) { $("reportSelect").value = report; showReport().catch(fail); }
    else { state.reportGeneration++; $("report").textContent = "This stage has no saved report yet."; $("reportSummary").textContent = "This stage has no saved report yet."; $("reportHint").textContent = button.title; $("download").hidden = true; }
  });
  $("component").innerHTML = data.components.map(c => `<option value="${c.id}">Component ${c.id} · ${c.frames} poses</option>`).join("") || '<option value="0">No poses yet</option>';
  $("component").value = data.selection?.component ?? 0;
  $("geometryMode").innerHTML = '<option value="cloud">Accumulated RGB-D</option>' + ["model.glb","model_evidence.glb"].filter(x => data.artifacts.includes(x)).map(x => `<option value="${x}">${x === "model.glb" ? "Final exported mesh" : "Surface evidence"}</option>`).join("");
  setGeometryMode();
  $("reportSelect").innerHTML = data.artifacts.filter(x => !/\.(glb|ply|stl|zip)$/.test(x)).map(x => `<option>${escapeHTML(x)}</option>`).join("");
  if (data.artifacts.includes("segmentation")) $("reportSelect").value = "segmentation";
  $("scrub").max = Math.max(0, data.frames.length - 1); drawStatus(); showFrame();
  await Promise.allSettled([showReport(), loadGeometry(generation)]).then(results => results.forEach(r => { if (r.status === "rejected") fail(r.reason); }));
}
async function loadGeometry(generation = state.generation) {
  const component = $("component").value;
  const geometry = await (await api(`${base()}/geometry?${query()}&component=${encodeURIComponent(component)}`)).json();
  if (generation !== state.generation || component !== $("component").value) return;
  state.geometry = geometry; cloud.setData(geometry);
  $("cloudMessage").textContent = cloud.gl ? geometry.reason || "" : "WebGL is unavailable. Frame images and reports remain usable."; $("cloudMessage").hidden = !!cloud.gl && !geometry.reason;
  $("geometryNote").textContent = [geometry.scale_note, geometry.note].filter(Boolean).join(" ");
  cloud.draw(); showFrame();
}
function setImage(id, kind, available) {
  const image = $(id), box = image.parentElement, message = box.querySelector("p");
  image.hidden = !available; message.hidden = available;
  message.textContent = "This output is not available for this frame.";
  image.onerror = () => { image.hidden = true; message.hidden = false; message.textContent = "Frame output unavailable. Refresh if processing has advanced."; };
  if (available) image.src = `${base()}/frames/${state.data.frames[state.index].id}/${kind}?${query()}`;
  else image.removeAttribute("src");
}
function showFrame() {
  if (!state.data?.frames.length) return;
  const f = state.data.frames[state.index], first = state.data.frames[0];
  $("frameTitle").textContent = `Frame ${f.id}`; $("identity").textContent = f.excluded ? "Excluded" : f.identity;
  $("scrub").value = state.index; $("framePosition").textContent = `${state.index+1} / ${state.data.frames.length} · ${f.pose_valid ? "pose available" : "no accepted pose"}`;
  $("time").textContent = `${Number((f.t ?? 0) - (first.t ?? 0)).toFixed(2)} s`;
  setImage("rgb", "rgb", f.image); const mode = $("maskMode").value;
  setImage("seg", mode, mode === "depth" ? f.depth : f.labels);
  $("segTitle").textContent = mode === "depth" ? "Depth · 0–1 m" : "Segmentation";
  const total = Object.values(f.counts || {}).reduce((s,n) => s+n,0);
  $("frameInfo").innerHTML = [["Identity track",f.tracklet || "—"],["Object pixels",total ? `${(100*(f.counts.object || 0)/total).toFixed(1)}%` : "—"],["Pose component",f.pose_valid ? f.component : "Unregistered"]].map(([k,v]) => `<div class="stat"><small>${escapeHTML(k)}</small><b>${escapeHTML(v)}</b></div>`).join("");
  $("frameJson").textContent = JSON.stringify(f,null,2);
  const count = state.geometry?.frames[state.index]?.end || 0;
  const before = state.index ? state.geometry?.frames[state.index-1]?.end || 0 : 0;
  $("pointCount").textContent = `${($("accumulate").checked ? count : count-before).toLocaleString()} points`;
  cloud.draw();
}
function drawStatus() {
  const canvas = $("statusStrip"), ctx = canvas.getContext("2d"); canvas.width = Math.max(300,canvas.clientWidth*2);
  const frames = state.data.frames;
  frames.forEach((f,i) => { ctx.fillStyle = f.excluded ? "#c85f63" : f.identity === "tracking" ? "#38896c" : f.identity === "pending" ? "#34434e" : "#bf9c48"; ctx.fillRect(i*canvas.width/frames.length,0,Math.ceil(canvas.width/frames.length),18); });
}
async function showReport() {
  const name = $("reportSelect").value, generation = ++state.reportGeneration;
  if (!name) { $("report").textContent = "No stage artifacts yet."; return; }
  const url = artifactURL(name); $("download").href = url; $("download").hidden = false;
  $("reportHint").textContent = name === "events" ? "Tracking events from the selected mask revision." : "Saved output from this pipeline step. Pending and failed stages can have partial diagnostics.";
  const text = await (await api(url)).text(); if (generation !== state.reportGeneration) return;
  let formatted=text,summary=[];
  try {
    const data=JSON.parse(text);formatted=JSON.stringify(data,null,2);
    for(const key of ["status","scale_status","validation_status","accepted","reason","note","points","vertices","faces","meters_per_unit","voxel_m"]){if(data[key]!=null)summary.push([key.replaceAll("_"," "),typeof data[key]==="object"?JSON.stringify(data[key]):data[key]]);}
    if(Array.isArray(data.frames)){summary.push(["Frames",data.frames.length]);const tracking=data.frames.filter(f=>f.identity_status==="tracking").length;if(tracking)summary.push(["Tracking",`${tracking} / ${data.frames.length}`]);}
    if(Array.isArray(data.components))summary.push(["Components",data.components.length]);
    if(data.backend)summary.push(["Backend",typeof data.backend==="object"?data.backend.name:data.backend]);
    if(data.revision)summary.push(["Revision",data.revision]);
    if(data.warnings?.length)summary.push(["Warnings",data.warnings.join(" · ")]);
    if(!summary.length)summary=Object.entries(data).filter(([,v])=>["string","number","boolean"].includes(typeof v)).slice(0,8);
  } catch {summary=[["Events",text.trim()?text.trim().split("\n").length:0]];}
  $("reportSummary").innerHTML=summary.map(([k,v])=>`<div class="stat"><small>${escapeHTML(k)}</small><b>${escapeHTML(String(v).slice(0,400))}</b></div>`).join("")||'<p class="small muted">The saved artifact contains structured stage diagnostics. Open the raw report for all fields.</p>';
  $("report").textContent=formatted.slice(0,16000)+(formatted.length>16000?"\n\n… Preview limited to 16,000 characters. Open artifact for the complete report.":"");
}
function setGeometryMode() {
  const mode = $("geometryMode").value, isCloud = mode === "cloud";
  $("cloud").hidden = !isCloud; $("model").hidden = isCloud; $("orbitHint").hidden = !isCloud;
  $("cloudMessage").hidden = !isCloud || (!!state.geometry && !state.geometry.reason && !!cloud.gl);
  if (!isCloud) { $("model").src = artifactURL(mode); $("geometryNote").textContent = mode === "model_evidence.glb" ? "Evidence-coloured exported surface. See the evidence and export reports for label definitions." : "Final exported surface. This model does not change with the observation timeline."; }
  else $("geometryNote").textContent = [state.geometry?.scale_note,state.geometry?.note].filter(Boolean).join(" ");
}
// Small dependency-free WebGL point renderer. The timeline reveals real sampled
// observations in recording order; no invented faces or interpolated poses.
class PointViewer {
  constructor(canvas) {
    this.canvas=canvas; this.yaw=.4; this.pitch=-.2; this.zoom=1; this.data=null;
    this.gl=canvas.getContext("webgl",{alpha:true,antialias:true});
    if(!this.gl){ $("cloudMessage").textContent="WebGL is unavailable in this browser. Frame images and reports remain usable."; return; }
    const gl=this.gl, program=gl.createProgram();
    const sources = [
      [gl.VERTEX_SHADER, `attribute vec3 position;attribute vec3 colour;uniform vec3 centre;uniform float extent;uniform vec2 angles;uniform vec2 aspect;uniform float zoom;uniform float size;varying vec3 rgb;void main(){vec3 p=(position-centre)/extent;float cy=cos(angles.x),sy=sin(angles.x),cp=cos(angles.y),sp=sin(angles.y);vec3 q=vec3(cy*p.x+sy*p.z,p.y,-sy*p.x+cy*p.z);q=vec3(q.x,cp*q.y-sp*q.z,sp*q.y+cp*q.z);gl_Position=vec4(q.x*aspect.x*zoom,-q.y*aspect.y*zoom,q.z*.1,1.);gl_PointSize=size;rgb=colour;}`],
      [gl.FRAGMENT_SHADER, `precision mediump float;varying vec3 rgb;void main(){gl_FragColor=vec4(rgb,1.);}`]
    ];
    for(const [type,source] of sources){const shader=gl.createShader(type);gl.shaderSource(shader,source);gl.compileShader(shader);if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader));gl.attachShader(program,shader);}
    gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);this.program=program;
    this.buffer=gl.createBuffer();this.lines=gl.createBuffer();
    this.pos=gl.getAttribLocation(program,"position");this.col=gl.getAttribLocation(program,"colour");
    this.uniforms=Object.fromEntries(["centre","extent","angles","aspect","zoom","size"].map(k=>[k,gl.getUniformLocation(program,k)]));
    let previous=null;
    canvas.onpointerdown=e=>{previous=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);};
    canvas.onpointermove=e=>{if(!previous)return;this.yaw+=(e.clientX-previous[0])*.008;this.pitch+=(e.clientY-previous[1])*.008;previous=[e.clientX,e.clientY];this.draw();};
    canvas.onpointerup=canvas.onpointercancel=()=>previous=null;
    canvas.onwheel=e=>{e.preventDefault();this.zoom=Math.max(.15,Math.min(12,this.zoom*Math.exp(-e.deltaY*.001)));this.draw();};
    new ResizeObserver(()=>this.draw()).observe(canvas);
  }
  setData(data){
    this.data=data;if(!this.gl)return;
    const points=data?.points||[];this.fitBounds();this.zoom=1;
    const buffer=new Float32Array(points.length*6);points.forEach((p,i)=>{buffer.set(p.slice(0,3),i*6);buffer.set(p.slice(3,6).map(v=>v/255),i*6+3);});
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.buffer);this.gl.bufferData(this.gl.ARRAY_BUFFER,buffer,this.gl.STATIC_DRAW);this.draw();
  }
  fitBounds(){
    this.centre=[0,0,0];this.extent=1;
    const points=this.data?.points||[];if(!points.length)return;
    const cameras=$("cameraPath").checked?(this.data.frames||[]).map(f=>f.camera?.centre).filter(p=>p?.length===3&&p.every(Number.isFinite)):[];
    const spans=[];
    for(let axis=0;axis<3;axis++){
      const sorted=points.map(p=>p[axis]).sort((a,b)=>a-b);
      let low=sorted[Math.floor(sorted.length*.01)],high=sorted[Math.floor(sorted.length*.99)];
      for(const centre of cameras){low=Math.min(low,centre[axis]);high=Math.max(high,centre[axis]);}
      this.centre[axis]=(low+high)/2;spans.push(high-low);
    }
    // A padded bounding sphere keeps camera centres visible at any orbit angle.
    this.extent=Math.max(Math.hypot(...spans)*.6,1e-6);
  }
  bind(buffer){const gl=this.gl;gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.enableVertexAttribArray(this.pos);gl.enableVertexAttribArray(this.col);gl.vertexAttribPointer(this.pos,3,gl.FLOAT,false,24,0);gl.vertexAttribPointer(this.col,3,gl.FLOAT,false,24,12);}
  draw(){
    const gl=this.gl;if(!gl)return;const c=this.canvas,w=c.clientWidth,h=c.clientHeight;if(!w||!h)return;
    const dpr=Math.min(2,devicePixelRatio||1);if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)){c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);}
    gl.viewport(0,0,c.width,c.height);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.useProgram(this.program);
    const u=this.uniforms;gl.uniform3fv(u.centre,this.centre||[0,0,0]);gl.uniform1f(u.extent,this.extent||1);gl.uniform2f(u.angles,this.yaw,this.pitch);gl.uniform2f(u.aspect,Math.min(1,h/w),Math.min(1,w/h));gl.uniform1f(u.zoom,this.zoom);gl.uniform1f(u.size,2.3*dpr);
    if(!this.data?.points.length)return;
    const frames=this.data.frames,end=frames[state.index]?.end||0,start=$("accumulate").checked?0:frames[state.index-1]?.end||0;
    this.bind(this.buffer);gl.drawArrays(gl.POINTS,start,end-start);
    if(!$("cameraPath").checked)return;
    const line=[],push=(p,colour)=>line.push(...p,...colour),colour=[.3,.62,.9];let last=null;
    for(let i=0;i<=state.index;i++){const camera=frames[i]?.camera;if(!camera){last=null;continue;}if(last){push(last,colour);push(camera.centre,colour);}last=camera.centre;}
    const current=frames[state.index]?.camera;
    if(current){const origin=current.centre,axes=current.axes;for(let axis=0;axis<3;axis++){push(origin,[.95,.8,.4]);push(origin.map((v,i)=>v+axes[i*3+axis]*this.extent*.15),[.95,.8,.4]);}}
    gl.bindBuffer(gl.ARRAY_BUFFER,this.lines);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(line),gl.DYNAMIC_DRAW);this.bind(this.lines);gl.drawArrays(gl.LINES,0,line.length/6);
  }
}
const cloud=new PointViewer($("cloud"));
$("runSelect").onchange=()=>{state.run=$("runSelect").value;loadRun().catch(fail);};
$("references").onchange=()=>{const available=fillRuns();if(!available.some(r=>r.id===state.run)){state.run=available[0]?.id;if(state.run)loadRun().catch(fail);}};
$("refresh").onclick=()=>start().catch(fail);
$("scrub").oninput=()=>{stop();state.index=Number($("scrub").value);showFrame();};
const step=delta=>{stop();if(!state.data)return;state.index=Math.max(0,Math.min(state.data.frames.length-1,state.index+delta));showFrame();};
$("prev").onclick=()=>step(-1);$("next").onclick=()=>step(1);$("last").onclick=()=>step(state.data?.frames.length||0);
$("maskMode").onchange=showFrame;$("accumulate").onchange=showFrame;$("cameraPath").onchange=()=>{cloud.fitBounds();cloud.zoom=1;cloud.draw();};
$("play").onclick=()=>{if(state.playing){stop();return;}if(!state.data?.frames.length)return;if(state.index>=state.data.frames.length-1)state.index=0;state.playing=true;$("play").textContent="Pause";const tick=()=>{if(!state.playing)return;showFrame();if(state.index>=state.data.frames.length-1){stop();return;}state.timer=setTimeout(()=>{state.index++;tick();},1000/Number($("speed").value));};tick();};
$("component").onchange=()=>{stop();state.geometry=null;cloud.setData(null);$("cloudMessage").hidden=false;$("cloudMessage").textContent="Loading component…";loadGeometry().catch(fail);};
$("geometryMode").onchange=setGeometryMode;$("reportSelect").onchange=()=>showReport().catch(fail);
$("resetView").onclick=()=>{cloud.fitBounds();cloud.yaw=.4;cloud.pitch=-.2;cloud.zoom=1;cloud.draw();};
document.addEventListener("keydown",event=>{if(["INPUT","SELECT","TEXTAREA"].includes(document.activeElement?.tagName))return;if(event.key==="ArrowRight"){event.preventDefault();step(1);}if(event.key==="ArrowLeft"){event.preventDefault();step(-1);}if(event.code==="Space"){event.preventDefault();$("play").click();}});
let checking=false;
setInterval(async()=>{if(checking||!state.data||state.data.source!=="scan"||document.hidden)return;checking=true;try{const generation=state.generation;const data=await(await api(base())).json();if(generation!==state.generation)return;if(data.view!==state.data.view||data.status!==state.data.status||JSON.stringify(data.stages)!==JSON.stringify(state.data.stages)||JSON.stringify(data.artifacts)!==JSON.stringify(state.data.artifacts))await loadRun(true);else{state.runs=await(await api("/api/inspect/runs")).json();fillRuns();}}catch(error){fail(error);}finally{checking=false;}},5000);
const token=new URLSearchParams(location.hash.slice(1)).get("pair");
(token?connect(token):start()).catch(fail);
