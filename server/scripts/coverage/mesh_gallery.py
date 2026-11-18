"""Self-contained interactive inspection of actual Swift mesh exports (not phone UI)."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HTML = r'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font-family:var(--font-sans);color:var(--foreground);margin:0}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px}
button{font:inherit;border:1px solid var(--border);border-radius:8px;background:var(--secondary);color:var(--foreground);padding:8px 12px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--primary);background:var(--accent);color:var(--accent-foreground)}
canvas{width:100%;height:390px;border-radius:var(--radius);background:#101720;touch-action:none;display:block}
.small{font-size:13px;color:var(--muted-foreground);line-height:1.5;margin:10px 0}
.stats{font-size:15px;line-height:1.5;margin:10px 0}
label{font-size:13px;display:flex;align-items:center;gap:6px}
</style>
<div class="controls" id="buttons"></div>
<canvas id="mesh" aria-label="Actual mesh from recorded depth; drag to rotate" role="img"></canvas>
<div class="stats" id="stats"></div>
<div class="controls"><label><input type="checkbox" id="wire">Triangle edges</label><button id="reset">Reset view</button><span class="small">Drag to rotate · Wheel to zoom</span></div>
<p class="small">Actual Swift fusion of the same first 5 seconds of your recorded scan. This is a PC replay, not an iPhone screenshot. Neutral shading: focus and motion grades were not replayed. Gaps remain unmeasured; cell spacing is not sensor accuracy.</p>
<script>
const models=__MODELS__;
const canvas=document.getElementById('mesh'),ctx=canvas.getContext('2d');
let selected=models.length-1,yaw=.15,pitch=-.15,zoom=1,drag=null,scheduled=false;
const all=models.flatMap(m=>m.vertices),lo=[0,1,2].map(k=>Math.min(...all.map(p=>p[k]))),hi=[0,1,2].map(k=>Math.max(...all.map(p=>p[k])));
const centre=lo.map((v,k)=>(v+hi[k])/2),span=Math.max(...hi.map((v,k)=>v-lo[k]));
models.forEach((m,i)=>{const b=document.createElement('button');b.textContent=i===0?'Coarse comparison':'Detailed surface';b.onclick=()=>{selected=i;draw()};document.getElementById('buttons').append(b)});
function draw(){
 scheduled=false;const m=models[selected],dpr=Math.min(devicePixelRatio||1,2),w=canvas.clientWidth,h=390;
 canvas.width=Math.round(w*dpr);canvas.height=h*dpr;ctx.scale(dpr,dpr);ctx.clearRect(0,0,w,h);
 const cy=Math.cos(yaw),sy=Math.sin(yaw),cx=Math.cos(pitch),sx=Math.sin(pitch),scale=Math.min(w,h)*.82/span*zoom;
 const vertices=m.vertices.map(p=>{const x=p[0]-centre[0],y=-(p[1]-centre[1]),z=-(p[2]-centre[2]);const u=cy*x+sy*z,v=-sy*x+cy*z;return [w/2+u*scale,h/2-(cx*y-sx*v)*scale,sx*y+cx*v]});
 const faces=[];for(let i=0;i<m.indices.length;i+=3){const ids=m.indices.slice(i,i+3);faces.push({ids,z:ids.reduce((s,j)=>s+vertices[j][2],0)})}faces.sort((a,b)=>a.z-b.z);
 for(const face of faces){const p=face.ids.map(j=>vertices[j]);const ax=p[1][0]-p[0][0],ay=p[1][1]-p[0][1],az=(p[1][2]-p[0][2])*scale,bx=p[2][0]-p[0][0],by=p[2][1]-p[0][1],bz=(p[2][2]-p[0][2])*scale;
 const n=[ay*bz-az*by,az*bx-ax*bz,ax*by-ay*bx],length=Math.hypot(...n)||1,shade=.35+.65*Math.abs((n[0]*-.25+n[1]*-.35+n[2]*.9)/length);
 ctx.fillStyle=`rgb(${Math.round(120*shade)},${Math.round(196*shade)},${Math.round(222*shade)})`;ctx.beginPath();ctx.moveTo(p[0][0],p[0][1]);ctx.lineTo(p[1][0],p[1][1]);ctx.lineTo(p[2][0],p[2][1]);ctx.closePath();ctx.fill();if(document.getElementById('wire').checked){ctx.strokeStyle='rgba(0,0,0,.25)';ctx.lineWidth=.4;ctx.stroke()}}
 document.getElementById('stats').textContent=`${Math.round(m.metadata.voxel_m*1000)} mm cells · ${m.metadata.sampling_width}-pixel depth width · ${m.metadata.triangles.toLocaleString()} triangles`;
 [...document.getElementById('buttons').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===selected));
}
function schedule(){if(!scheduled){scheduled=true;requestAnimationFrame(draw)}}
canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};
canvas.onpointermove=e=>{if(!drag)return;yaw+=(e.clientX-drag[0])*.008;pitch+=(e.clientY-drag[1])*.008;drag=[e.clientX,e.clientY];schedule()};
canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.4,Math.min(5,zoom*Math.exp(-e.deltaY*.001)));schedule()};
document.getElementById('wire').onchange=draw;document.getElementById('reset').onclick=()=>{yaw=.15;pitch=-.15;zoom=1;draw()};
new ResizeObserver(schedule).observe(canvas);draw();
</script>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("detailed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    models = [json.loads(p.read_text(encoding="utf-8")) for p in (args.coarse, args.detailed)]
    models = [{key: m[key] for key in ("vertices", "indices", "metadata")} for m in models]
    args.output.write_text(HTML.replace("__MODELS__", json.dumps(models, separators=(",", ":"))), encoding="utf-8")
