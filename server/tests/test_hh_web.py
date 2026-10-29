"""Handheld web contract and executable vanilla-JS checks (no browser dependency)."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

WEB = Path(__file__).resolve().parents[2] / "web"
NODE = shutil.which("node") or (r"C:\Program Files\nodejs\node.exe" if Path(r"C:\Program Files\nodejs\node.exe").exists() else None)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SCANFORGE_HOME", str(tmp_path))
    for name in list(sys.modules):
        if name.startswith("scanforge_server"):
            del sys.modules[name]
    app = importlib.import_module("scanforge_server.app")
    from fastapi.testclient import TestClient
    c = TestClient(app.app, base_url="https://testserver")
    c.post("/api/pair", json={"token": app.settings.token()})
    return c, app


def run_js(code):
    if not NODE:
        pytest.skip("Node is required to execute web coordinate and UI checks")
    source = (WEB / "app.js").read_text(encoding="utf-8")
    # Suppress only the initial navigation; run the actual production functions.
    source = source.removesuffix("\n").removesuffix("route();")
    stub = """
const assert = require('node:assert/strict');
const elements = new Map();
const document = {getElementById(id) { if (!elements.has(id)) elements.set(id, {
  innerHTML: '', textContent: '', hidden: false, value: '', dataset: {},
  addEventListener(name, fn) { this[name] = fn; }, querySelectorAll() { return []; }, setAttribute() {},
  classList: {add() {}, remove() {}, toggle() {}}}); return elements.get(id); }};
const window = {addEventListener() {}};
"""
    result = subprocess.run([NODE, "-"], input=stub + source + "\n" + code, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr


def test_served_handheld_entry_points(client):
    c, _ = client
    index = c.get("/")
    assert index.status_code == 200 and 'id="handheld-heading"' in index.text
    js = c.get("/app.js")
    assert js.status_code == 200
    for entry in ("renderHandheldReview", "renderHandheldResult", "displayPixelToNativeNorm", "review2"):
        assert entry in js.text


@pytest.mark.parametrize("revision_assets", [False, True])
def test_handheld_review_index_and_evidence(client, revision_assets):
    c, app = client
    job = app.store.create("Handheld", "handheld")
    root = app.store.dir(job["id"])
    def put(name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    folder = "hh/masks/aaaaaaaaaaaaaaaa/review" if revision_assets else "hh/review"
    if revision_assets:
        put("hh/masks/current.json", {"revision": "aaaaaaaaaaaaaaaa"})
    frames = [{"id": 4, "image": "hh/review/f_000004.jpg", "rotate_cw": 90, "kind": "reacquire", "tracklet_id": 2}]
    put(folder + "/index.json", frames)
    (root / folder / "f_000004.jpg").write_bytes(b"native-image")
    geomcheck = {"status": "needs_review", "frames": [{"id": 4, "large_change": True, "changed_fraction": .31}]}
    put("hh/geomcheck/report.json", geomcheck)
    counts = {"observed": 12, "weak": 3, "inferred": 1}
    put("output/report.json", {"evidence": {"counts": counts}, "components": [{"id": 0}, {"id": 1}],
                              "scale": {"scale_source": "manual", "scale_status": "metric", "validation_status": "manual_single_length"}})
    (root / "output/model_evidence.glb").write_bytes(b"glb")
    app.store.update(job["id"], {"status": "review", "stage": "review2"})
    h = c.get(f"/api/jobs/{job['id']}").json()["handheld"]
    assert h["review"][0].items() >= frames[0].items()
    assert h["review"][0]["name"] == "f_000004.jpg"
    assert h["geomcheck"] == geomcheck and h["review_gate"] == "review2"
    assert h["evidence"] == counts and "model_evidence.glb" in h["files"]
    assert h["scale"]["validation_status"] == "manual_single_length"
    assert c.get(f"/api/jobs/{job['id']}/review/f_000004.jpg").content == b"native-image"


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_native_pixel_centres_and_rotations(rotation):
    run_js(f"""
const W = 8, H = 4, rotation = {rotation};
for (const [x,y] of [[0,0], [7,0], [0,3], [7,3], [3,2], [1.25,2.75]]) {{
  const rotated = rotation === 0 ? [x,y] : rotation === 90 ? [H-1-y,x] : rotation === 180 ? [W-1-x,H-1-y] : [y,W-1-x];
  const actual = displayPixelToNativeNorm(...rotated,W,H,rotation);
  assert.ok(Math.abs(actual[0]-(x+.5)/W)<1e-12);
  assert.ok(Math.abs(actual[1]-(y+.5)/H)<1e-12);
  const shown = nativeNormToDisplayNorm(...actual,rotation);
  const dw = rotation % 180 ? H : W, dh = rotation % 180 ? W : H;
  assert.ok(Math.abs(shown[0]-(rotated[0]+.5)/dw)<1e-12);
  assert.ok(Math.abs(shown[1]-(rotated[1]+.5)/dh)<1e-12);
}}
""")


def test_scale_badges_and_metric_ar():
    run_js("""
for (const [scale, text, ar] of [
  [{scale_status:'unscaled'}, 'Unscaled — sizes unknown', false],
  [{scale_status:'metric',validation_status:'calibrated'}, 'Metric (calibrated)', true],
  [{scale_status:'metric',scale_source:'manual',validation_status:'manual_single_length'}, 'Manual scale from one length — not validated across the surface', true]
]) {
  const main = {innerHTML:''};
  renderHandheldResult(main, {id:'demo', name:'Demo', updated:1, handheld:{pose_revision:'pose1',files:['model.glb','model_evidence.glb']}, report:{scale,evidence:{counts:{observed:4,weak:2,inferred:1}}}});
  assert.ok(main.innerHTML.includes(text));
  assert.equal(/ ar ar-modes=/.test(main.innerHTML),ar);
  assert.ok(main.innerHTML.includes('/model.glb?'));
  assert.ok(!main.innerHTML.includes('model_web.glb'));
  assert.ok(main.innerHTML.includes('Missing surfaces: covered by fingers or never shown'));
  assert.ok(main.innerHTML.includes('Observed: 4'));
}
""")


def test_pointer_mapping_uses_image_rect_and_rejects_outside():
    run_js("""
const rect = {left:20,top:40,width:200,height:400};
assert.deepEqual(reviewPointerToNativeNorm(70,140,rect,8,4,90), [.25,.75]);
assert.deepEqual(reviewPointerToNativeNorm(20,40,rect,8,4,90), [0,1]);
assert.equal(reviewPointerToNativeNorm(19,40,rect,8,4,90), null);
assert.equal(reviewPointerToNativeNorm(20,441,rect,8,4,90), null);
assert.equal(reviewPointerToNativeNorm(20,40,rect,0,0,90), null);
""")


def test_review_actions_and_stale_reload():
    run_js("""
(async () => {
  const requests = [], reloads = [], alerts = [];
  let conflict = false;
  globalThis.alert = (message) => alerts.push(message);
  globalThis.fetch = async (url, options) => {
    requests.push([url, JSON.parse(options.body)]);
    return {ok:!conflict,status:conflict ? 409 : 200,text:async()=>JSON.stringify(conflict ? {detail:'Stale revision'} : {ok:true})};
  };
  renderJob = async (id) => { reloads.push(id); };
  const job = {id:'scan',stage:'review2',handheld:{mask_revision:'shown-mask',pose_revision:'shown-pose',result_revision:'shown-result',review_gate:'review2',
    review:[{id:4,name:'f_000004.jpg',rotate_cw:90,kind:'reacquire',tracklet_id:2}],
    geomcheck:{status:'needs_review',frames:[{id:4,large_change:true,changed_fraction:.31}]},clicks:{'4':[[.3,.6,'occluder']]}}};
  const main = {innerHTML:'',querySelectorAll(){return [];}};
  renderHandheldReview(main,job);
  assert.ok(main.innerHTML.includes('Review changes from the geometry check'));
  assert.ok(main.innerHTML.includes('Geometry flag'));
  await document.getElementById('hhConfirm').onclick();
  assert.deepEqual(requests.at(-1)[1],{action:'confirm',gate:'review2',expected_revision:'shown-mask'});
  document.getElementById('hhClear').onclick();
  await document.getElementById('hhPoints').onclick();
  assert.deepEqual(requests.at(-1)[1],{action:'points',gate:'review2',space:'native_norm',points:{'4':[]},expected_revision:'shown-mask'});
  document.getElementById('hhTracklet').value='2';
  await document.getElementById('hhReject').onclick();
  // Event handlers need not return a promise; flush the API/reload microtasks.
  await new Promise(setImmediate);
  assert.equal(requests.at(-1)[1].tracklet_id,2);
  document.getElementById('hhFrom').value='1'; document.getElementById('hhTo').value='8';
  document.getElementById('hhExclude').onclick(); await new Promise(setImmediate);
  assert.deepEqual(requests.at(-1)[1],{action:'exclude',gate:'review2',from_id:1,to_id:8,expected_revision:'shown-mask'});
  for (const [endpoint,body] of [['component',{component:1}],['orient',{up:[0,0,1]}],['review',{action:'seed',frame_id:4,nx:.2,ny:.7,space:'native_norm'}]]) {
    await handheldEdit(job,endpoint,body);
    assert.equal(requests.at(-1)[1].expected_revision,endpoint === 'review' ? 'shown-mask' : 'shown-result');
  }
  conflict=true;
  const previous=reloads.length;
  await handheldEdit(job,'review',{action:'confirm',gate:'review2'});
  assert.equal(reloads.length,previous+1);
  assert.ok(alerts.at(-1).includes('Stale revision'));
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_handheld_manual_scale_uses_shown_result_revision():
    run_js("""
(async () => {
  let request;
  globalThis.fetch=async(url,options)=>{request=JSON.parse(options.body);return {ok:true,status:200,text:async()=>'{}'};};
  renderJob=async()=>{};
  document.createElement=()=>({dataset:{}});
  const mv=document.getElementById('mv');
  mv.appendChild=()=>{};
  let x=0;
  mv.positionAndNormalFromPoint=()=>({position:{x:x++,y:0,z:0},normal:{x:0,y:1,z:0}});
  setupMeasure({id:'scan',input_type:'handheld',handheld:{pose_revision:'shown-pose',result_revision:'shown-result'}},{scaled:false});
  document.getElementById('measure').onclick();
  mv.click({clientX:10,clientY:20}); mv.click({clientX:20,clientY:20});
  document.getElementById('realMm').value='50';
  await document.getElementById('applyScale').onclick();
  assert.deepEqual(request,{model_distance:1,real_mm:50,expected_revision:'shown-result'});
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_component_review_picker_submits_pending_pose_revision():
    run_js("""
(async () => {
  const requests = [];
  globalThis.fetch = async (url, options) => {
    requests.push([url, JSON.parse(options.body)]);
    return {ok:true,status:200,text:async()=>'{}'};
  };
  renderJob = async () => {};
  const main = {innerHTML:'',querySelectorAll(){return [];}};
  const job = {id:'scan',status:'review',stage:'poses',handheld:{review_gate:'component',
    mask_revision:'mask',result_revision:null,selection_required:{revision:'candidate-pose',
      reason:'Choose a component after the split.',components:[{id:7,frames:2},{id:8,frames:2}]}}};
  renderHandheldReview(main,job);
  assert.ok(main.innerHTML.includes('id="hhComponent"'));
  assert.ok(main.innerHTML.includes('Component 7'));
  assert.ok(main.innerHTML.includes('Component 8'));
  assert.ok(main.innerHTML.includes('Choose a component after the split.'));
  assert.ok(!main.innerHTML.includes('id="hhConfirm"'));
  document.getElementById('hhComponent').value='8';
  await document.getElementById('hhChooseComponent').onclick();
  assert.deepEqual(requests, [['/api/jobs/scan/component',{component:8,expected_revision:'candidate-pose'}]]);
})().catch(e=>{console.error(e);process.exitCode=1;});
""")


def test_review_image_layout_and_label_seed_clicks():
    run_js("""
(async () => {
  const requests=[];
  globalThis.fetch=async(url,options)=>{requests.push(JSON.parse(options.body));return {ok:true,status:200,text:async()=>'{}'};};
  renderJob=async()=>{};
  document.createElement=()=>({style:{}});
  const image={naturalWidth:8,naturalHeight:4,complete:false,style:{}};
  const frame={dataset:{hhFrame:'0'},style:{},classList:{add(){}},
    querySelector(){return image;},querySelectorAll(){return [];},appendChild(){},
    getBoundingClientRect(){return {left:0,top:0,width:200,height:400};}};
  const modes=['object','occluder','background','seed'].map(mode=>({dataset:{hhMode:mode},classList:{toggle(){}},setAttribute(){}}));
  const main={innerHTML:'',querySelectorAll(selector){return selector === '[data-hh-frame]' ? [frame] : modes;}};
  renderHandheldReview(main,{id:'scan',stage:'review',handheld:{mask_revision:'shown-mask',review:[{id:4,name:'f_000004.jpg',rotate_cw:90,kind:'seed'}]}});
  assert.equal(document.getElementById('hhConfirm').disabled,true);
  image.onload();
  assert.equal(document.getElementById('hhConfirm').disabled,false);
  assert.equal(frame.style.aspectRatio,'4 / 8');
  assert.equal(image.style.width,'200%'); assert.equal(image.style.height,'50%');
  assert.equal(image.style.transform,'translate(-50%, -50%) rotate(90deg)');
  image.onerror(); assert.equal(document.getElementById('hhConfirm').disabled,true);
  image.onload(); assert.equal(document.getElementById('hhConfirm').disabled,false);
  for (const button of modes.slice(0,3)) {
    button.onclick(); frame.onclick({clientX:50,clientY:100});
  }
  assert.equal(document.getElementById('hhConfirm').disabled,true);
  await document.getElementById('hhPoints').onclick();
  assert.deepEqual(requests.at(-1),{action:'points',gate:'review',space:'native_norm',expected_revision:'shown-mask',
    points:{'4':[[.25,.75,'object'],[.25,.75,'occluder'],[.25,.75,'background']]}});
  modes[3].onclick(); frame.onclick({clientX:150,clientY:300});
  document.getElementById('hhSeed').onclick(); await new Promise(setImmediate);
  assert.deepEqual(requests.at(-1),{action:'seed',gate:'review',space:'native_norm',expected_revision:'shown-mask',frame_id:4,nx:.75,ny:.25});
})().catch(e=>{console.error(e);process.exitCode=1;});
""")
