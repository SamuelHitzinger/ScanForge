// Functional catalog UI checks with a small DOM/fetch harness; no browser or server required.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

async function setup({inspector = false, unauthorized = false} = {}) {
  const elements = {};
  for (const id of ['filter','summary','error','captures','refresh']) elements[id] = {value:'', textContent:'', innerHTML:''};
  const calls = [];
  const captures = [
    {id:'ref-a', capture_id:'a', object_id:'obj-a', number:1, name:'Mug <script>oops</script>', status:'failed', progress:0.4,
      stage_text:'Mesh', warnings:['<img onerror=bad()>'], error:'failed <unsafe>', capture_mode:'static_object_walkaround', quality:'max',
      storage:'jobs/ref-a', source_sha256:'abc', assets:['upload/a/source.zip','mvs/scene_textured.obj']},
    {id:'ref-b', capture_id:'b', object_id:'obj-b', number:2, name:'Next', status:'uploading', progress:0, warnings:[], assets:[]}
  ];
  const context = {
    document: {hidden:true, getElementById:id=>elements[id], addEventListener:()=>{}},
    fetch: async (url, options={}) => {
      calls.push([url, options]);
      if (unauthorized) return {ok:false, status:401, json:async()=>({detail:'not paired'})};
      return {ok:true, json:async()=>url==='/api/me' ? {inspector_only:inspector} : url==='/api/reference' ?
        {captures, counts:{uploading:1,failed:1},free_bytes:10*1024**3} : {ok:true}};
    },
    setTimeout:()=>1, clearTimeout:()=>{},
  };
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.resolve(__dirname,'../../web/references.js'),'utf8'),context);
  await new Promise(resolve=>setImmediate(resolve));
  return {elements, calls, captures};
}

test('catalog shows retained assets, escapes content, filters and retries failure', async()=>{
  const {elements, calls} = await setup();
  const html = elements.captures.innerHTML;
  assert.match(html,/Mug &lt;script&gt;/);
  assert.doesNotMatch(html,/<script>oops/);
  assert.match(html,/mvs\/scene_textured.obj/);
  assert.match(html,/data-retry="ref-a"/);
  assert.match(elements.summary.textContent,/10.0 GiB/);
  elements.filter.value='uploading'; elements.filter.onchange();
  assert.match(elements.captures.innerHTML,/Next/);
  assert.doesNotMatch(elements.captures.innerHTML,/Mug/);
  const button = {dataset:{retry:'ref-a'},disabled:false};
  await elements.captures.onclick({target:{closest:()=>button}});
  assert(calls.some(([url, opts])=>url==='/api/jobs/ref-a/retry' && opts.method==='POST'));
});

test('inspector remains read-only and auth failure is visible', async()=>{
  const {elements} = await setup({inspector:true});
  assert.doesNotMatch(elements.captures.innerHTML,/data-retry=/);
  assert.match(elements.summary.textContent,/read-only/);
  const {elements:unpaired} = await setup({unauthorized:true});
  assert.match(unpaired.error.textContent,/Pair through/);
});
