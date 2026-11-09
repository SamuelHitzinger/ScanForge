"""Run actual web coordinate and upload-fingerprint helpers without a browser/server."""
import subprocess
from pathlib import Path


def test_web_coordinates_fingerprint_and_handheld_only_creation():
    source = (Path(__file__).parents[2] / 'web/app.js').read_text(encoding='utf-8')
    source = source.rstrip().removesuffix('route();')
    script = '''
const assert=require('node:assert/strict');
const crypto=require('node:crypto').webcrypto;
const document={getElementById(){return {};}};
const window={addEventListener(){}};
''' + source + '''
(async()=>{
 assert.deepEqual(reviewPointerToNativeNorm(25,75,{left:0,top:0,width:100,height:100},100,100,0),[.25,.75]);
 for(const angle of [0,90,180,270]){
  const [x,y]=nativeNormToDisplayNorm(.2,.7,angle);
  const [u,v]=reviewPointerToNativeNorm(x*100,y*100,{left:0,top:0,width:100,height:100},100,100,angle);
  assert.ok(Math.abs(u-.2)<1e-12&&Math.abs(v-.7)<1e-12);
 }
 assert.equal(esc('<script>'),'&lt;script&gt;');
 const data=Buffer.from('recording');
 const expected=await sha256(Buffer.concat([data,data,Buffer.from('|9')]));
 assert.equal(await fingerprint(new Blob([data])),expected);
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    result = subprocess.run(['node', '-e', script], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "input_type:'handheld'" in source
    assert 'function renderNew' not in source
    assert '/api/reference' not in source
