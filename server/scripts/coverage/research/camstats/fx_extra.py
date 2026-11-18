"""Extra: how fx moves (vs time, lens, pitch) and lens at lock vs in scan. Read-only."""
import json, glob, os
import numpy as np
for j in sorted(glob.glob('C:/Users/samue/ScanForgeServer/data/jobs/*/')):
    d = glob.glob(j + 'bundle/*/')[0]
    m = json.load(open(d + 'manifest.json'))
    fr = [json.loads(x) for x in open(d + 'frames.jsonl')]
    lk = m['rgb_format']['locks']
    scan = next(p for p in m['phases'] if p['name'] == 'scan')
    fr = [r for r in fr if r.get('K')]
    t = np.array([r['t_rgb'] for r in fr]); fx = np.array([r['K'][0] for r in fr])
    lens = np.array([r.get('lens_position', np.nan) for r in fr])
    pre = t < lk['t_locked']; sc = (t >= scan['t0']) & (t <= scan['t1'])
    gz = np.array([r['gravity'][2] if r.get('gravity') else np.nan for r in fr])
    ts = (t[sc] - t[sc][0])
    slope = np.polyfit(ts, fx[sc], 1)[0] * 60
    rd = np.array([(r.get('roi_depth') or {}).get('median_z_m', np.nan) for r in fr])
    ok = sc & ~np.isnan(rd)
    c_z = np.corrcoef(fx[ok], rd[ok])[0, 1] if ok.sum() > 10 else float('nan')
    c_g = np.corrcoef(fx[sc], gz[sc])[0, 1]
    # fx change between consecutive frames: jumps?
    dfx = np.abs(np.diff(fx[sc]))
    # pre-lock
    cp = np.corrcoef(fx[pre], lens[pre])[0, 1] if len(set(lens[pre])) > 1 and pre.sum() > 3 else float('nan')
    print(os.path.basename(j.rstrip('/\\')), 'lock lens %.4f scan lens %.4f' % (lk['lens_position'], np.nanmedian(lens[sc])),
          'pre-lock lens range %.4f-%.4f' % (np.nanmin(lens[pre]), np.nanmax(lens[pre])), 'pre fx range %.2f-%.2f' % (fx[pre].min(), fx[pre].max()),
          'pre corr(fx,lens) %.2f' % cp, '| scan fx slope %.2f px/min, corr(fx,gravity_z) %.2f, corr(fx,roi_z) %.2f, max frame step %.3f, n distinct fx %d' % (slope, c_g, c_z, dfx.max(), len(set(fx[sc]))))
