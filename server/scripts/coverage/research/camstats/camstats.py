"""Per-recording camera behaviour stats (read-only). Run with the server venv python; writes summary.md next to itself."""
import json, glob, os
import numpy as np

JOBS = 'C:/Users/samue/ScanForgeServer/data/jobs/'
OUT = os.path.dirname(os.path.abspath(__file__))


def q(a, p):
    a = [x for x in a if x is not None]
    return float(np.percentile(a, p)) if a else None


def f(x, n=3):
    if x is None:
        return '-'
    return format(x, '.%dg' % n) if isinstance(x, float) else str(x)


def const(a, tol):
    a = [x for x in a if x is not None]
    if not a:
        return 'n/a'
    r = max(a) - min(a)
    return ('const' if r <= tol else 'VARIES') + ' (range %.4g)' % r


def g(rs, k):
    return [r.get(k) for r in rs if isinstance(r.get(k), (int, float))]


R = []
for j in sorted(glob.glob(JOBS + '*/')):
    d = glob.glob(j + 'bundle/*/')[0]
    m = json.load(open(d + 'manifest.json'))
    fr = [json.loads(x) for x in open(d + 'frames.jsonl')]
    fmt = m['rgb_format']
    lk = fmt['locks']
    cs = m.get('camera_setup', {})
    scan = next(p for p in m['phases'] if p['name'] == 'scan')
    t_lock = lk['t_locked']
    post = [r for r in fr if 't_rgb' in r and r['t_rgb'] >= t_lock]
    sc = [r for r in post if scan['t0'] <= r['t_rgb'] <= scan['t1']]
    exp = g(sc, 'sample_exposure_s') or g(sc, 'exposure_s')
    iso = g(sc, 'observed_iso') or g(sc, 'iso')
    lens = g(sc, 'lens_position')
    fx = [r['K'][0] for r in sc if r.get('K')]
    fy = [r['K'][4] for r in sc if r.get('K')]
    wb = [r['wb_gains_observed'] for r in sc if r.get('wb_gains_observed')]
    wbr = max(max(w[i] for w in wb) - min(w[i] for w in wb) for i in (0, 2)) if wb else None
    corr = float(np.corrcoef(fx, lens)[0, 1]) if len(set(fx)) > 1 and len(set(lens)) > 1 else None
    luma = g(sc, 'roi_luma_mean_code')
    dk = g(sc, 'roi_dark_fraction')
    br = g(sc, 'roi_bright_fraction')
    off = g(sc, 'exposure_target_offset')
    z = [r['roi_depth']['median_z_m'] for r in sc if isinstance(r.get('roi_depth'), dict) and r['roi_depth'].get('median_z_m')]
    flow = g(sc, 'roi_flow_px_per_s')
    col = next((r['color'] for r in fr if r.get('color')), None) or {}
    st = m['stats']
    dur = st['duration_s']
    drops = (st.get('rgb_source_dropped') or 0) + (st.get('rgb_writer_dropped') or 0)
    rf = cs.get('selected_rgb_format') or {}
    R.append(dict(
        job=os.path.basename(j.rstrip('/\\')), date=m['created'][:10], build=m['app']['build'],
        workflow=m.get('workflow') or 'n/a', policy=cs.get('exposure_policy') or 'fixed30ms(b12)',
        res='%sx%s' % (fmt['width'], fmt['height']), n=len(sc),
        exp=(q(exp, 50), q(exp, 10), q(exp, 90)), iso=(q(iso, 50), q(iso, 10), q(iso, 90)),
        exp_const=const(exp, 1e-5), iso_const=const(iso, 0.5), iso_lock=lk['iso'],
        lens=lens[0] if lens else None, lens_const=const(lens, 1e-6), fx_const=const(fx, 1e-3),
        fx_med=float(np.median(fx)), fx_rng=(min(fx), max(fx)), corr=corr,
        wb_lock=lk.get('wb_gains'), wbr=wbr,
        cspace=cs.get('active_color_space'), prim=col.get('primaries'), trans=col.get('transfer'),
        matrix=col.get('ycbcr_matrix'), rng=col.get('range'),
        luma=(q(luma, 50), q(luma, 5), q(luma, 95)), dark=(float(np.mean(dk)) if dk else None, max(dk) if dk else None),
        bright=(float(np.mean(br)) if br else None, max(br) if br else None),
        off=q(off, 50), z=(q(z, 50), q(z, 5), q(z, 95)) if z else None,
        mfd=cs.get('minimum_focus_distance_mm'), fps=st['rgb_frames'] / dur, drops=drops,
        thermal=st.get('thermal_max'), warn=sum(1 for r in sc if r.get('exposure_warning')),
        flow=q(flow, 50), maxiso=rf.get('max_iso'), minexp=rf.get('min_exposure_s'),
        k=q(iso, 50) * q(exp, 50),
    ))

L = ['# Camera behaviour in real scan recordings (7 rear-LiDAR jobs on disk, iPhone17,2, iOS 26.6.2)', '',
     'Stats over the scan phase after the exposure lock (t_rgb >= locks.t_locked, inside the "scan" phase). '
     'ISO = observed_iso (device readback, float) if recorded, else per-frame `iso`; exposure = sample EXIF.', '',
     '| job | date | build | workflow | exposure policy | res | scan frames | exposure s med (p10-p90) | ISO med (p10-p90) | ISO at lock | fps / drops | thermal |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in R:
    L.append('| %s | %s | %s | %s | %s | %s | %d | %.5f (%.5f-%.5f) | %.0f (%.0f-%.0f) | %.0f | %.2f / %d | %s |' % (
        r['job'], r['date'], r['build'], r['workflow'], r['policy'], r['res'], r['n'], *r['exp'], *r['iso'],
        r['iso_lock'], r['fps'], r['drops'], r['thermal']))
L += ['', '| job | exposure const? | ISO const? | lens_position | lens const? | fx median px | fx range px | fx const? | corr(fx, lens) in scan | WB gains at lock | WB range (R,B) after lock |',
      '|---|---|---|---|---|---|---|---|---|---|---|']
for r in R:
    wbr = 'not recorded' if r['wbr'] is None else '%.4g' % r['wbr']
    L.append('| %s | %s | %s | %s | %s | %.2f | %.2f-%.2f | %s | %s | %s | %s |' % (
        r['job'], r['exp_const'], r['iso_const'], f(r['lens'], 4), r['lens_const'], r['fx_med'], *r['fx_rng'],
        r['fx_const'], f(r['corr']), r['wb_lock'], wbr))
L += ['', '| job | colour space | primaries / transfer / matrix / range | ROI luma code med (p5-p95) | dark frac mean (max) | bright frac mean (max) | target offset med | ROI depth m med (p5-p95) | min focus mm | ROI flow px/s med | exposure_warning frames | format max ISO | format min exp s |',
      '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in R:
    lm, dk, br, z = r['luma'], r['dark'], r['bright'], r['z']
    L.append('| %s | %s | %s / %s / %s / %s | %s | %s | %s | %s | %s | %s | %s | %d | %s | %s |' % (
        r['job'], f(r['cspace']), f(r['prim']), f(r['trans']), f(r['matrix']), f(r['rng']),
        '-' if lm[0] is None else '%.0f (%.0f-%.0f)' % lm,
        '-' if dk[0] is None else '%.4f (%.3f)' % dk, '-' if br[0] is None else '%.4f (%.3f)' % br,
        f(r['off']), '-' if z is None else '%.2f (%.2f-%.2f)' % z, f(r['mfd']), f(r['flow'], 4), r['warn'],
        f(r['maxiso']), f(r['minexp'])))
L += ['', '## Headroom: ISO if the shutter is shortened (ISO x exposure held constant; ignores the ISO cap)', '',
      '| job | ISO x exposure | ISO at 8 ms | ISO at 4 ms | ISO at 2 ms | 4 ms ISO as share of max ISO 5184 |', '|---|---|---|---|---|---|']
for r in R:
    k = r['k']
    L.append('| %s | %.2f | %.0f | %.0f | %.0f | %.0f%% |' % (r['job'], k, k / 0.008, k / 0.004, k / 0.002, 100 * k / 0.004 / 5184))
open(os.path.join(OUT, 'summary.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
