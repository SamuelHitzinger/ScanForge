"""Replay the shipped Swift graph with the shipped C++ frontend's causal key journal."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from proto_obj6 import load_reference, score_pose


def linux_path(path):
    p = Path(path).resolve().as_posix()
    return '/mnt/' + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ':' else p


def main(args):
    rows = [json.loads(line) for line in args.telemetry.read_text().splitlines() if line]
    rows = [r for r in rows if 'T_CO' in r]
    keys = [json.loads(line) for line in args.features.read_text().splitlines() if line]
    keyed = {r['id']: r for r in keys}
    if len(keyed) != len(keys): raise ValueError('Duplicate feature timestamps')
    inputs = []
    for row in rows:
        entry = {k: row[k] for k in ('id','time','T_CO')}
        key = keyed.get(row['id'])
        if key:
            if abs(key['time']-row['time']) > 1e-6: raise ValueError('Feature/pose timestamp mismatch')
            entry['centroid'] = key['centroid']
            if key.get('match'):
                link = key['match']
                source = keyed[link['a']]
                if source['time'] >= key['time'] or link['b'] != row['id']: raise ValueError('Noncausal constraint')
                entry['loop'] = dict(link, source_time=source['time'])
        inputs.append(entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    input_path = args.output.with_suffix('.input.json')
    input_path.write_text(json.dumps(inputs))
    if sys.platform == 'win32':
        command = ['wsl','-d','Ubuntu','--exec','env',
            'LD_LIBRARY_PATH=/tmp/scanforge-swift.ULVZzY/runtime/usr/lib/x86_64-linux-gnu:/tmp/scanforge-swift.ULVZzY/runtime/lib/x86_64-linux-gnu',
            args.binary, linux_path(input_path), linux_path(args.output)]
    else: command = [args.binary, str(input_path), str(args.output)]
    subprocess.run(command, check=True)
    output = json.loads(args.output.read_text()); frames = output['frames']
    ids = [r['id'] for r in frames]; times = {r['id']:r['time'] for r in frames}
    poses = {name: {r['id']:np.array(r[name]).reshape(4,4) for r in frames}
             for name in ('online_T_CO','graph_final_T_CO')}
    poses['original'] = {r['id']:np.array(r['T_CO']).reshape(4,4) for r in inputs}
    np.savez_compressed(args.output.with_suffix('.npz'),frame_ids=ids,measurement_times_s=[times[i] for i in ids],
                        **{k:np.array([v[i] for i in ids]) for k,v in poses.items() if k!='original'})
    # Independent reference is opened only after production estimation finishes.
    if args.reference.suffix == '.json':
        truth=json.loads(args.reference.read_text())
        reference={r['id']:np.array(r['T_CO']).reshape(4,4) for r in truth['frames'] if r['id'] in times}
    else: reference=load_reference(args.reference,set(ids))
    summary=dict(scores={name:score_pose(reference,p,times,(min(times.values()),max(times.values()))) for name,p in poses.items()},
                 accepted_loops=output['accepted_loops'],rejected_loops=output['rejected_loops'],
                 graph_max_ms=max(e['processing_ms'] for e in output['events']),
                 inputs_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.telemetry,args.features)})
    args.output.with_suffix('.scores.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['telemetry','features','reference','output']:p.add_argument(key,type=Path)
    p.add_argument('--binary',default='/tmp/scanforge-object-graph')
    main(p.parse_args())
