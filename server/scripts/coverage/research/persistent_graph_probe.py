"""Replay full-duration loop constraints causally; score references only afterward."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from proto_obj6 import load_reference, score_pose
from rgbd_pose_graph import PoseLink, optimize_pose_graph
from historical_keyframe_ba import apply_interpolated_corrections


def main(args):
    rows=[json.loads(line) for line in args.telemetry.read_text().splitlines()]
    original={r['id']:np.array(r['T_CO']).reshape(4,4) for r in rows if 'T_CO' in r}
    times={r['id']:r['time'] for r in rows};revisits=json.loads(args.links.read_text());loops=revisits['links']
    forced=set(revisits.get('key_ids', []))
    if not forced:
        raise ValueError('Revisit file must contain causally admitted key_ids')
    anchors={}
    if args.anchors:
        meta=json.loads((args.anchors/'frames.json').read_text());w,h=meta['size']
        raw=np.memmap(args.anchors/'sensor.bin',dtype=np.uint8,mode='r')
        for row in meta['frames']:
            if 'depth_size' not in row:continue
            dw,dh=row['depth_size'];k=np.array(row['K_depth']).reshape(3,3)
            z=np.frombuffer(raw,dtype='<f4',offset=row['offset']+2*w*h,count=dw*dh).reshape(dh,dw)
            yy,xx=np.where(np.isfinite(z)&(z>.1)&(z<.6))
            if len(xx): anchors[row['id']]=np.median(np.c_[(xx-k[0,2])/k[0,0]*z[yy,xx],(yy-k[1,2])/k[1,1]*z[yy,xx],z[yy,xx]],axis=0)
    ids=[]; previous=-np.inf
    for i in original:
        if i in forced:
            ids.append(i);previous=times[i]
    index={fid:i for i,fid in enumerate(ids)}
    links=[];poses=[];odometry=[];events=[];corrected=dict(original)
    for k,fid in enumerate(ids):
        correction=np.linalg.inv(odometry[-1])@poses[-1] if odometry else np.eye(4)
        poses.append(original[fid]@correction);odometry.append(original[fid])
        if k:links.append(PoseLink(k-1,k,odometry[-1]@np.linalg.inv(odometry[-2]),.05,args.translation_sigma,anchors.get(ids[k-1])))
        new=[r for r in loops if r['b']==fid]
        if args.best_only and new:new=[max(new,key=lambda r:r['inliers'])]
        for loop in new: links.append(PoseLink(index[loop['a']],k,np.array(loop['T_BA']),.025,args.translation_sigma,np.array(loop['anchor']) if args.anchors and 'anchor' in loop else anchors.get(loop['a'])))
        if new:
            refined,stats=optimize_pose_graph(poses,links,max_evaluations=70)
            if stats['accepted']:poses=list(refined)
            events.append(dict(id=fid,available_at=times[fid],**stats))
    corrected=apply_interpolated_corrections(np.array([times[i] for i in ids]),np.array(odometry),np.array(poses),times,original)
    reference=load_reference(args.reference,set(original))
    scores={name:score_pose(reference,values,times,(min(times.values()),max(times.values()))) for name,values in [('original',original),('corrected',corrected)]}
    np.savez_compressed(args.output.with_suffix('.npz'),frame_ids=list(corrected),graph_final_T_CO=np.array(list(corrected.values())),measurement_times_s=[times[i] for i in corrected])
    args.output.write_text(json.dumps(dict(scores=scores,events=events,scope='causal graph events, final reintegrated map'),indent=2))
    print(json.dumps(scores,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['telemetry','links','reference','output']:p.add_argument(arg,type=Path)
    p.add_argument('--anchors',type=Path)
    p.add_argument('--translation-sigma',type=float,default=.015)
    p.add_argument('--best-only',action='store_true')
    main(p.parse_args())
