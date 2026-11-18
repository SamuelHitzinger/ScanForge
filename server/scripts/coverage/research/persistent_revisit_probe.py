"""Probe past-only full-duration appearance revisits, without using reference poses for matching."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from proto_obj6 import lift, load_reference, rotation_deg


def main(args):
    cv2.setNumThreads(1)
    meta = json.loads((args.data / "frames.json").read_text())
    raw = np.memmap(args.data / "sensor.bin", dtype=np.uint8, mode="r")
    w,h = meta["size"]; K = np.array(meta["K_rgb"]).reshape(3,3); inv = np.linalg.inv(K)
    sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=.004, edgeThreshold=12)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    keys, links = [], []
    last=-np.inf
    for row in meta["frames"]:
        if "depth_size" not in row or row["time"]-last < args.interval: continue
        last=row["time"]; o=row["offset"]
        image=np.array(raw[o:o+w*h]).reshape(h,w); mask=np.array(raw[o+w*h:o+2*w*h]).reshape(h,w)
        eroded=cv2.erode(mask,np.ones((7,7),np.uint8)); kp=sift.detect(image,eroded)
        kp=sorted(kp,key=lambda k:(-k.response,k.pt[1],k.pt[0],k.angle))[:500]
        kp,des=sift.compute(image,kp)
        if des is None: continue
        xy=np.array([k.pt for k in kp],np.float32)
        dw,dh=row["depth_size"]; depth=np.frombuffer(raw,dtype='<f4',offset=o+2*w*h,count=dw*dh).reshape(dh,dw)
        kd=np.array(row['K_depth']).reshape(3,3); xyz=lift(xy,depth,kd,inv)
        good=np.isfinite(xyz).all(1);xy,xyz,des=xy[good],xyz[good],des[good]
        current=dict(id=row['id'],time=row['time'],xy=xy,xyz=xyz,des=des)
        options=[]
        for old in keys:
            if row['time']-old['time']<args.minimum_age or min(len(des),len(old['des']))<12: continue
            forward=matcher.knnMatch(des,old['des'],k=2); backward=matcher.match(old['des'],des)
            mutual={m.queryIdx:m.trainIdx for m in backward}
            matches=[(a.queryIdx,a.trainIdx) for a,b in forward if a.distance<.75*b.distance and mutual[a.trainIdx]==a.queryIdx]
            if len(matches)<12:continue
            ii,jj=np.array(matches).T
            A=old['xyz'][jj];B=xyz[ii]
            ok,r,t,inliers=cv2.solvePnPRansac(A,xy[ii],K,None,iterationsCount=300,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if not ok or inliers is None or len(inliers)<12:continue
            selected=inliers[:,0];R=cv2.Rodrigues(r)[0];fit=A@R.T+t.ravel()
            errors=np.linalg.norm(fit-B,axis=1)
            selected=selected[errors[selected]<.015]
            if len(selected)<12 or len(selected)<.5*len(matches):continue
            ok,r,t=cv2.solvePnP(A[selected],xy[ii[selected]],K,None,r,t,True,flags=cv2.SOLVEPNP_ITERATIVE)
            R=cv2.Rodrigues(r)[0];T=np.eye(4);T[:3,:3]=R;T[:3,3]=t.ravel()
            errors=np.linalg.norm(A@R.T+t.ravel()-B,axis=1)
            reproj=cv2.projectPoints(A[selected],r,t,K,None)[0].reshape(-1,2)
            pixel=np.linalg.norm(reproj-xy[ii[selected]],axis=1)
            valid=(pixel<=1.5)&(errors[selected]<.015)
            selected=selected[valid];pixel=pixel[valid]
            if len(selected)<12 or len(selected)<.5*len(matches):continue
            if min(np.linalg.svd(points-points.mean(0),compute_uv=False)[1]/np.sqrt(len(points)) for points in (A[selected],B[selected]))<.004:continue
            link=dict(a=old['id'],b=row['id'],dt_s=row['time']-old['time'],inliers=len(selected),
                      median_px=float(np.median(pixel)),median_depth_mm=float(1000*np.median(errors[selected])),T_BA=T.tolist(),anchor=A[selected].mean(0).tolist())
            options.append(link)
        links.extend(sorted(options,key=lambda r:-r['inliers'])[:4])
        # Preserve the full scan's first anchors, unlike a dense FIFO bank.
        if len(keys)<300: keys.append(current)
    if args.reference.suffix=='.json':
        reference={int(r['id']):np.array(r['T_CO']).reshape(4,4) for r in json.loads(args.reference.read_text())['frames']}
    else:reference=load_reference(args.reference,{r['id'] for r in meta['frames']})
    for link in links:
        a,b=link['a'],link['b']
        if a in reference and b in reference:
            truth=reference[b]@np.linalg.inv(reference[a]);fit=np.array(link['T_BA'])
            link['rotation_error_deg']=rotation_deg(fit[:3,:3]@truth[:3,:3].T)
            link['translation_error_mm']=float(1000*np.linalg.norm(fit[:3,3]-truth[:3,3]))
    payload=dict(keys=len(keys),key_ids=[k['id'] for k in keys],links=links,interval_s=args.interval,scope='full-duration prior-only SIFT; references opened only for scoring')
    args.output.write_text(json.dumps(payload,indent=2))
    print(json.dumps(dict(keys=len(keys),links=len(links),long_links=sum(l['dt_s']>30 for l in links),
                         scored=sum('rotation_error_deg' in l for l in links),
                         median_rotation_error_deg=np.median([l['rotation_error_deg'] for l in links if 'rotation_error_deg' in l]) if any('rotation_error_deg' in l for l in links) else None)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('reference',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--interval',type=float,default=.8)
    p.add_argument('--minimum-age',type=float,default=2)
    main(p.parse_args())
