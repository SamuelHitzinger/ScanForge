import numpy as np, cv2, sys
from pathlib import Path
import proto, proto_obj
E='C:/Users/samue/ScanForgeServer/data/experiments/recon-20261110'
bp=E+'/jobs/20261110-150300-da36b2/bundle'; rp=E+'/work/build16_stereounifyfinal_20261117/registration.npz'
pp=Path(E+'/jobs/20261110-150300-da36b2/prepared/adda720d48dac20d')
b=proto.Bundle.load(Path(bp)); fr={f['id']:f for f in b.depth_frames()}
z=np.load(rp); sf={int(i):T for i,T,ok in zip(z['frame_ids'],z['T_CO'],z['trusted']) if ok}
ids=sorted(sf)
W,H=proto_obj.W,proto_obj.H
def lift(f, p2, d):
    K=np.array(f['K']).reshape(3,3); ref=f['K_ref']; Kd=b.depth_intrinsics(f,d.shape)
    u=(p2[:,0]+0.5)*ref[0]/W-0.5; v=(p2[:,1]+0.5)*ref[1]/H-0.5
    rx,ry=(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1]
    du=np.round(Kd[0]*rx+Kd[2]).astype(int); dv=np.round(Kd[1]*ry+Kd[3]).astype(int)
    ok=(du>=0)&(du<d.shape[1])&(dv>=0)&(dv<d.shape[0]); zz=np.full(len(p2),np.nan); zz[ok]=d[dv[ok],du[ok]]
    return np.stack([rx*zz,ry*zz,zz],1), du, dv
for k in range(40,52):
    i=ids[k]
    j=ids[k+1]
    if j not in fr: continue
    fi,fj=fr[i],fr[j]
    if fi['seg']!=fj['seg']: continue
    fr_s=proto_obj.decode(Path(bp), fi['seg'])
    gi,gj=fr_s[fi['seg_frame']],fr_s[fj['seg_frame']]
    di,dj=b.depth(fi),b.depth(fj)
    zf=np.load(pp/f'f_{i:06d}.npz'); lab=np.zeros(di.shape,bool); xy=zf['pixel_xy_depth'][zf['labels']==1]; lab[xy[:,1],xy[:,0]]=True
    pts=cv2.goodFeaturesToTrack(gi,300,0.005,5).reshape(-1,2)
    p1,st,_=cv2.calcOpticalFlowPyrLK(gi,gj,pts.astype(np.float32),None,winSize=(21,21),maxLevel=3)
    A,du,dv=lift(fi,pts,di); B,_,_=lift(fj,p1,dj)
    okl=(du>=0)&(du<320)&(dv>=0)&(dv<240); inobj=np.zeros(len(pts),bool); inobj[okl]=lab[dv[okl],du[okl]]
    m=(st[:,0]==1)&np.isfinite(A).all(1)&np.isfinite(B).all(1)&inobj
    # SfM relative motion for j: does it exist? use nearest sfm frame to j
    jj=j
    Ti,Tj=sf[i],sf[jj]  # object->camera
    M=Tj@np.linalg.inv(Ti)
    res=np.linalg.norm(A[m]@M[:3,:3].T+M[:3,3]-B[m],axis=1)
    resI=np.linalg.norm(A[m]-B[m],axis=1)
    rk=proto_obj.ransac_rigid(A[m],B[m])
    ang=np.degrees(np.arccos(np.clip((np.trace(M[:3,:3])-1)/2,-1,1)))
    angr=np.degrees(np.arccos(np.clip((np.trace(rk[0])-1)/2,-1,1))) if rk else None
    print(i,jj,'n',m.sum(),'sfm step deg %.1f'%ang,'resid SfM med mm %.1f'%(1000*np.median(res)),'resid identity %.1f'%(1000*np.median(resI)), 'ransac deg', angr, 'inl', rk[2].sum() if rk else None)
