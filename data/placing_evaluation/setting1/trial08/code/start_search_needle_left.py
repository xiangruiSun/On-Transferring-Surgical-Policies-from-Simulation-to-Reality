import sys, os, json, numpy as np
from scipy.optimize import least_squares
R0 = os.path.expanduser("~/rl_live/sim2real_20261105/S1"); sys.path[:0] = [R0 + "/code", os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]
os.chdir(R0+"/P_place")
import kin as K
from calib import cam2ecm_mm
from rig import TCP_MM
FX, CX, CY = 1860.724932, 690.538345, 576.803638; FB = FX*5.4476353950418295
cal = json.load(open(R0 + "/C_r6cal/calibration_tcp.json")); M = np.array(cal["M"]); SUJ = np.array(cal["frozen"]["suj_psm1"]); pad = json.load(open(R0 + "/D_pad/pad.json")); nP = np.array(pad["normal"]); dP = pad["d"] + pad["margin_mm"]*1e-3
disp=np.load("padcomp/fs_disp.npy")
UVD = np.array([[760,400,146.3],[737,385,146.4],[715,370,146.3],[693,355,149.0],[672,340,150.5],[651,325,152.3],[630,310,155.7],[598,288,173.4],[590,284,171.3],[598,297,176.1],[607,308,177.8],[616,318,181.8],[625,328,181.7],[632,336,182.7]], float)
st = json.load(open("tr3/gview/state.json")); Tg = K.fk_ecm(np.array(st["js"][:6]), SUJ); Z = FB/UVD[:,2]; Xc = np.c_[(UVD[:,0]-CX)*Z/FX,(UVD[:,1]-CY)*Z/FX,Z]
Pt = np.array([Tg[:3,:3].T @ (cam2ecm_mm(x,M)*1e-3 - Tg[:3,3]) for x in Xc]); c=Pt.mean(0); nt=np.linalg.svd(Pt-c)[2][2]
q7=np.r_[-1.43385,-0.62087,0.14499,np.radians([199.98,-60.07,-69.44])]; T7=K.fk_ecm(q7,SUJ)
c7=T7[:3,:3]@c+T7[:3,3]
def uv(p): X=np.c_[np.atleast_2d(p)*1e3,np.ones(len(np.atleast_2d(p)))]@M; return FX*X[:,0]/X[:,2]+CX,FX*X[:,1]/X[:,2]+CY,X[:,2]
d=1e-3; J=np.array([uv(c7+d*e)[0][0]-uv(c7)[0][0] for e in np.eye(3)]); left=-J; left-=(left@nP)*nP; left/=np.linalg.norm(left)
g=c7+0.010*left; print("S7c needle centre uv",np.round([uv(c7)[0][0],uv(c7)[1][0]]),"target uv",np.round([uv(g)[0][0],uv(g)[1][0]]),"height",round((c7@nP+dP)*1e3,1),"tilt S7c",round(np.degrees(np.arccos(min(1,abs((T7[:3,:3]@nt)@nP)))),0))
res=[]
for r in range(-240,241,20):
  for p in range(-70,71,10):
    for y in range(-70,71,10):
      wr=np.radians([r,p,y]); s=least_squares(lambda x:(K.fk_ecm(np.r_[x,wr],SUJ)[:3,:3]@c+K.fk_ecm(np.r_[x,wr],SUJ)[:3,3]-g)*1e3,q7[:3],bounds=(K.QMIN[:3]+[0.05,0.05,0.01],K.QMAX[:3]-[0.05,0.05,0.01]))
      q=np.r_[s.x,wr]; T=K.fk_ecm(q,SUJ)
      if np.linalg.norm(T[:3,:3]@c+T[:3,3]-g)>1e-4: continue
      m=K.margins(q)
      if m[3:].min()<5 or m[:2].min()<5 or m[2]<5: continue
      P=(T[:3,:3]@Pt.T).T+T[:3,3]; hm=(P@nP+dP).min()*1e3; tilt=np.degrees(np.arccos(min(1,abs((T[:3,:3]@nt)@nP))))
      if hm<2: continue
      Q=np.vstack([P,T[:3,3],T[:3,3]+T[:3,:3]@(TCP_MM*1e-3)]); u,v,z=uv(Q)
      if u.min()<80 or u.max()>1220 or v.min()<80 or v.max()>940: continue
      # clearance of jaw line + needle from pad-only depth
      pts=[T[:3,3]+T[:3,:3]@(TCP_MM*1e-3*f) for f in np.linspace(0,1.15,24)]+list(P); uu,vv,zz=uv(np.array(pts))
      cl=min(FB/disp[int(b),int(a)]-w for a,b,w in zip(uu,vv,zz) if 0<=a<1300 and 0<=b<1024)
      res.append((tilt,hm,cl,r,p,y,q,u[-2],v[-2],u[-1],v[-1]))
res.sort(key=lambda x:x[0])
print(len(res),"candidates")
for t,hm,cl,r,p,y,q,a,b,e,f in res[:12]:
    print("%.4f %.4f %.2f %d %d %d | tilt %.0f needle-low %.1f clear %.1f hinge(%.0f,%.0f) jawtip(%.0f,%.0f) margins %s"%(q[0],q[1],q[2]*1e3,r,p,y,t,hm,cl,a,b,e,f,np.round(K.margins(q),0).tolist()))
