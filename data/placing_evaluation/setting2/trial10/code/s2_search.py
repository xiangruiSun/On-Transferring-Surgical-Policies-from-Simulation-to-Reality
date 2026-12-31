import sys,os,json,numpy as np
from scipy.optimize import least_squares
R0=os.path.expanduser("~/rl_live/sim2real_20261105/S2"); sys.path[:0]=[R0+"/code",os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]; os.chdir(R0+"/P_place")
import kin as K
from calib import cam2ecm_mm
from rig import TCP_MM
FX,CX,CY=1860.724932,690.538345,576.803638; FB=FX*5.4476353950418295
cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); SUJ=np.array(cal["frozen"]["suj_psm1"]); pad=json.load(open(R0+"/D_pad/pad.json")); nP=np.array(pad["normal"]); dP=pad["d"]+pad["margin_mm"]*1e-3
disp=np.load("t1/padcomp/fs_disp.npy"); st=json.load(open("../C_r6cal/pre3/state.json")); q0=np.array(st["js"][:6]); Tg=K.fk_ecm(q0,SUJ)
UVD=np.array(json.load(open(sys.argv[1])),float); Z=FB/UVD[:,2]; X=np.c_[(UVD[:,0]-CX)*Z/FX,(UVD[:,1]-CY)*Z/FX,Z]
Pt=np.array([Tg[:3,:3].T@(cam2ecm_mm(x,M)*1e-3-Tg[:3,3]) for x in X]); c=Pt.mean(0); nt=np.linalg.svd(Pt-c)[2][2]
def uv(P): P=np.atleast_2d(P); Y=np.c_[P*1e3,np.ones(len(P))]@M; return FX*Y[:,0]/Y[:,2]+CX,FX*Y[:,1]/Y[:,2]+CY,Y[:,2]
tu,tv,hmin=float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); Zt=FB/np.median(disp[int(tv)-5:int(tv)+6,int(tu)-5:int(tu)+6]); Zc=Zt-hmin
g=cam2ecm_mm(np.array([(tu-CX)*Zc/FX,(tv-CY)*Zc/FX,Zc]),M)*1e-3; print('tissue Z at target %.1f, needle centre Z %.1f'%(Zt,Zc))
Tb=K.fk_ecm(q0,SUJ); nb=Tb[:3,:3]@nt; res=[]
for r in range(-200,201,20):
  for p in range(-60,61,10):
    for y in range(-70,71,10):
      wr=np.radians([r,p,y]); s=least_squares(lambda x:(K.fk_ecm(np.r_[x,wr],SUJ)[:3,:3]@c+K.fk_ecm(np.r_[x,wr],SUJ)[:3,3]-g)*1e3,q0[:3],bounds=(K.QMIN[:3]+[0.05,0.05,0.01],K.QMAX[:3]-[0.05,0.05,0.01]))
      q=np.r_[s.x,wr]; T=K.fk_ecm(q,SUJ)
      if np.linalg.norm(T[:3,:3]@c+T[:3,3]-g)>1e-4: continue
      m=K.margins(q)
      if m[3:].min()<8 or m[:2].min()<6 or m[2]<5: continue
      P=(T[:3,:3]@Pt.T).T+T[:3,3]; tilt=np.degrees(np.arccos(min(1,abs((T[:3,:3]@nt)@nP))))
      if tilt>18: continue
      Q=np.vstack([P,T[:3,3],T[:3,3]+T[:3,:3]@(TCP_MM*1e-3)]); u,v,z=uv(Q); d=FB/z
      if (u-d).min()<30 or u.max()>1270 or v.min()<30 or v.max()>990: continue
      pts=[T[:3,3]+T[:3,:3]@(TCP_MM*1e-3*f) for f in np.linspace(0,1.15,24)]+list(P); uu,vv,zz=uv(np.array(pts)); ok=(uu>=0)&(uu<1300)&(vv>=0)&(vv<1024)
      cl=(FB/disp[vv[ok].astype(int),uu[ok].astype(int)]-zz[ok]).min()
      if cl<6: continue
      dw=np.degrees(np.abs(np.radians([r,p,y])-q0[3:])); res.append((tilt,cl,r,p,y,q,u[-2],v[-2],u[-1],v[-1],dw.max()))
res.sort(key=lambda x:x[0]); print(len(res),'candidates (showing those with wrist >= 30 deg from the calibration wrist)')
n=0
for t,cl,r,p,y,q,a,b,e,f,dw in res:
    if dw<30: continue
    print("%.4f %.4f %.2f %d %d %d | tilt %.0f clear %.1f hinge(%.0f,%.0f) jawtip(%.0f,%.0f) margins %s"%(q[0],q[1],q[2]*1e3,r,p,y,t,cl,a,b,e,f,np.round(K.margins(q),0).tolist())); n+=1
    if n>=8: break
