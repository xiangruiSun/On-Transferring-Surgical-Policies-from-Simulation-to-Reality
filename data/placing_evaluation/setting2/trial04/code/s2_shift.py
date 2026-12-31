import sys,os,json,numpy as np
from scipy.optimize import least_squares
R0=os.path.expanduser("~/rl_live/sim2real_20261105/S2"); sys.path[:0]=[R0+"/code",os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]; os.chdir(R0+"/P_place")
import kin as K
FX,CX,CY=1860.724932,690.538345,576.803638
cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); SUJ=np.array(cal["frozen"]["suj_psm1"]); n=np.array(json.load(open(R0+"/D_pad/pad.json"))["normal"])
st=json.load(open(R0+"/C_r6cal/pre3/state.json")); q0=np.array(st["js"][:6]); p=K.fk_ecm(q0,SUJ)[:3,3]
def uv(p): X=np.r_[p*1e3,1]@M; return np.array([FX*X[0]/X[2]+CX,FX*X[1]/X[2]+CY,X[2]])
J=np.array([uv(p+1e-3*e)[:2]-uv(p)[:2] for e in np.eye(3)]); Ju=J[:,0]-(J[:,0]@n)*n; Jv=J[:,1]-(J[:,1]@n)*n
du,dv,dh=map(float,sys.argv[1:4]); d=np.linalg.solve(np.vstack([Ju,Jv,n]),[du,dv,dh]); g=p+d*1e-3; s=least_squares(lambda x:(K.fk_ecm(np.r_[x,q0[3:]],SUJ)[:3,3]-g)*1e3,q0[:3]); q=np.r_[s.x,q0[3:]]
print("base q",np.round(q0[:3],4).tolist(),np.round(np.degrees(q0[3:]),2).tolist(),"move mm %.1f; hinge old %s new %s; margins %s"%(np.linalg.norm(d),uv(p).round(0).tolist(),uv(g).round(0).tolist(),K.margins(q).round(1).tolist()))
print("needle tip right px approx",905+du,520+dv,"; jaw far end",770+du,100+dv)
print("NEW q: %.4f %.4f %.2f %.2f %.2f %.2f"%(q[0],q[1],q[2]*1e3,*np.degrees(q[3:])))
