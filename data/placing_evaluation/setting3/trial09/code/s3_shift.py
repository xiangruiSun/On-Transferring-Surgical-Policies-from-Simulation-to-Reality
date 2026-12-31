import sys,os,json,numpy as np
from scipy.optimize import least_squares
R0=os.path.expanduser("~/rl_live/sim2real_20261105/S3"); sys.path[:0]=[R0+"/code",os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]; os.chdir(R0+"/P_place")
import kin as K
FX,CX,CY=1860.724932,690.538345,576.803638
cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); SUJ=np.array(cal["frozen"]["suj_psm1"])
q0=np.array(json.load(open(sys.argv[1]))["js"][:6]); p=K.fk_ecm(q0,SUJ)[:3,3]
def uv(p): X=np.r_[p*1e3,1]@M; return np.array([FX*X[0]/X[2]+CX,FX*X[1]/X[2]+CY,X[2]])
du,dv,dz=map(float,sys.argv[2:5]); z=uv(p)[2]; dc=np.array([du*z/FX,dv*z/FX,dz]); d=dc@np.linalg.inv(M[:3]); g=p+d*1e-3
s=least_squares(lambda x:(K.fk_ecm(np.r_[x,q0[3:]],SUJ)[:3,3]-g)*1e3,q0[:3]); q=np.r_[s.x,q0[3:]]
print("base q",np.round(q0[:3],4).tolist(),np.round(np.degrees(q0[3:]),2).tolist(),"cam move mm",dc.round(1).tolist(),"hinge old",uv(p).round(0).tolist(),"new",uv(K.fk_ecm(q,SUJ)[:3,3]).round(0).tolist(),"margins",K.margins(q).round(1).tolist())
print("NEW q: %.4f %.4f %.2f %.2f %.2f %.2f"%(q[0],q[1],q[2]*1e3,*np.degrees(q[3:])))
