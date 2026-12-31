import sys,os,json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
R0=os.path.expanduser("~/rl_live/sim2real_20261105/S2"); sys.path[:0]=[R0+"/code",R0+"/P_place",os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]
os.chdir(R0+"/P_place")
import kin as K, needle3d as N3
from rig import TCP_MM,FX,CX,CY,FB
from calib import rotation_from_affine,cam2ecm_mm
L=json.load(open("learned.json")); cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); Rc=rotation_from_affine(M); SUJ=np.array(cal["frozen"]["suj_psm1"]); disp=np.load("t1/padcomp/fs_disp.npy")
s=N3.site(json.load(open("t1/m/measure.json"))["stickers"]); B=np.c_[s["u"],s["m"],s["n"]]; g=json.load(open("t1/grip.json")); Rt=Rc.T@B@np.array(L["R_site_tool"])@np.array(g["R_delta"]); so=L["site"]; So=np.c_[so["u"],np.cross(so["n"],so["u"]),so["n"]]
tip_t=s["e"]+B@(So.T@(np.array(L["tip_cam_rough"])-np.array(so["e"]))); p_t=np.array(g["tip_tool_mm"])*1e-3; goal=cam2ecm_mm(tip_t+8*s["n"],M)*1e-3
def uv(p): X=np.r_[p*1e3,1]@M; return FX*X[0]/X[2]+CX,FX*X[1]/X[2]+CY,X[2]
lo=K.QMIN+np.r_[np.radians([3,3]),0.005,np.radians([3,3,3])]; hi=K.QMAX-np.r_[np.radians([3,3]),0.005,np.radians([3,3,3])]
q0=np.r_[-1.3315,-0.2832,0.1568,np.radians([-30,-77,77])]
def solve(vmax,umin=20,seed=None):
    best=None
    def f(q,w=1.0):
        T=K.fk_ecm(q,SUJ); h=uv(T[:3,3]); return np.r_[((T[:3,3]+T[:3,:3]@p_t)-goal)*1e3*20,Ro.from_matrix(Rt.T@T[:3,:3]).as_rotvec()*57.3,max(0,h[1]-vmax)*5,max(0,umin-h[0])*5,max(0,h[0]-1280)*5]
    for r0 in np.radians(np.arange(-240,241,40)):
        for p0 in np.radians([-60,0,60]):
            for y0 in np.radians([-60,0,60]):
                r=least_squares(f,np.clip(np.r_[q0[:3],r0,p0,y0],lo,hi),bounds=(lo,hi),max_nfev=200); T=K.fk_ecm(r.x,SUJ); h=uv(T[:3,3])
                if np.linalg.norm(T[:3,3]+T[:3,:3]@p_t-goal)*1e3>0.3 or h[1]>vmax+15 or h[0]<umin-15: continue
                er=np.degrees(Ro.from_matrix(Rt.T@T[:3,:3]).magnitude())
                if best is None or er<best[0]: best=(er,r.x,h)
    return best
for vm in (1200,1100,1015):
    b=solve(vm)
    if b is None: print('vmax',vm,'none'); continue
    er,q,h=b; T=K.fk_ecm(q,SUJ); print('vmax %d: angle off %.1f deg; q %.4f %.4f %.2f wrist %s; hinge (%.0f,%.0f) Z %.0f; jaw tip (%.0f,%.0f); needle tip (%.0f,%.0f) ; margins %s'%(vm,er,q[0],q[1],q[2]*1e3,np.round(np.degrees(q[3:]),1).tolist(),h[0],h[1],h[2],*uv(T[:3,3]+T[:3,:3]@(TCP_MM*1e-3))[:2],*uv(T[:3,3]+T[:3,:3]@p_t)[:2],np.round(K.margins(q),1).tolist()))
