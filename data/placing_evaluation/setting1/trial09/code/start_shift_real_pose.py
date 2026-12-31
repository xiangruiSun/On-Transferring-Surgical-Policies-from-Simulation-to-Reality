import sys, os, json, numpy as np, cv2
from scipy.optimize import least_squares
R0 = os.path.expanduser("~/rl_live/sim2real_20261105/S1"); sys.path[:0] = [R0 + "/code", os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]
os.chdir(R0+"/P_place")
import kin as K
FX, CX, CY = 1860.724932, 690.538345, 576.803638
cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); SUJ=np.array(cal["frozen"]["suj_psm1"]); pad=json.load(open(R0+"/D_pad/pad.json")); n=np.array(pad["normal"])
def uv(p): X=np.r_[p*1e3,1]@M; return np.array([FX*X[0]/X[2]+CX,FX*X[1]/X[2]+CY,X[2]])
def shift(q0,du,dv):
    p=K.fk_ecm(q0,SUJ)[:3,3]; J=np.array([uv(p+1e-3*e)[:2]-uv(p)[:2] for e in np.eye(3)]); Ju=J[:,0]-(J[:,0]@n)*n; Jv=J[:,1]-(J[:,1]@n)*n
    d=np.linalg.solve(np.vstack([Ju,Jv,n]),[du,dv,0]); g=p+d*1e-3; s=least_squares(lambda x:(K.fk_ecm(np.r_[x,q0[3:]],SUJ)[:3,3]-g)*1e3,q0[:3]); q=np.r_[s.x,q0[3:]]
    print("  move %.1f mm, hinge uv new %s, margins %s"%(np.linalg.norm(d),uv(K.fk_ecm(q,SUJ)[:3,3]).round(0).tolist(),K.margins(q).round(1).tolist())); print("  q: %.4f %.4f %.2f %.2f %.2f %.2f"%(q[0],q[1],q[2]*1e3,*np.degrees(q[3:]))); return q
print("A: S9c same wrist, 10 mm image-down (230 px)")
qA=shift(np.r_[-1.5234,-0.4639,0.13417,np.radians([139.8,-10.0,-58.9])],0,230)
print("B: real S7c pose shifted (-150,+235) px")
qB=shift(np.r_[-1.43385,-0.62087,0.14537,np.radians([199.9,-60.1,-69.5])],-150,235)
du,dv=-150,235
pts=np.array([[318,468],[403,452],[520,500],[572,559],[598,643]],float)+[du,dv]; jaw=np.array([[637,695],[273,676],[65,702]],float)+[du,dv]
a=cv2.imread("tr9/start_pose_still/left_rect.png"); b=cv2.imread("tr9/start_pose_still/right_rect.png")
for im,off in ((a,0),(b,125)):
    P=(pts+[off,0]).astype(int); Jw=(jaw+[off,0]).astype(int)
    for i in range(len(P)-1): cv2.line(im,tuple(P[i]),tuple(P[i+1]),(0,255,0),3)
    cv2.circle(im,tuple(P[0]),8,(0,0,255),-1)
    for i in range(len(Jw)-1): cv2.line(im,tuple(Jw[i]),tuple(Jw[i+1]),(0,255,255),3)
print("B needle left cam u %d-%d v %d-%d; jaw tip %s; wrist %s"%(pts[:,0].min(),pts[:,0].max(),pts[:,1].min(),pts[:,1].max(),jaw[0].tolist(),jaw[2].tolist()))
cv2.imwrite(sys.argv[1],np.hstack([a,b]))
