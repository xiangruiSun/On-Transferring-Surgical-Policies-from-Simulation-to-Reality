import sys,os,json,numpy as np
R0=os.path.expanduser("~/rl_live/sim2real_20261105/S3"); sys.path[:0]=[R0+"/code",os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]
import kin as K
from calib import rotation_from_affine
from scipy.spatial.transform import Rotation as Ro
cal=json.load(open(R0+"/C_r6cal/calibration_tcp.json")); M=np.array(cal["M"]); SUJ=np.array(cal["frozen"]["suj_psm1"]); Rc=rotation_from_affine(M)
L=[json.loads(l) for l in open(R0+'/P_place/t1/br_dry/log.jsonl')]; q1=np.array([x for x in L if x['ev']=='plan'][-1]['q1'])
q0=np.array(json.load(open(sys.argv[1]))['q'][:6])
Rcam=Rc@(K.fk_ecm(q1,SUJ)[:3,:3]@K.fk_ecm(q0,SUJ)[:3,:3].T)@Rc.T; rv=Ro.from_matrix(Rcam).as_rotvec(); a=np.degrees(np.linalg.norm(rv)); ax=rv/np.linalg.norm(rv)
print('%.1f %.4f %.4f %.4f'%(a,*ax))
