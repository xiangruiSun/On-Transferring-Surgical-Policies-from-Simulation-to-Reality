#!/usr/bin/env python3
"""Read-only: save an 8-frame mean rectified stereo pair + robot state to <dir>/{left_rect,right_rect}.png, state.json. Publishes nothing."""
import json, os, sys, time
import numpy as np, cv2, rclpy
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import Image, JointState, CameraInfo
from geometry_msgs.msg import PoseStamped
out = sys.argv[1]; os.makedirs(out, exist_ok=True); N = 8
JS = {"psm1_js": "/PSM1/measured_js", "psm1_sp": "/PSM1/setpoint_js", "jaw": "/PSM1/jaw/measured_js", "jaw_sp": "/PSM1/jaw/setpoint_js", "ecm_js": "/ECM/measured_js", "suj_psm1_js": "/SUJ/PSM1/measured_js", "suj_ecm_js": "/SUJ/ECM/measured_js"}
CP = {"psm1_cp": "/PSM1/measured_cp", "psm1_local_cp": "/PSM1/local/measured_cp", "ecm_cp": "/ECM/measured_cp", "suj_psm1_cp": "/SUJ/PSM1/measured_cp", "suj_ecm_cp": "/SUJ/ECM/measured_cp"}
rclpy.init(); n = rclpy.create_node("place_still_ro"); S = {}; F = {"left": [], "right": []}; K = {}
for k, t in JS.items(): n.create_subscription(JointState, t, (lambda k: lambda m: S.__setitem__(k, dict(name=list(m.name), position=list(m.position), velocity=list(m.velocity), effort=list(m.effort))))(k), Q)
for k, t in CP.items(): n.create_subscription(PoseStamped, t, (lambda k: lambda m: S.__setitem__(k, dict(frame=m.header.frame_id, p=[m.pose.position.x, m.pose.position.y, m.pose.position.z], q=[m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w])))(k), Q)
for s in F:
    n.create_subscription(Image, f"/jhu_daVinci/{s}/image_rect", (lambda s: lambda m: F[s].append(m) if len(F[s]) < N else None)(s), Q)
    n.create_subscription(CameraInfo, f"/jhu_daVinci/{s}/camera_info", (lambda s: lambda m: K.__setitem__(s, dict(w=m.width, h=m.height, k=list(m.k), d=list(m.d), r=list(m.r), p=list(m.p), model=m.distortion_model)))(s), Q)
t0 = time.time(); need = list(JS) + list(CP)
while time.time() - t0 < 10:
    rclpy.spin_once(n, timeout_sec=0.02)
    if all(len(F[s]) >= N for s in F) and all(k in S for k in need) and len(K) == 2: break
miss = [k for k in need if k not in S] + [s for s in F if len(F[s]) < N]
for s in F:
    if not F[s]: continue
    m = F[s][0]; ch = len(m.data) // (m.width * m.height)
    a = np.mean([np.frombuffer(x.data, np.uint8).reshape(x.height, x.width, ch) for x in F[s]], 0).round().astype(np.uint8)
    if m.encoding.lower().startswith("rgb"): a = a[:, :, ::-1]
    cv2.imwrite(f"{out}/{s}_rect.png", a); S.setdefault("image", {})[s] = dict(encoding=m.encoding, w=m.width, h=m.height, frames=len(F[s]))
S["camera_info"] = K; S["wall"] = time.time(); S["wall_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S"); S["missing"] = miss
json.dump(S, open(f"{out}/state.json", "w"), indent=1); print("still", out, "missing:", miss, flush=True); os._exit(1 if miss else 0)
