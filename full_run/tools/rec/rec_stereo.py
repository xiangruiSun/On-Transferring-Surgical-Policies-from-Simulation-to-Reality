#!/usr/bin/env python3
"""Read-only endoscope recorder for ONE eye (one process per eye, started by e2e_rec.py).  Publishes nothing, never commands the robot.
usage: rec_stereo.py <out_dir> <left|right>      stops on SIGTERM
  <side>.mp4         every received image_raw frame, H.264 crf 16, no text burnt in (so it can be re-analysed), fragmented mp4 = readable after a crash
  <side>_frames.csv  frame, header_stamp, wall_time: THE time base.  The mp4 itself is nominal 30 fps and knows nothing about lost frames
  <side>_status.json heartbeat: frames / dropped / last_wall"""
import csv, json, os, queue, signal, subprocess, sys, threading, time
import numpy as np, rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image

out, side = sys.argv[1], sys.argv[2]; mp4 = f"{out}/{side}.mp4"; assert side in ("left", "right") and not os.path.exists(mp4), "output exists, not overwritten"
stop = threading.Event(); signal.signal(signal.SIGTERM, lambda *_: stop.set()); signal.signal(signal.SIGINT, signal.SIG_IGN)
Q = queue.Queue(90); S = dict(frames=0, dropped=0, last_wall=None, last_stamp=None, size=None, encoding=None, error=None)


def work():
    ff = None
    try:
        with open(f"{out}/{side}_frames.csv", "x", newline="") as f:
            c = csv.writer(f); c.writerow(["frame", "header_stamp", "wall_time"])
            while (it := Q.get()) is not None:
                m, t = it; a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
                if ff is None:
                    S.update(size=[m.width, m.height], encoding=m.encoding)
                    ff = subprocess.Popen(["nice", "-n", "10", "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24" if m.encoding.startswith("rgb") else "bgr24", "-s", f"{m.width}x{m.height}", "-r", "30", "-i", "-",
                                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "4", "-pix_fmt", "yuv420p", "-g", "30", "-movflags", "+frag_keyframe+empty_moov", mp4],
                                          stdin=subprocess.PIPE, stderr=open(f"{out}/{side}_ffmpeg.log", "w"), start_new_session=True)
                ff.stdin.write(a.tobytes()); st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                c.writerow([S["frames"], f"{st:.6f}", f"{t:.6f}"]); S["frames"] += 1; S["last_wall"] = t; S["last_stamp"] = st
                if S["frames"] % 30 == 0: f.flush()
    except Exception as e: S["error"] = repr(e); stop.set()
    if ff is not None:
        try: ff.stdin.close(); ff.wait(60)
        except Exception as e: S["error"] = S["error"] or repr(e)


def cb(m):
    try: Q.put_nowait((m, time.time()))
    except queue.Full: S["dropped"] += 1


def beat():
    tmp = f"{out}/.{side}_status"; json.dump(dict(S, t=time.time(), done=stop.is_set()), open(tmp, "w")); os.replace(tmp, f"{out}/{side}_status.json")


rclpy.init(signal_handler_options=SignalHandlerOptions.NO); n = rclpy.create_node(f"rec_{side}_ro", enable_rosout=False)
# RELIABLE (as rosbag2 and the earlier recorders): BEST_EFFORT lost 35-40 % of the frames over UDP (2026-12-15 test).  KEEP_LAST: the driver does not wait for a slow reader
n.create_subscription(Image, f"/jhu_daVinci/{side}/image_raw", cb, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
w = threading.Thread(target=work); w.start(); tb = 0
while not stop.is_set():
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - tb > 1: beat(); tb = time.time()
Q.put(None); w.join(); beat(); print(json.dumps(S)); sys.exit(1 if S["error"] else 0)
