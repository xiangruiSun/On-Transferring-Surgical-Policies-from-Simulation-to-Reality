#!/usr/bin/env python3
"""Side-by-side left | right review video of one case (offline), both eyes resampled on the common clock, with time, stage and operator marks.  usage: rec_review.py <case> [fps=15]  -> <case>/review_LR.mp4 (the originals stay untouched)"""
import bisect, csv, json, os, subprocess, sys, time
import cv2, numpy as np
D = sys.argv[1]; fps = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0; out = D + "/review_LR.mp4"; rd = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
T = {s: [float(r["header_stamp"]) for r in csv.DictReader(open(f"{D}/video/{s}_frames.csv"))] for s in ("left", "right")}; V = {s: cv2.VideoCapture(f"{D}/video/{s}.mp4") for s in T}; I = {s: -1 for s in T}; F = {}
M = rd(D + "/marks.jsonl"); EV = [e for e in rd(D + "/run_copy/events.jsonl") if e["kind"] == "stage"]; h, w = 512, 650; t0, t1 = max(v[0] for v in T.values()), min(v[-1] for v in T.values())
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * w}x{h + 40}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
for t in np.arange(t0, t1, 1 / fps):
    for s in T:
        k = max(0, bisect.bisect_right(T[s], t) - 1)
        while I[s] < k: V[s].grab(); I[s] += 1; new = True
        ok, f = V[s].retrieve()
        if ok: F[s] = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
    A = np.zeros((h + 40, 2 * w, 3), np.uint8); A[40:] = np.hstack([F["left"], F["right"]]); st = [e["args"].split()[:2] for e in EV if e["t"] - e["s"] <= t <= e["t"]]; mk = [m["kind"] for m in M if 0 <= t - m["t"] < 2]
    cv2.putText(A, f"{time.strftime('%H:%M:%S', time.localtime(t))}.{int(t % 1 * 10)}  +{t - t0:6.1f} s   {' '.join(st[0]) if st else ''}", (8, 27), 0, .7, (255, 255, 255), 1, cv2.LINE_AA)
    if mk: cv2.putText(A, "MARK: " + ", ".join(mk), (820, 27), 0, .7, (0, 200, 255), 2, cv2.LINE_AA)
    p.stdin.write(A.tobytes())
p.stdin.close(); p.wait(); print("written:", out)
