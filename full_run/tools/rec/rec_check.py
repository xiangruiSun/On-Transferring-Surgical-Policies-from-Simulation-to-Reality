#!/usr/bin/env python3
"""Integrity of one recorded case (offline): both videos decodable and as long as their frame lists, gaps, left/right pairing, bag readable.  usage: rec_check.py <case> -> check.json; exit 1 if something is missing"""
import csv, glob, json, os, subprocess, sys
import numpy as np
D = sys.argv[1]; C = {}; bad = []; T = {}
for s in ("left", "right"):
    try:
        t = np.array([float(r["header_stamp"]) for r in csv.DictReader(open(f"{D}/video/{s}_frames.csv"))]); T[s] = t; st = json.load(open(f"{D}/video/{s}_status.json"))
        n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", f"{D}/video/{s}.mp4"], capture_output=True, text=True).stdout.strip().strip(",") or 0); g = np.diff(t)
        C[s] = dict(frames_listed=len(t), frames_in_mp4=n, duration_s=round(float(t[-1] - t[0]), 2), mean_fps=round(len(g) / float(t[-1] - t[0]), 2), max_gap_s=round(float(g.max()), 3), gaps_over_0p2s=int((g > 0.2).sum()), queue_dropped=st["dropped"], mb=round(os.path.getsize(f"{D}/video/{s}.mp4") / 1e6, 1), error=st["error"])
        if n != len(t) or st["error"]: bad.append(f"{s}: {n} frames in mp4, {len(t)} listed, error {st['error']}")
        if C[s]["mean_fps"] < 28: bad.append(f"{s}: only {C[s]['mean_fps']} fps")
        if C[s]["max_gap_s"] > 0.2: bad.append(f"{s}: gap of {C[s]['max_gap_s']} s")
    except Exception as e: bad.append(f"{s}: {e!r}")
if len(T) == 2 and all(len(t) for t in T.values()):
    L, R = T["left"], T["right"]; i = np.clip(np.searchsorted(L, R), 1, len(L) - 1); d = np.minimum(abs(L[i] - R), abs(L[i - 1] - R)) * 1e3
    if abs(L[0] - R[0]) > 1 or abs(L[-1] - R[-1]) > 1: bad.append(f"one eye is shorter: starts differ by {abs(L[0] - R[0]):.1f} s, ends by {abs(L[-1] - R[-1]):.1f} s")
    C["pairing_ms"] = dict(median=round(float(np.median(d)), 1), p95=round(float(np.percentile(d, 95)), 1), max=round(float(d.max()), 1), within_one_frame=round(float((d <= 34).mean()), 3))
b = glob.glob(D + "/bag/*.mcap"); C["bag_mb"] = round(sum(map(os.path.getsize, b)) / 1e6, 1)
if not b or not os.path.exists(D + "/bag/metadata.yaml"): bad.append("bag missing or not closed (no metadata.yaml)")
for s in ("start", "end"):
    try: m = json.load(open(f"{D}/{s}/state.json"))["missing"]; bad += [f"{s} still: missing {m}"] if m else []
    except Exception as e: bad.append(f"{s} still: {e!r}")
C["problems"] = bad; json.dump(C, open(D + "/check.json", "w"), indent=1); print(json.dumps(C)); print("CHECK:", "OK" if not bad else "PROBLEMS: " + "; ".join(bad)); sys.exit(bool(bad))
