#!/usr/bin/env python3
"""Evaluation metrics over recorded cases, with confidence intervals.  OFFLINE: reads files, no ROS graph, no motion.
  rec_stats.py <rec_cases/...> [more cases] [--runs <trial_auto run dir> ...] --out <dir>
Per case: e2e_report (existing tool) + needle pose error + bag metrics.  Over cases: trials.csv, summary.md, summary.json.
Rules: every recorded independent trial counts (stops and failures included) unless operator.json gives an exclusion reason; a resumed / continued run is
never an independent trial; operator and machine verdicts are reported side by side, never merged; unknown stays unknown."""
import argparse, csv, glob, json, os, re, sys
import numpy as np
from scipy import stats
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
REC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(REC)); import e2e_report as E
RUN, S1, FX, CX, CY, FB = E.HERE, E.S1, E.FX, E.CX, E.CY, E.FB; H_CMD = 3.5; R_NEEDLE = 9.96   # mm: commanded final height; needle radius used by P_place/needle3d.py
STAYED_PX = 15.0
try: STAYED_PX = float(re.search(r"^NEEDLE_STAYED_PX\s*=\s*([\d.]+)", open(S1 + "/code_visroll/attempt.py").read(), re.M)[1])
except Exception: STAYED_PX = None
f2 = lambda x, n=2: None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


# ---------- statistics
def wilson(k, n, z=1.959964):
    if not n: return None
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return [f2(max(0, c - h), 3), f2(min(1, c + h), 3)]
def prop(v): v = [bool(x) for x in v if x is not None]; return dict(k=sum(v), n=len(v), rate=f2(np.mean(v), 3) if v else None, ci95_wilson=wilson(sum(v), len(v)))
def cont(v):
    v = np.array([x for x in v if x is not None], float); o = dict(n=len(v))
    if len(v): o.update(mean=f2(v.mean()), median=f2(np.median(v)), min=f2(v.min()), max=f2(v.max()))
    if len(v) > 2: h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); o.update(sd=f2(v.std(ddof=1)), ci95_t=[f2(v.mean() - h), f2(v.mean() + h)])
    return o
def rate_ci(v):
    """events per trial, exact Poisson interval"""
    v = [x for x in v if x is not None]; n, k = len(v), sum(v)
    return dict(events=k, trials=n, per_trial=f2(k / n) if n else None, ci95_poisson=[f2(stats.chi2.ppf(.025, 2 * k) / 2 / n if k else 0.0), f2(stats.chi2.ppf(.975, 2 * k + 2) / 2 / n)] if n else None)
def cluster_boot(rows, n=4000):
    """median of |error| with a bootstrap over TRIALS (snapshots of one trial are not independent); needs >= 3 trials"""
    g = {}
    for t, x in rows: g.setdefault(t, []).append(abs(x))
    a = [x for v in g.values() for x in v]; o = dict(n_snapshots=len(a), n_trials=len(g), median=f2(np.median(a)) if a else None, p95=f2(np.percentile(a, 95)) if a else None)
    if len(g) >= 3: r = np.random.default_rng(0); G = list(g.values()); b = [np.median(np.concatenate([G[i] for i in r.integers(0, len(G), len(G))])) for _ in range(n)]; o["ci95_cluster_bootstrap"] = [f2(x) for x in np.percentile(b, [2.5, 97.5])]
    return o


# ---------- needle pose error at the final snapshot
def xyz(uvd): u = np.asarray(uvd, float); Z = FB / u[:, 2]; return np.c_[(u[:, 0] - CX) * Z / FX, (u[:, 1] - CY) * Z / FX, Z]
def circle(P):
    """known-radius circle through 3D points -> plane normal, rms"""
    c0 = P.mean(0); best = None; Vt = np.linalg.svd(P - c0)[2]
    for n0 in (Vt[2], Vt[1], np.cross(Vt[0], (Vt[1] + Vt[2]) / 2 ** .5)):
        for s in (1, -1):
            e = np.cross(n0, Vt[0]); e /= np.linalg.norm(e)
            def res(y): n = y[3:] / np.linalg.norm(y[3:]); d = P - y[:3]; z = d @ n; return np.r_[z, np.linalg.norm(d - np.outer(z, n), axis=1) - R_NEEDLE, np.linalg.norm(y[3:]) - 1]
            r = least_squares(res, np.r_[c0 + s * e * R_NEEDLE * .7, n0], loss="soft_l1", f_scale=.3)
            if best is None or r.cost < best[0]: best = (r.cost, r.x, np.sqrt(np.mean(res(r.x)[:-1] ** 2)))
    return best[1][3:] / np.linalg.norm(best[1][3:]), float(best[2])
def pose_error(T, par):
    """position: seen tip vs entry.  orientation: (a) kinematic = tool orientation reached vs the orientation that puts THIS grip into the taught needle pose;
    (b) visual = needle plane fitted on the final stereo pair vs the taught needle plane, once with FS and once with NCC depth (their difference = how far (b) can be trusted)"""
    res = E.jf(T + "/result.json") or {}; tip = res.get("tip") or {}; o = dict(tip_seen=None if not res else not tip.get("predicted"))
    if not res: return o
    if tip.get("predicted"): o["note"] = "final tip not seen: no position error (a prediction is not a measurement)"
    else: h, l = res["height_mm"], res["lateral_mm"]; o.update(height_mm=f2(h), height_err_mm=f2(h - H_CMD), lateral_mm=f2(l), pos_err_3d_mm=f2(np.hypot(h - H_CMD, l)))
    try:
        import kin as K, needle3d as N3; from calib import rotation_from_affine, cam2ecm_mm
        cal = E.jf(par["cal"]); M = np.array(cal["M"]); Rc = rotation_from_affine(M); SUJ = np.array(cal["frozen"]["suj_psm1"]); L = E.jf(par["learned"]); s = N3.site(E.jf(par["site"])["stickers"]); B = np.c_[s["u"], s["m"], s["n"]]; g = E.jf(T + "/grip.json")
        d = next(f"{T}/{x}" for x in ("c35_again", "c35") if os.path.exists(f"{T}/{x}/right_rect.png")); st = E.jf(d + "/state.json"); q = np.array((st.get("js") or st.get("q"))[:6]); Rt = B @ np.array(L["R_site_tool"]) @ np.array(g["R_delta"]); Rn = Rc @ K.fk_ecm(q, SUJ)[:3, :3]
        o["orient_err_kinematic_deg"] = f2(np.degrees(Ro.from_matrix(Rt.T @ Rn).magnitude()), 1)
        U = np.array(E.jf(T + "/uvd.json")); q0 = np.array(E.jf(T + "/q.json")); F0 = K.fk_ecm(q0, SUJ); tool = (np.array([cam2ecm_mm(x, M) for x in xyz(U)]) * 1e-3 - F0[:3, 3]) @ F0[:3, :3] * 1e3; nt, rms0 = circle(tool); want = Rt @ nt; o["grip_circle_rms_mm"] = f2(rms0)
        if not tip.get("predicted") and tip.get("polyR"):
            p = np.array(tip["polyR"]); D = np.load(d + "/fs_disp.npy"); fs = np.array([np.nanmedian(D[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2]) for u, v in p]); k = np.polyfit(np.arange(len(p)), fs, 3); fs = np.polyval(k, np.arange(len(p)))
            for nm, dd in (("fs", fs), ("ncc", np.array(tip["polyD"]))): n, r = circle(xyz(np.c_[p, dd])); o[f"needle_plane_err_{nm}_deg"] = f2(np.degrees(np.arccos(min(1, abs(n @ want)))), 1); o[f"needle_circle_rms_{nm}_mm"] = f2(r)
    except Exception as e: o["orientation_note"] = f"not computed: {e!r}"
    return o


# ---------- robot data from the bag
def bag(D, t0v=None):
    import rosbag2_py; from rclpy.serialization import deserialize_message; from rosidl_runtime_py.utilities import get_message
    if not os.path.exists(D + "/bag/metadata.yaml"): return dict(note="no closed bag")
    r = rosbag2_py.SequentialReader(); r.open(rosbag2_py.StorageOptions(uri=D + "/bag", storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr")); ty = {t.name: t.type for t in r.get_all_topics_and_types()}; X = {}
    keep = {"/PSM1/measured_cp", "/PSM1/measured_js", "/PSM1/operating_state", "/PSM1/error", "/PSM1/warning", "/ECM/error", "/ECM/measured_js", "/PSM1/jaw/measured_js"}; cmd = re.compile(r"^/PSM1/(jaw/)?(move|servo)_(jp|cp|jr|jf|cf)$"); n = {}
    while r.has_next():
        k, b, t = r.read_next(); n[k] = n.get(k, 0) + 1
        if k in keep: X.setdefault(k, []).append((t * 1e-9, deserialize_message(b, get_message(ty[k]))))
    o = dict(commands_seen={k: v for k, v in n.items() if cmd.match(k)}); C = X.get("/PSM1/measured_cp", [])
    if len(C) > 10:
        t = np.array([c[0] for c in C]); p = np.array([[c[1].pose.position.x, c[1].pose.position.y, c[1].pose.position.z] for c in C]) * 1e3; g = np.arange(t[0], t[-1], .1); p = np.c_[[np.interp(g, t, p[:, i]) for i in range(3)]].T; v = np.linalg.norm(np.diff(p, axis=0), axis=1) / .1
        o.update(recorded_s=f2(t[-1] - t[0], 1), tool_moving_s=f2((v > .5).sum() * .1, 1), tool_path_mm=f2(v[v > .5].sum() * .1, 1))
    st = [(t, m.state, m.is_homed) for t, m in X.get("/PSM1/operating_state", [])]; o["operating_state_changes"] = [dict(t=f2(b[0], 2), frm=a[1], to=b[1]) for a, b in zip(st, st[1:]) if a[1:] != b[1:]]
    o["dvrk_messages"] = [dict(t=f2(t, 2), topic=k, text=getattr(m, "data", None) or getattr(m, "string", str(m))) for k in ("/PSM1/error", "/PSM1/warning", "/ECM/error") for t, m in X.get(k, [])]
    t_first = min((v[0][0] for v in X.values()), default=0)
    for m in o["dvrk_messages"]: m["latched_before_recording"] = m["t"] - t_first < 1.0      # dVRK re-sends its last messages to every new subscriber
    e = X.get("/ECM/measured_js", []); o["ecm_moved"] = bool(e and np.abs(np.array([m.position for _, m in e]) - np.array(e[0][1].position)).max() > 2e-3)
    J = X.get("/PSM1/measured_js", []); cand = []
    if len(J) > 300:                                   # places for a person to look at in the video; NOT contacts (insertion friction makes the same steps)
        t = np.array([j[0] for j in J]); ef = np.array([list(j[1].effort)[:3] for j in J]); w = 50; base = np.array([np.median(ef[max(0, i - w):i + 1], 0) for i in range(len(ef))]); d = np.abs(ef - base); z = (d / (1.4826 * np.median(d, 0) + 1e-3)).max(1)
        for i in np.argsort(-z):
            if z[i] < 10 or len(cand) >= 15: break
            if all(abs(t[i] - c["t"]) > 1.5 for c in cand): cand.append(dict(t=f2(t[i], 2), joint=int(np.argmax(d[i] / (1.4826 * np.median(d, 0) + 1e-3))) + 1, score=f2(z[i], 1)))
    o["effort_candidates_for_video_review"] = sorted(cand, key=lambda c: c["t"]); return o


# ---------- one trial
def trial(D, T, par):
    man = E.jf(D + "/manifest.json") or {} if D else {}; op = E.jf(D + "/operator.json") or {} if D else {}; M = E.jl(D + "/marks.jsonl") if D else []; ck = E.jf(D + "/check.json") if D else None
    r = dict(case=os.path.basename(D) if D else None, run=T, independent=man.get("independent", True), excluded=op.get("excluded_reason"), config=man.get("config"), occlusion=man.get("occlusion"), recording_ok=None if ck is None else not ck["problems"])
    B = bag(D) if D else {}; J = None
    if T and os.path.isdir(T):
        J = E.report(T, dict(cal=par["cal"], radius=R_NEEDLE)); ev = E.jl(T + "/events.jsonl"); r["independent"] = r["independent"] and not any(e["kind"] == "session_start" and e.get("resume") for e in ev); res = E.jf(T + "/result.json") or {}; gd = (J["grasp_detail"].get("grasp") or {}); A = J["actions"]; tm = J["timing"]
        px = gd.get("needle_moved_with_jaw_px"); r.update(pose_error(T, par)); g_done = gd.get("grasp_check") is not None
        r.update(grasp_machine=gd.get("grasp_check"), grasp_image_check=(None if not g_done or STAYED_PX is None else True if px is None else px >= STAYED_PX), grasp_jaw_check=gd.get("jaw_ok"), place_machine=(False if not res else res.get("success")), reach_err_mm=f2((J["grasp_detail"].get("reach") or {}).get("final_e_mm")), reach_err_deg=f2((J["grasp_detail"].get("reach") or {}).get("final_e_rpy_deg"), 1),
                 reach_grasp_s=tm.get("reach_grasp_total_s"), place_s=tm.get("place_active_s"), total_s=tm.get("end_to_end_active_s"), policy_actions=A["policy_actions_real"], scripted_steps=A["scripted_cartesian_steps_grasp_chain"], placing_moves=A["placing_moves"],
                 corrective=sum(v for k, v in J["corrective"].items() if isinstance(v, (int, float)) and k != "reach_back_to_start_steps"), tip_seen_snaps=J["perception"]["placing"]["detections"]["seen"] + J["perception"]["placing"]["detections"]["adjudicated"], tip_not_seen_snaps=J["perception"]["placing"]["detections"]["predicted"] + J["perception"]["placing"]["detections"]["not seen"])
        why = [e.get("why") for e in ev if e["kind"] == "session_end" and e["status"] == "stopped"]; r["software_safety_stops"] = len(why); r["stop_reasons"] = why or None
    n = lambda k: sum(m["kind"] == k for m in M); pick = lambda key, k: op.get(key) if op.get(key) is not None else (n(k) or None)   # a mark proves an event; no mark proves nothing
    r.update(grasp_operator=op.get("needle_in_jaw"), place_operator=op.get("placed"), unintended_contacts=pick("unintended_contacts", "contact"), interventions=pick("interventions", "intervention"), estops=n("estop") or None, slips=pick("slips", "slip"), dropped=op.get("dropped"), tool_moving_s=B.get("tool_moving_s"), tool_path_mm=B.get("tool_path_mm"),
             dvrk_faults=None if not B or B.get("note") else len([m for m in B["dvrk_messages"] if m["topic"].endswith("error") and not m["latched_before_recording"]]) + len(B["operating_state_changes"]), ecm_moved=B.get("ecm_moved"))
    if not (T and os.path.isdir(T)) and not op: r["excluded"] = "no run folder and no operator verdict (test recording?) -> fill in: e2e_rec.py verdict"
    r["total_s_success"] = r.get("total_s") if (r["place_operator"] if r["place_operator"] is not None else r.get("place_machine")) else None
    if not (T and os.path.isdir(T)): r["machine_note"] = "trial stopped before a run folder existed, or the run was not started through e2e_rec.py run"
    return r, J, B


def summarise(R, Js):
    use = [r for r in R if r["independent"] and not r["excluded"]]; g = lambda k, rows=use: [r.get(k) for r in rows]; S = dict(trials_recorded=len(R), trials_counted=len(use), not_counted=[dict(case=r["case"] or r["run"], why=r["excluded"] or "continued / resumed run") for r in R if r not in use])
    S["success"] = {"grasp, operator": prop(g("grasp_operator")), "grasp, machine": prop(g("grasp_machine")), "end-to-end placing, operator": prop(g("place_operator")), "end-to-end placing, machine (an unseen tip = not judged)": prop(g("place_machine")), "placing given a grasp, operator": prop(g("place_operator", [r for r in use if r["grasp_operator"]]))}
    S["needle_pose_error_final (trials that reached the final pose with a seen tip)"] = {k: cont(g(k)) for k in ("pos_err_3d_mm", "height_err_mm", "lateral_mm", "orient_err_kinematic_deg", "needle_plane_err_fs_deg", "needle_plane_err_ncc_deg")}
    S["reach_error"] = {k: cont(g(k)) for k in ("reach_err_mm", "reach_err_deg")}; S["time_s"] = {k: cont(g(k)) for k in ("reach_grasp_s", "place_s", "total_s", "total_s_success", "tool_moving_s")}
    S["effort"] = {k: cont(g(k)) for k in ("policy_actions", "scripted_steps", "placing_moves", "corrective", "tool_path_mm")}; S["safety"] = {k: rate_ci(g(k)) for k in ("software_safety_stops", "interventions", "unintended_contacts", "slips", "dvrk_faults")}; S["safety"]["needle dropped"] = prop(g("dropped"))
    cm, VIS = {}, {}
    for nm in ("grasp_image_check", "grasp_jaw_check", "grasp_machine"):
        P = [(r[nm], r["grasp_operator"]) for r in use if r.get(nm) is not None and r.get("grasp_operator") is not None]; tp, fp, fn, tn = (sum(p == x for p in P) for x in ((True, True), (True, False), (False, True), (False, False)))
        cm[nm] = dict(TP=tp, FP=fp, FN=fn, TN=tn, sensitivity=prop([1] * tp + [0] * fn), specificity=prop([1] * tn + [0] * fp))
    S["grasp_verification_vs_operator"] = cm; V, F = {}, {}
    for r, J in zip(R, Js):
        if not J or r["excluded"]: continue
        t = r["case"] or r["run"]
        arc = {}
        for s in J["perception"]["placing"]["stages"]:
            d = E.jf(f"{J['run']}/{s['name']}_needle.json") or {}
            if d.get("polyR") and d.get("polyD"): arc[s["name"]] = float(np.linalg.norm(np.diff(xyz(np.c_[d["polyR"], d["polyD"]]), axis=0), axis=1).sum())
        for s in J["perception"]["placing"]["stages"]:
            if s["name"] in arc and s["ncc_vs_fs_depth_mm"] is not None: q = arc[s["name"]] / max(arc.values()); VIS.setdefault(">= 80 %" if q >= .8 else "50-80 %" if q >= .5 else "< 50 %", []).append((t, s["ncc_vs_fs_depth_mm"]))
            if s["ncc_vs_fs_depth_mm"] is not None: V.setdefault("occlusion tag: " + str(r["occlusion"] or "not tagged"), []).append((t, s["ncc_vs_fs_depth_mm"]))
        for x in J["perception"]["fixed_transform"].get("rows", []):
            if not x["self"]: a = x["wrist_rotation_deg"]; F.setdefault("0-15" if a < 15 else "15-35" if a < 35 else "35-60" if a < 60 else "60-90" if a < 90 else ">90", []).append((t, x["tip_err_mm"]))
    S["stereo_depth_disagreement_mm (FoundationStereo vs NCC, same tip pixel; agreement, not accuracy)"] = {k: cluster_boot(v) for k, v in sorted(V.items())}
    S["stereo_depth_disagreement_mm by visible needle arc (share of the longest arc seen in the same trial)"] = {k: cluster_boot(v) for k, v in sorted(VIS.items())}
    S["calibration_and_kinematics_error_mm by wrist rotation in deg (tip carried by FK + hand-eye vs tip seen in stereo)"] = {k: cluster_boot(v) for k, v in sorted(F.items())}
    D = [(r["tip_seen_snaps"], r["tip_not_seen_snaps"]) for r in use if r.get("tip_seen_snaps") is not None]; S["tip_visibility"] = dict(seen=sum(a for a, _ in D), not_seen=sum(b for _, b in D)); return S


def md(S, R):
    o = [f"# Evaluation summary\n\n{S['trials_counted']} independent trials counted of {S['trials_recorded']} recorded. Not counted: {S['not_counted'] or 'none'}\n"]
    for k, v in S.items():
        if not isinstance(v, dict): continue
        o.append(f"\n## {k.replace('_', ' ')}\n"); flat = not any(isinstance(x, dict) for x in v.values()); v = {"all": v} if flat else v; c = list(dict.fromkeys(x for y in v.values() for x in y)); o += ["| | " + " | ".join(c) + " |", "|---" * (len(c) + 1) + "|"]
        for n, y in v.items(): o.append(f"| {n} | " + " | ".join("n/a" if y.get(x) is None else (f"{y[x]['k']}/{y[x]['n']} {y[x]['ci95_wilson']}" if isinstance(y[x], dict) else str(y[x])) for x in c) + " |")
    o.append("""
## How to read this
- `n` is the number of trials with that value known; unknown is never counted as zero or as a success.
- Intervals: Wilson for proportions, t for means, exact Poisson for event counts, bootstrap over trials for per-snapshot errors (only with >= 3 trials).
- Tip position is measured by the same stereo camera that guides the robot: it contains no independent ground truth.
- Needle-plane error from a single view is weak; when the FS and the NCC columns differ a lot, use the kinematic column and say so.
- FoundationPose is not part of this chain, so nothing here measures it.""")
    return "\n".join(o) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("cases", nargs="*"); ap.add_argument("--runs", nargs="*", default=[]); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); R, Js = [], []
    for D in [os.path.abspath(c) for c in a.cases] + [None] * len(a.runs):
        if D: P = D + "/params"; T = (E.jf(D + "/manifest.json") or {}).get("run_dir"); par = dict(cal=P + "/calibration_tcp.json", site=P + "/measure.json", learned=P + "/learned.json")
        else: T = os.path.abspath(a.runs[len(R) - len(a.cases)]); par = dict(cal=S1 + "/C_r6cal/calibration_tcp.json", site=T + "/setting_used/site/measure.json", learned=S1 + "/P_place/learned.json")
        r, J, B = trial(D, T, par); R.append(r); Js.append(J)
        if D: json.dump(dict(trial=r, bag=B), open(D + "/metrics.json", "w"), indent=1, default=str)
    S = summarise(R, Js); json.dump(S, open(a.out + "/summary.json", "w"), indent=1); open(a.out + "/summary.md", "w").write(md(S, R)); c = list(dict.fromkeys(k for r in R for k in r))
    with open(a.out + "/trials.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=c); w.writeheader(); w.writerows(R)
    print("written:", a.out + "/summary.md, summary.json, trials.csv")
if __name__ == "__main__": main()
