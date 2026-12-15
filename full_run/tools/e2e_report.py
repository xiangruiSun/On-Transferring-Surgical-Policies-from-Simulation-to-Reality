#!/usr/bin/env python3
"""End-to-end (Reach -> Grasp -> Place) evaluation report for one or more trial_auto.py runs.  2026-12-11.  OFFLINE: reads files only, no ROS, no motion.

    python3 tools/e2e_report.py trials/T03 [dev_unrecorded/auto_... ...] [--needle-radius-mm R] [--cal calibration_tcp.json]

Per run it writes <run>/e2e_report.json and <run>/e2e_report.md; with several runs also e2e_summary.csv in the current directory.
Every number is tagged with where it comes from; what a run cannot give is printed as "n/a (why)", never guessed.

Sections
  1 outcome per stage + error propagation (Reach residual -> hover -> grasp -> grip offset -> rotation -> final tip)
  2 execution time per stage (grasp chain: its own timing line; placing: events.jsonl if the run has one, else file-time clusters)
  3 actions: RL policy actions (real / dry), scripted Cartesian steps, jaw commands, placing moves and their joint sub-steps
  4 corrective movements and interventions (hover corrections, reach rung repeats, view shifts, lifts, approach steps, retries, resumes, human input)
  5 perception: FoundationStereo vs NCC disparity (px -> mm), detector status per snapshot (seen / adjudicated / predicted = occluded),
    fixed needle-in-tool prediction vs detection as a function of the wrist rotation (different robot configurations)
  6 calibration: hand-eye fit / held-out errors, pin FS-vs-NCC, pad plane, roll model, parameters
  7 verification classes: implemented online checks / operator assessment / offline analysis / proposed safeguard (with this run's evidence)
"""
import ast, csv, glob, json, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S1 = os.path.expanduser("~/rl_live/sim2real_20261106/S1")
sys.path[:0] = [S1 + "/code", S1 + "/P_place", os.path.expanduser("~/rl_live/sim2real_20261025/step1d_calib")]
FX, CX, CY = 1860.724932, 690.538345, 576.803638; BASELINE = 5.4476353950418295; FB = FX * BASELINE; DV = 2.2
GAP = 60.0   # s: a pause longer than this between two files of a run = interruption (stop + resume), not execution time


def jl(p): return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
def jf(p): return json.load(open(p)) if os.path.exists(p) else None
def r_(x, n=2): return None if x is None else round(float(x), n)
def dz_mm(d1, d2): return None if not (d1 and d2) else FB / d1 - FB / d2          # depth difference of two disparities at the same pixel
def na(v, why): return v if v is not None else f"n/a ({why})"


def stage_dirs(T):
    """moving / snapshot folders of the placing part, in time order (by the right image)."""
    D = [d for d in os.listdir(T) if os.path.exists(f"{T}/{d}/right_rect.png") and not d.endswith("_dry") and d != "pre"]
    return sorted(D, key=lambda d: os.path.getmtime(f"{T}/{d}/right_rect.png"))


def kind_of(d):
    if re.fullmatch(r"r\d+", d): return "rotation"
    if re.fullmatch(r"rs\d+[abc]", d): return "replan_snapshot"
    if re.fullmatch(r"sr\d+", d): return "resume_snapshot"
    if re.fullmatch(r"s\d", d): return "snapshot" if d == "s0" else "view_shift"
    if re.fullmatch(r"v\d+[ab]", d): return "view_shift"
    if re.fullmatch(r"l\d+[abc]", d): return "clearance_lift"
    if re.fullmatch(r"t\d", d): return "lateral_approach"
    if d in ("rc1", "c8", "c35"): return "descent"
    if "_retry" in d: return "retry_snapshot"
    return "other"


def grasp_part(T):
    g = jf(T + "/grasp.json") or {}; out = dict(attempt=None)
    if "trial" not in g: return out, []
    A = f"{S1}/F_attempts/A{100 + int(g['trial'])}_Prep"; out["attempt"] = A; L = jl(A + "/trial_log.jsonl")
    ph = {j["name"]: j for j in L if j.get("ev") == "phase"}
    m = re.findall(r"\{'trial': 'T%d'.*?\}" % int(g["trial"]), open(T + "/log.txt").read()) if os.path.exists(T + "/log.txt") else []
    out["timing_s"] = ast.literal_eval(m[-1]) if m else None
    rungs = [j for j in L if j.get("ev") == "reach_rung"]
    out["reach"] = dict(rungs=[{k: j.get(k) for k in ("scale", "status", "steps", "e_mm", "e_rpy_deg")} for j in rungs],
                        policy_actions_real=sum(j["steps"] for j in rungs if j.get("scale") is not None), policy_actions_dry=sum(j["steps"] for j in rungs if j.get("scale") is None),
                        real_rungs=sum(1 for j in rungs if j.get("scale") is not None), final_status=(rungs[-1]["status"] if rungs else None),
                        final_e_mm=(rungs[-1]["e_mm"] if rungs else None), final_e_rpy_deg=(rungs[-1]["e_rpy_deg"] if rungs else None), handover=(ph.get("reach") or {}).get("handover"))
    rl = sorted(glob.glob(A + "/reach/reach_*_s1_*.json")) or sorted(glob.glob(A + "/reach/reach_*.json"))
    if rl:
        R = jf(rl[-1]); row = (R.get("rows") or [{}])[0]
        out["reach"]["limits"] = R.get("limits"); out["reach"]["actor_sha256"] = (R.get("meta") or {}).get("actor_sha256")
        out["reach"]["action_dim"] = (len(row["action"]) if isinstance(row.get("action"), list) else None); out["reach"]["logged_fields"] = list(row.keys())
        if len(R.get("rows") or []) > 1: out["reach"]["policy_period_s"] = r_(np.median(np.diff([x["wall"] for x in R["rows"]])), 3)
    steps = {}
    for j in L:
        if j.get("ev") == "step": steps[re.sub(r"\d+$", "", j["tag"])] = steps.get(re.sub(r"\d+$", "", j["tag"]), 0) + 1
    out["scripted_steps"] = steps; out["scripted_steps_total"] = sum(steps.values()); out["jaw_commands"] = sum(1 for j in L if j.get("ev") == "jaw")
    out["corrective"] = dict(hover_corrections=(ph.get("hover") or {}).get("n_corrections"), hover_applied_mm=(ph.get("hover") or {}).get("applied_mm"),
                             reach_back_to_start_steps=sum(v for k, v in steps.items() if k.startswith("back_to_start")), reach_rung_repeats=max(0, sum(1 for j in rungs if j.get("scale") is not None) - 1))
    tp = ph.get("template") or {}; pc = ph.get("perception") or {}; ds = ph.get("descend") or {}; cl = (ph.get("close_lift") or {}).get("grasp_check") or {}
    P = jf(A + "/perception.json") or {}
    out["perception"] = dict(needle_height_above_pad_mm=pc.get("needle_height_above_pad_mm"), fitted_radius_mm=pc.get("R_mm"), needle_points_source=((P.get("method") or {}).get("clicks") or {}).get("method"),
                             template_mode=(tp.get("clicks") or {}).get("mode"), template_fallback_why=(tp.get("clicks") or {}).get("fallback_why"), template_stereo_ncc=tp.get("stereo_ncc"),
                             template_feature_vs_click_cam_mm=tp.get("delta_cam"), needle_shift_after_descend_mm=(ds.get("needle_check_after_descend") or {}).get("shift_mm"),
                             fs_wall_s=(out["timing_s"] or {}).get("fs_wall_s"), fs_infer_s=(out["timing_s"] or {}).get("fs_infer_s"))
    out["grasp"] = dict(grasp_check=cl.get("grasped"), why=cl.get("why"), jaw_ok=cl.get("jaw_ok"), jaw_hold=cl.get("jaw_hold"), jaw_empty_ref=cl.get("jaw_empty_ref"), jaw_deff=cl.get("jaw_deff"),
                        needle_moved_with_jaw_px=cl.get("needle_stayed_px"), tip_pad_mm_at_close=ds.get("tip_pad_mm"), contact_step=ds.get("contact_step"), status=(jf(A + "/trial_state.json") or {}).get("status"))
    return out, L


def place_part(T, cal_file):
    D = stage_dirs(T); out = dict(stages=[]); counts = {}
    for d in D:
        k = kind_of(d); counts[k] = counts.get(k, 0) + 1; sub = len(jl(f"{T}/{d}/log.jsonl")); st = jf(f"{T}/{d}/state.json") or {}
        det = jf(f"{T}/{d}_needle.json") or {}; fx = jf(f"{T}/{d}_needle_fixed.json")
        src = "seen" if det.get("ok") and not det.get("why_overruled") else "adjudicated (tip-depth continuity)" if det.get("ok") else "predicted (fixed transform)" if fx else "predicted (by the move itself)" if det and k == "descent" else "not seen" if det else "no detection run"
        fm = jf(f"{T}/{d}/fs_meta.json") or {}; fh = jf(f"{T}/{d}/fs_host.json") or {}
        out["stages"].append(dict(name=d, kind=k, time=time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(f"{T}/{d}/right_rect.png"))), joint_substeps=sub, dry_run=os.path.isdir(f"{T}/{d}_dry"),
                                  jaw_eff=st.get("eff") if not isinstance(st.get("eff"), list) else None, needle=src, why=det.get("why") or det.get("why_overruled"),
                                  disp_ncc=det.get("disp_ncc_fit"), disp_fs=det.get("disp_fs_fit"), ncc_minus_fs_px=(det["disp_ncc_fit"] - det["disp_fs_fit"]) if det.get("disp_ncc_fit") and det.get("disp_fs_fit") else None,
                                  ncc_vs_fs_depth_mm=dz_mm(det.get("disp_ncc_fit"), det.get("disp_fs_fit")), fs_fit_rms_px=det.get("disp_fs_rms"), ncc_fit_rms_px=det.get("disp_ncc_rms"),
                                  fs_infer_s=((fm.get("frames") or [{}])[0]).get("infer_s"), fs_wall_s=fh.get("wall_s")))
    out["counts"] = counts; S = out["stages"]
    Ev = [e for e in jl(T + "/events.jsonl") if e["kind"] == "stage" and e["stage"] in ("rot", "shift", "down")]
    out["moves_sent"] = sum(1 for e in Ev if e["rc"] == 0 and not e.get("ik_margin")) if Ev else sum(1 for s in S if s["dry_run"])
    out["moves_note"] = "from events.jsonl" if Ev else "from the folders left in the run (a resumed run before 2026-12-11 16:00 overwrote r1 / r2 of the earlier session -> lower bound)"; out["joint_substeps"] = sum(s["joint_substeps"] for s in S)
    out["detections"] = {k: sum(1 for s in S if s["needle"].startswith(k)) for k in ("seen", "adjudicated", "predicted", "not seen")}
    v = [abs(s["ncc_vs_fs_depth_mm"]) for s in S if s["ncc_vs_fs_depth_mm"] is not None]
    out["ncc_vs_fs_depth_mm"] = dict(n=len(v), median=r_(np.median(v)) if v else None, max=r_(max(v)) if v else None)
    fi = [s["fs_infer_s"] for s in S if s["fs_infer_s"]]; fw = [s["fs_wall_s"] for s in S if s["fs_wall_s"]]
    out["fs"] = dict(calls=len(fw), infer_s_median=r_(np.median(fi)) if fi else None, wall_s_median=r_(np.median(fw)) if fw else None, wall_s_total=r_(sum(fw)) if fw else None)
    je = [s["jaw_eff"] for s in S if s["jaw_eff"] is not None]; out["jaw_effort_range"] = [r_(min(je), 3), r_(max(je), 3)] if je else None
    g = jf(T + "/grip.json") or {}; pl = jf(T + "/rot_plan.json") or {}; br = [j for j in jl(T + "/br_dry/log.jsonl") if j.get("ev") == "plan"]; res = jf(T + "/result.json") or {}
    out["grip"] = dict(fit_rms_mm=g.get("rms"), needle_rotation_vs_demo_deg=g.get("angle"), tip_in_tool_mm=g.get("tip_tool_mm"),
                       tip_offset_vs_demo_mm=r_(np.linalg.norm(np.array(g["tip_tool_mm"]) - np.array(g["tip_tool_demo_mm"]))) if g.get("tip_tool_mm") and g.get("tip_tool_demo_mm") else None)
    out["plan"] = dict(rotation_left_deg_last_plan=pl.get("deg"), best_reach_orientation_error_deg=(br[-1].get("err_deg") if br else None), min_clear_mm=(br[-1].get("min_clear") if br else None))
    rot = [float(x) for x in re.findall(r"rotation needed ([\d.]+) deg", open(T + "/log.txt").read())] if os.path.exists(T + "/log.txt") else []
    out["result"] = dict(height_mm=res.get("height_mm"), lateral_mm=res.get("lateral_mm"), machine_success=res.get("success"), tip_predicted=bool((res.get("tip") or {}).get("predicted")),
                         verified_by_camera=(None if not res else not (res.get("tip") or {}).get("predicted")), measured_offline=res.get("measured_offline"), operator_verdict=res.get("operator_verdict"), final_tip_by_eye=res.get("final_tip_by_eye_on_c35"), machine_success_predicted=res.get("machine_success_predicted"), stopped=(open(T + "/STOPPED.txt").read().strip() if os.path.exists(T + "/STOPPED.txt") and not res else None))
    out["fixed_transform"] = fixed_consistency(T, D, cal_file)
    return out


def fixed_consistency(T, D, cal_file):
    """each stored grip fit (needle points uvd at joints q) is carried rigidly in the tool frame (FK + hand-eye affine) to every snapshot on which the
    detector SAW the needle; the difference predicted - detected tip is the error the pipeline makes when it has to continue blind (occlusion)."""
    try:
        import kin as K; from calib import cam2ecm_mm
    except Exception as e: return dict(error=f"kinematics import failed: {e}")
    cal = jf(cal_file); M = np.array(cal["M"]); SUJ = np.array(cal["frozen"]["suj_psm1"]); rows = []
    fits = [(os.path.basename(f)[4:-5], f, f.replace("/uvd_", "/q_")) for f in glob.glob(T + "/uvd_*.json")] or ([("last", T + "/uvd.json", T + "/q.json")] if os.path.exists(T + "/uvd.json") else [])
    for tag, fu, fq in fits:
        if not os.path.exists(fq): continue
        U = np.array(jf(fu)); q0 = np.array(jf(fq)); T0 = K.fk_ecm(q0, SUJ); Z = FB / U[:, 2]; X0 = np.c_[(U[:, 0] - CX) * Z / FX, (U[:, 1] - CY) * Z / FX, Z]
        tool = (np.array([cam2ecm_mm(x, M) for x in X0]) * 1e-3 - T0[:3, 3]) @ T0[:3, :3]
        for d in D:
            det = jf(f"{T}/{d}_needle.json") or {}; st = jf(f"{T}/{d}/state.json") or {}
            if not det.get("ok") or not (st.get("js") or st.get("q")): continue
            q1 = np.array((st.get("js") or st.get("q"))[:6]); T1 = K.fk_ecm(q1, SUJ); X1 = np.r_[(tool[-1] @ T1[:3, :3].T + T1[:3, 3]) * 1e3, 1] @ M
            uv = np.array([FX * X1[0] / X1[2] + CX, FX * X1[1] / X1[2] + CY]); turn = float(np.degrees(np.arccos(np.clip((np.trace(T1[:3, :3] @ T0[:3, :3].T) - 1) / 2, -1, 1))))
            rows.append(dict(fit=tag, snapshot=d, wrist_rotation_deg=r_(turn, 1), tool_translation_mm=r_(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) * 1e3, 1), tip_err_px=r_(np.linalg.norm(uv - np.array(det["tipR"])), 1),
                             tip_err_mm=r_(np.linalg.norm(X1[:3] - np.array(det["tip_cam"]))), tip_err_cam_mm=[r_(x) for x in (X1[:3] - np.array(det["tip_cam"]))], self=bool(turn < 0.05 and np.linalg.norm(T1[:3, 3] - T0[:3, 3]) < 1e-4)))
    return dict(rows=rows, note="rows with self=true are the fit's own snapshot (error 0 by construction); a fit saved only as uvd.json is the LAST one of the run")


def timing(T, G):
    E = jl(T + "/events.jsonl"); out = dict(source=None)
    files = sorted(os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(T) for f in fs if not f.startswith("e2e_report"))
    g = jf(T + "/grasp.json"); t_g = os.path.getmtime(T + "/grasp.json") if g else None
    if E:
        out["source"] = "events.jsonl (trial_auto.py, per stage wall time)"; by = {}
        for e in E:
            if e["kind"] == "stage": by[e["stage"]] = by.get(e["stage"], 0) + e["s"]
        out["stage_s"] = {k: r_(v, 1) for k, v in by.items()}; out["fs_s"] = r_(sum(e["s"] for e in E if e["kind"] == "fs"), 1)
        out["place_active_s"] = r_(sum(v for k, v in by.items() if k not in ("grasp", "release")) + (out["fs_s"] or 0), 1)
        out["sessions"] = sum(1 for e in E if e["kind"] == "session_start"); out["resumes"] = sum(1 for e in E if e["kind"] == "session_start" and e.get("resume"))
    else: out["source"] = f"file times (no events.jsonl in this run): active time = file activity with pauses > {GAP:.0f} s removed"
    if t_g:
        pf = [t for t in files if t >= t_g]; gaps = np.diff(pf) if len(pf) > 1 else np.array([])
        out["place_wall_s"] = r_(pf[-1] - pf[0], 1) if pf else None; out["place_active_s_filetimes"] = r_(gaps[gaps < GAP].sum(), 1); out.setdefault("place_active_s", out["place_active_s_filetimes"])
        out["interruptions"] = [dict(at=time.strftime("%H:%M:%S", time.localtime(pf[i])), pause_s=r_(gaps[i], 0)) for i in np.where(gaps >= GAP)[0]]
    tg = G.get("timing_s") or {}
    out["reach_grasp_total_s"] = tg.get("total_s"); out["grasp_chain_s"] = {k: v for k, v in tg.items() if k.endswith("_s")}
    out["end_to_end_active_s"] = r_(tg["total_s"] + out["place_active_s"], 1) if tg.get("total_s") and out.get("place_active_s") is not None else None
    return out


def calibration(cal_file):
    c = jf(cal_file) or {}; d = os.path.dirname(cal_file); pad = jf(S1 + "/D_pad/pad.json") or {}; roll = jf(HERE + "/setting/roll_model.json") or {}; pj = jf(d + "/probe_J.json")
    fit = {}
    if os.path.exists(d + "/phase_fit.log"):
        m = re.findall(r'"n_train": (\d+),\s*"n_test": (\d+)', open(d + "/phase_fit.log").read()); fit = dict(n_train=int(m[-1][0]), n_test=int(m[-1][1])) if m else {}
    wd = jl(d + "/watchdog_grid.jsonl")
    return dict(file=cal_file, converted=c.get("converted"), model=c.get("model"), M_cam_from_ecm_mm=c.get("M"), singular_values=c.get("sv"), train_rms_mm=c.get("train_rms"), heldout_err_mm=c.get("test_err_mm"), gate_pass=c.get("gate_pass"), **fit,
                heldout_note="held-out points are at the calibration (reference) orientation only; other wrist orientations are covered by section 5 (fixed-transform rows) and by the grasp-pose feature check, not by this number",
                pin_fs_vs_ncc_mm=(c.get("pin_correction") or {}).get("fs_vs_ncc_mm"), pin_stereo_ncc=(c.get("pin_correction") or {}).get("ncc"), pin_bias_cam_mm=(c.get("pin_correction") or {}).get("bias_cam_mm"),
                TCP_tool_mm=c.get("TCP_tool_mm"), ref_orientation_xyzw=c.get("ref_orientation_xyzw"), base_cp_m=c.get("base_cp_m"), base_shift_note=c.get("base_shift_note"), frozen=list((c.get("frozen") or {}).keys()),
                ecm_js=(c.get("frozen") or {}).get("ecm_js"), suj_psm1=(c.get("frozen") or {}).get("suj_psm1"), probe_jacobian=pj if pj is None or len(json.dumps(pj)) < 1500 else "see probe_J.json",
                camera=dict(fx_px=FX, cx_px=CX, cy_px=CY, baseline_mm=BASELINE, left_right_row_offset_px=DV, image="1300 x 1024 rectified; disparity aligned with the right image"),
                depth_per_px_mm={str(z): r_(z * z / FB, 3) for z in (70, 90, 110)},
                pad=dict(rms_mm=pad.get("rms_mm"), max_resid_mm=pad.get("max_resid_mm"), n_points=pad.get("n_points"), inlier_frac=pad.get("inlier_frac"), margin_mm=pad.get("margin_mm"), base_tip_height_mm=pad.get("base_tip_height_mm"), normal_ecm=pad.get("normal")),
                roll_model=dict(fit_set_deg=roll.get("fit_set"), n_orientations_read=len(roll.get("tips") or {}), a=roll.get("a"), e_xy=roll.get("e_xy"), loo_rms_px=roll.get("loo_rms_px"),
                                note="LOO error is printed by A_check/fit_roll_*.py, not stored in the json unless loo_rms_px is present"),
                watchdog_grid_records=len(wd))


def checks(G, P, E):
    """verification classes.  status: ONLINE = implemented and decides during the run; OPERATOR = a person looked; OFFLINE = computed after the run; PROPOSED = not implemented."""
    g = G.get("grasp") or {}; r = P.get("result") or {}; C = []
    add = lambda cls, name, what, evidence: C.append(dict(cls=cls, check=name, what=what, this_run=evidence))
    add("ONLINE", "rig check (check_rig.py)", "ECM / setup joints unchanged since calibration, PSM1 enabled, arm at the base", "passed (run started)")
    add("ONLINE", "dry run before every move", "IK, joint margins, pad clearance, step size; nothing is sent unless it passes", f"{P.get('moves_sent')} placing moves, each with a dry run")
    add("ONLINE", "reach guards", "tracking error, workspace box, pad distance, no-progress, max steps", f"final rung: {(G.get('reach') or {}).get('final_status')}")
    add("ONLINE", "needle moved during descend (NCC)", "needle pixels before / after the descend", f"shift {((G.get('perception') or {}).get('needle_shift_after_descend_mm'))} mm")
    add("ONLINE", "grasp check: jaw angle / effort vs empty-jaw reference", "closed jaw stops wider / pushes harder than on the empty closure measured at the start of the same attempt",
        f"jaw_ok {g.get('jaw_ok')}; effort {r_((g.get('jaw_hold') or {}).get('eff'), 3)} vs empty {r_((g.get('jaw_empty_ref') or {}).get('eff'), 3)} (difference {r_(g.get('jaw_deff'), 3)})")
    add("ONLINE", "grasp check: image (needle moved with the jaw)", "needle pixels leave their place after the lift.  Known false positive on 2026-11-04 -> NOT used alone; not validated as a stand-alone check",
        f"grasped {g.get('grasp_check')}: {g.get('why')}")
    add("ONLINE", "held-needle detector confidence", "thin structure attached to the instrument; NCC and FS tip disparity agree within 5 px; else adjudication / fixed transform / stop", str(P.get("detections")))
    add("ONLINE", "tip jump after a rotation; height / lateral after each descent", "tolerances +-4.5 / +-3 mm height, 4 mm lateral", "see placing table")
    add("ONLINE", "machine verdict", "tip <= 2 mm lateral and 0.5..6.5 mm above the entry",
        f"height {r_(r.get('height_mm'), 1)} / lateral {r_(r.get('lateral_mm'), 1)} mm; " + ("tip PREDICTED, not seen -> the verdict is NOT a measurement" if r.get("tip_predicted") else "tip seen in both images" if r else "run stopped before the verdict"))
    add("ONLINE (logging only)", "jaw effort during placing", "slip indicator; recorded at every placing stage, no threshold acts on it", f"range {P.get('jaw_effort_range')}")
    add("OPERATOR", "final placement by eye / on the video", "needed whenever the final tip is predicted (occluded)", str(r.get("operator_verdict") or "to be filled in by the operator"))
    add("OPERATOR", "human input during the run", "tail hint, code changes between resumes, manual resumes",
        f"tail hint {[e.get('tail_hint') for e in E if e['kind'] == 'session_start' and e.get('tail_hint')] or ('none' if E else 'n/a (no events.jsonl)')}; resumes {sum(1 for s in P['stages'] if s['kind'] == 'resume_snapshot')}")
    add("OFFLINE", "this report", "FS-vs-NCC depth, fixed-transform error vs wrist rotation, timing, action counts", "e2e_report.json")
    add("OFFLINE", "hand-eye held-out error, pad plane residual, roll model LOO", "computed at calibration time, before the trials", "section 6")
    add("PROPOSED", "independent final-tip measurement under occlusion", "second view / release-and-look / tip mark; none exists", "not implemented")
    add("PROPOSED", "slip detection from needle-in-tool change", "compare successive grip fits online and stop on a jump", "not implemented (computed offline here)")
    add("PROPOSED", "hand-eye check at several wrist orientations", "probe feature seen at non-reference orientations", "not implemented")
    return C


def report(T, a):
    T = os.path.abspath(T); G, _ = grasp_part(T); P = place_part(T, a["cal"]); E = jl(T + "/events.jsonl"); tm = timing(T, G); R = G.get("reach") or {}; gc = G.get("corrective") or {}
    cor = dict(hover_corrections=gc.get("hover_corrections"), reach_rung_repeats=gc.get("reach_rung_repeats"), reach_back_to_start_steps=gc.get("reach_back_to_start_steps"),
               view_shifts=P["counts"].get("view_shift", 0), clearance_lifts=P["counts"].get("clearance_lift", 0), lateral_approach_steps=P["counts"].get("lateral_approach", 0),
               replan_snapshots=P["counts"].get("replan_snapshot", 0), retry_snapshots=P["counts"].get("retry_snapshot", 0), resumes=P["counts"].get("resume_snapshot", 0),
               rot_step_halvings=(sum(1 for e in E if e["kind"] == "corrective" and e.get("what") == "rot_step_halved") if E else len(re.findall(r"leaves the joint margins", open(T + "/log.txt").read())) if os.path.exists(T + "/log.txt") else None),
               wrist_limit_stops=(sum(1 for e in E if e["kind"] == "corrective" and e.get("what") == "wrist_limit_stop") if E else None))
    if not E: cor["note"] = "run made before events.jsonl existed: halvings / wrist-limit stops are counted from log.txt, which does not hold the wrapper's own messages -> may read 0; see e2e_*/run*.log"
    act = dict(policy_actions_real=R.get("policy_actions_real"), policy_actions_dry=R.get("policy_actions_dry"), reach_rungs_real=R.get("real_rungs"), scripted_cartesian_steps_grasp_chain=G.get("scripted_steps_total"),
               scripted_by_tag=G.get("scripted_steps"), jaw_commands=G.get("jaw_commands"), placing_moves=P["moves_sent"], placing_by_kind=P["counts"], placing_moves_note=P["moves_note"], placing_joint_substeps=P["joint_substeps"])
    fx = [x for x in P["fixed_transform"].get("rows", []) if not x["self"]]
    prop = [("Reach end error (policy, last rung)", f"{r_(R.get('final_e_mm'))} mm / {r_(R.get('final_e_rpy_deg'))} deg ({R.get('final_status')})"),
            ("Reach -> hover hand-over distance", f"{r_((R.get('handover') or {}).get('to_hover10_mm'))} mm / {r_((R.get('handover') or {}).get('to_hover10_deg'))} deg (removed by the scripted hover)"),
            ("Hover corrections", f"{gc.get('hover_corrections')}"),
            ("Tip height over the pad plane at closing", f"{r_((G.get('grasp') or {}).get('tip_pad_mm_at_close'))} mm (pad.json plane = fitted surface + margin)"),
            ("Grasp", f"grasp_check {(G.get('grasp') or {}).get('grasp_check')}, jaw effort difference {r_((G.get('grasp') or {}).get('jaw_deff'), 3)}"),
            ("Grip vs demonstration grip", f"tip {P['grip']['tip_offset_vs_demo_mm']} mm away, needle turned {r_(P['grip']['needle_rotation_vs_demo_deg'], 1)} deg (fit rms {r_(P['grip']['fit_rms_mm'])} mm)"),
            ("-> placing plan", f"orientation error of the best reachable pose {r_(P['plan']['best_reach_orientation_error_deg'], 1)} deg; rotation left in the last plan {r_(P['plan']['rotation_left_deg_last_plan'], 1)} deg"),
            ("Needle visibility during placing", f"{P['detections']}"),
            ("Blind-continuation error (fixed transform vs detection)", (f"max {max(x['tip_err_mm'] for x in fx)} mm over {len(fx)} comparisons, wrist rotation up to {max(x['wrist_rotation_deg'] for x in fx)} deg") if fx else "n/a (no second snapshot with a seen needle)"),
            ("Final tip", f"{r_(P['result']['height_mm'], 1)} mm above / {r_(P['result']['lateral_mm'], 1)} mm lateral, machine verdict {P['result']['machine_success']}, " + ("PREDICTED (not verified)" if P['result']['tip_predicted'] else "seen") if P["result"]["height_mm"] is not None else f"no result: {P['result']['stopped']}")]
    if P["result"].get("measured_offline"): mo = P["result"]["measured_offline"]; prop.append(("Final tip MEASURED offline on the last snapshot", f"{mo['height_mm']} mm above / {mo['lateral_mm']} mm lateral -> {'success' if mo['lateral_mm'] <= 2 and 0.5 <= mo['height_mm'] <= 6.5 else 'NOT a success'}; {mo.get('note')}"))
    if P["result"].get("final_tip_by_eye"): prop.append(("Final tip read by eye on the last snapshot", str(P["result"]["final_tip_by_eye"])))
    if P["result"].get("operator_verdict"): prop.append(("OPERATOR verdict", str(P["result"]["operator_verdict"])))
    J = dict(run=T, generated=time.strftime("%Y-%m-%dT%H:%M:%S"), needle_radius_nominal_mm=a["radius"], outcome=dict(reach=R.get("final_status"), grasp=(G.get("grasp") or {}).get("grasp_check"), place=P["result"]),
             propagation=prop, timing=tm, actions=act, corrective=cor, perception=dict(grasp_stage=G.get("perception"), placing=dict(detections=P["detections"], ncc_vs_fs_depth_mm=P["ncc_vs_fs_depth_mm"], fs=P["fs"], stages=P["stages"]),
             fixed_transform=P["fixed_transform"], foundationpose="not used by this chain (needle: needle_detect + FoundationStereo + NCC; held needle: tools/held_needle.py) -> no FoundationPose error can be reported from these runs"),
             calibration=calibration(a["cal"]), policy=dict(reach=dict(limits=R.get("limits"), action_dim=R.get("action_dim"), policy_period_s=R.get("policy_period_s"), actor_sha256=R.get("actor_sha256"), logged_fields=R.get("logged_fields")),
             not_in_run_data="observation normalisation, training ranges and initialisation ranges are in the training configuration, not in the trial logs"), checks=checks(G, P, E), grasp_detail=G, events=len(E))
    json.dump(J, open(T + "/e2e_report.json", "w"), indent=1, default=str); open(T + "/e2e_report.md", "w").write(markdown(J)); return J


def markdown(J):
    o = []; w = o.append; P = J["perception"]; tm = J["timing"]; A = J["actions"]; C = J["calibration"]; G = P["grasp_stage"] or {}
    w(f"# End-to-end report: {os.path.basename(J['run'])}\n\n{J['run']}  (generated {J['generated']})\n")
    w("## 1 Outcome and error propagation\n\n| stage / quantity | value |\n|---|---|"); [w(f"| {k} | {v} |") for k, v in J["propagation"]]
    w("\n## 2 Execution time\n"); w(f"- source for placing: {tm['source']}")
    w(f"- Reach + Grasp chain: {na(tm.get('reach_grasp_total_s'), 'no timing line')} s  {json.dumps(tm.get('grasp_chain_s'))}")
    w(f"- Placing, active: {tm.get('place_active_s')} s; wall {tm.get('place_wall_s')} s; interruptions (> {GAP:.0f} s): {tm.get('interruptions')}")
    if tm.get("stage_s"): w(f"- placing per stage type: {tm['stage_s']}; FoundationStereo calls {tm.get('fs_s')} s")
    w(f"- end to end, active: {na(tm.get('end_to_end_active_s'), 'missing part')} s")
    w("\n## 3 Actions\n"); w(f"- RL policy actions sent to the robot: {A['policy_actions_real']} in {A['reach_rungs_real']} rungs (dry-run rollout before sending: {A['policy_actions_dry']})")
    w(f"- scripted Cartesian steps in the grasp chain: {A['scripted_cartesian_steps_grasp_chain']}  {A['scripted_by_tag']}"); w(f"- jaw commands: {A['jaw_commands']}")
    w(f"- placing moves: {A['placing_moves']} ({A['placing_moves_note']})  {A['placing_by_kind']}; joint sub-steps {A['placing_joint_substeps']}")
    w("\n## 4 Corrective movements and interventions\n"); [w(f"- {k}: {v}") for k, v in J["corrective"].items()]
    w("\n## 5 Perception\n"); w(f"- FoundationPose: {P['foundationpose']}")
    w(f"- lying needle: height of the fitted needle above the pad {r_(G.get('needle_height_above_pad_mm'))} mm (ideal 0: the needle lies on the pad); fitted radius {r_(G.get('fitted_radius_mm'))} mm"
      + (f" vs nominal {J['needle_radius_nominal_mm']} mm" if J["needle_radius_nominal_mm"] else " (nominal radius not given: --needle-radius-mm)"))
    w(f"- points from: {G.get('needle_points_source')}"); w(f"- jaw template: mode {G.get('template_mode')} ({G.get('template_fallback_why')}), stereo NCC {r_(G.get('template_stereo_ncc'), 3)}")
    w(f"- FoundationStereo: grasp stage wall {G.get('fs_wall_s')} s / inference {G.get('fs_infer_s')} s; placing {P['placing']['fs']}")
    w(f"- NCC vs FS tip depth where the held needle was seen: {P['placing']['ncc_vs_fs_depth_mm']}"); w(f"- held-needle detections: {P['placing']['detections']}")
    w("\n| snapshot | kind | time | needle | NCC-FS px | depth diff mm | jaw effort | reason |\n|---|---|---|---|---|---|---|---|")
    for s in P["placing"]["stages"]: w(f"| {s['name']} | {s['kind']} | {s['time']} | {s['needle']} | {r_(s['ncc_minus_fs_px'], 1)} | {r_(s['ncc_vs_fs_depth_mm'])} | {r_(s['jaw_eff'], 3)} | {s['why'] or ''} |")
    w("\nFixed needle-in-tool prediction vs detection (error made when continuing blind):\n\n| grip fit | snapshot | wrist rotation deg | tool translation mm | tip error px | tip error mm | error in camera x,y,z mm |\n|---|---|---|---|---|---|---|")
    for x in P["fixed_transform"].get("rows", []):
        if not x["self"]: w(f"| {x['fit']} | {x['snapshot']} | {x['wrist_rotation_deg']} | {x['tool_translation_mm']} | {x['tip_err_px']} | {x['tip_err_mm']} | {x['tip_err_cam_mm']} |")
    w(f"\n{P['fixed_transform'].get('note', P['fixed_transform'].get('error'))}")
    w("\n## 6 Calibration\n"); w(f"- hand-eye ({C['converted']}): train rms {r_(C['train_rms_mm'], 3)} mm ({C.get('n_train')} points), held-out {[r_(v) for v in (C['heldout_err_mm'] or {}).values()]} mm ({C.get('n_test')} points); {C['heldout_note']}")
    w(f"- pin feature FS vs NCC: {r_(C['pin_fs_vs_ncc_mm'])} mm (NCC {r_(C['pin_stereo_ncc'], 2)}); depth per pixel of disparity: {C['depth_per_px_mm']} mm at Z = 70 / 90 / 110 mm")
    w(f"- pad plane: {C['pad']}"); w(f"- roll model: {C['roll_model']}"); w(f"- TCP in tool frame (mm): {C['TCP_tool_mm']}; camera: {C['camera']}"); w(f"- M (camera mm from [ECM mm, 1]): {C['M_cam_from_ecm_mm']}")
    w(f"- frozen during the session: {C['frozen']}; base pose (m): {C['base_cp_m']}; {C['base_shift_note']}")
    w("\n## 7 Policy interface (from the Reach log)\n"); w(f"- {J['policy']['reach']}"); w(f"- {J['policy']['not_in_run_data']}")
    w("\n## 8 Verification classes\n\n| class | check | what it tests | this run |\n|---|---|---|---|"); [w(f"| {c['cls']} | {c['check']} | {c['what']} | {c['this_run']} |") for c in J["checks"]]
    return "\n".join(o) + "\n"


def main():
    av = sys.argv[1:]; a = dict(cal=S1 + "/C_r6cal/calibration_tcp.json", radius=None)
    if "--cal" in av: i = av.index("--cal"); a["cal"] = av[i + 1]; del av[i:i + 2]
    if "--needle-radius-mm" in av: i = av.index("--needle-radius-mm"); a["radius"] = float(av[i + 1]); del av[i:i + 2]
    if not av: sys.exit(__doc__)
    rows = []
    for T in av:
        J = report(T, a); print("written:", os.path.abspath(T) + "/e2e_report.md"); tm = J["timing"]; pr = J["outcome"]["place"]; fx = [x for x in J["perception"]["fixed_transform"].get("rows", []) if not x["self"]]
        rows.append(dict(run=os.path.basename(os.path.abspath(T)), reach=J["outcome"]["reach"], reach_e_mm=r_((J["grasp_detail"].get("reach") or {}).get("final_e_mm")), grasp=J["outcome"]["grasp"], place_machine=pr["machine_success"], tip_predicted=pr["tip_predicted"],
                         height_mm=r_(pr["height_mm"]), lateral_mm=r_(pr["lateral_mm"]), stopped=pr["stopped"], reach_grasp_s=tm.get("reach_grasp_total_s"), place_active_s=tm.get("place_active_s"), e2e_active_s=tm.get("end_to_end_active_s"),
                         policy_actions=J["actions"]["policy_actions_real"], scripted_steps=J["actions"]["scripted_cartesian_steps_grasp_chain"], placing_moves=J["actions"]["placing_moves"],
                         corrective_total=sum(v for k, v in J["corrective"].items() if isinstance(v, (int, float)) and k != "reach_back_to_start_steps"), resumes=J["corrective"]["resumes"],
                         seen=J["perception"]["placing"]["detections"]["seen"], predicted=J["perception"]["placing"]["detections"]["predicted"] + J["perception"]["placing"]["detections"]["not seen"],
                         ncc_fs_depth_max_mm=J["perception"]["placing"]["ncc_vs_fs_depth_mm"]["max"], fixed_err_max_mm=max((x["tip_err_mm"] for x in fx), default=None)))
    if len(rows) > 1:
        with open("e2e_summary.csv", "w", newline="") as f: wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        print("written: e2e_summary.csv")
    else: print(open(os.path.abspath(av[0]) + "/e2e_report.md").read())


if __name__ == "__main__":
    main()
