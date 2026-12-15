#!/usr/bin/env python3
"""Trial recorder for quantitative evaluation (2026-12-15).  READ-ONLY toward the robot: it subscribes, it never publishes; the trial code is not touched.

  e2e_rec.py run <label> [tags] -- <trial command>   record, run the trial command, stop recording when it ends (the trial command is what moves the robot)
  e2e_rec.py start <label> [tags]  |  stop           the same by hand
  e2e_rec.py keys                                    second terminal: one key = one time-stamped operator mark
  e2e_rec.py mark <kind> [note]                      one mark from a command line
  e2e_rec.py still <tag> [--ref "known value"]       static stereo pair + robot state (8-frame mean), for calibration / perception checks
  e2e_rec.py verdict [case]                          operator questions after the trial (grasp, placing, contacts, interventions ...)
  e2e_rec.py status

tags: --setting S  --config C (robot configuration)  --occlusion none|partial|full  --independent 0|1 (0 = resumed / needle not re-laid)  --note "..."
Case folder: rec_cases/<date_time_label>/   video/ bag/ start/ end/ stills/ params/ marks.jsonl console.log manifest.json operator.json
Nothing is ever deleted or overwritten, whatever the trial's exit code is."""
import argparse, glob, hashlib, json, os, re, select, shutil, signal, subprocess, sys, termios, threading, time, tty

REC = os.path.dirname(os.path.abspath(__file__)); RUN = os.path.dirname(os.path.dirname(REC)); CASES = os.environ.get("E2E_CASES", RUN + "/rec_cases"); CUR = CASES + "/.current.json"
S1 = os.path.expanduser("~/rl_live/sim2real_20261106/S1"); STILL = REC + "/still.py"
CONTRACT = os.path.expanduser("~/Desktop/surgicai_grasp_integration/surgic_ai_deployment_unpublished/deploy/surgicai_rl_deploy/contract.py")
ROS = "source /opt/ros/jazzy/setup.bash; source ~/ros2_ws/install/setup.bash; export ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT FASTDDS_BUILTIN_TRANSPORTS=UDPv4; "
KEYS = {"c": "contact", "i": "intervention", "s": "slip", "d": "drop", "e": "estop", "g": "grasp_seen", "p": "place_seen", "o": "occlusion", "n": "note"}; MIN_GB = 20


def say(*a): print(time.strftime("[rec %H:%M:%S]"), *a, flush=True)
def cur(): return json.load(open(CUR)) if os.path.exists(CUR) else None
def alive(p):
    try: os.kill(p, 0)
    except OSError: return False
    try: return open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError: return False
def jd(p, o): json.dump(o, open(p, "w"), indent=1, ensure_ascii=False)
def ros(cmd, log): return subprocess.Popen(["bash", "-c", ROS + "exec " + cmd], stdin=subprocess.DEVNULL, stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def still(d):
    """never raises: a missing still must not prevent a trial from being recorded / closed"""
    try: r = subprocess.run(["bash", "-c", ROS + f'python3 -u "{STILL}" "{d}"'], capture_output=True, text=True, timeout=40); ok = r.returncode == 0
    except Exception as e: ok = False; r = e
    if not ok: say("WARNING: still incomplete:", d, str(getattr(r, "stdout", r))[-200:])
    return ok


def params(D):
    """calibration, pad, site, roll model, training contract and code hashes AS THEY ARE NOW (they are overwritten at the next calibration)"""
    P = D + "/params"; os.makedirs(P); H = {}; miss = []
    ta = next((p for p in (RUN + "/trial_auto_v3.py", RUN + "/trial_auto.py") if os.path.exists(p)), None); m = re.search(r'SITE = HERE \+ "/([\w]+)/site', open(ta).read()) if ta else None; st = m[1] if m else None
    src = {"calibration_tcp.json": S1 + "/C_r6cal/calibration_tcp.json", "phase_fit.log": S1 + "/C_r6cal/phase_fit.log", "pad.json": S1 + "/D_pad/pad.json", "measure.json": f"{RUN}/{st}/site/measure.json", "measure.png": f"{RUN}/{st}/site/measure.png",
           "roll_model.json": RUN + "/setting/roll_model.json", "learned.json": S1 + "/P_place/learned.json", "contract.py": CONTRACT}
    for k, p in src.items():
        if os.path.exists(p): shutil.copy2(p, f"{P}/{k}"); H[p] = sha(p)
        else: miss.append(p)
    for p in sorted(glob.glob(RUN + "/trial_auto*.py") + glob.glob(RUN + "/run*.py") + glob.glob(RUN + "/tools/*.py") + glob.glob(RUN + "/tools/v3/*") + glob.glob(REC + "/*.py") + glob.glob(S1 + "/code_visroll/*.py") + glob.glob(S1 + "/P_place/*.py")):
        if os.path.isfile(p): H[p] = sha(p)
    return dict(setting_dir=st, sha256=H, missing=miss)


def start(a):
    c = cur()
    if c and any(alive(p) for p in c["pids"].values()): sys.exit(f"ALREADY RECORDING: {c['dir']}  (e2e_rec.py stop)")
    os.makedirs(CASES, exist_ok=True); free = shutil.disk_usage(CASES).free / 1e9
    if free < MIN_GB: sys.exit(f"REFUSED: only {free:.0f} GB free")
    D = f"{CASES}/{time.strftime('%Y%m%d_%H%M%S')}_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.label)}"; os.makedirs(D + "/video")
    man = dict(label=a.label, setting=a.setting, config=a.config, occlusion=a.occlusion, independent=bool(a.independent), note=a.note, t_start=time.time(), start=time.strftime("%Y-%m-%dT%H:%M:%S"), command=getattr(a, "cmd", None), run_dir=None, params=params(D),
               video=dict(source="/jhu_daVinci/{left,right}/image_raw, unrectified; camera_info is in start/state.json", sync="the two cameras are NOT hardware-synchronised: pair frames by header_stamp", reference_eye_of_perception="right topic"))
    jd(D + "/manifest.json", man); still(D + "/start")
    P = {s: ros(f'python3 -u "{REC}/rec_stereo.py" "{D}/video" {s}', f"{D}/video/{s}.log") for s in ("left", "right")}
    P["bag"] = ros(f'ros2 bag record -s mcap -o "{D}/bag" --topics {" ".join(dict.fromkeys(open(REC + "/topics.txt").read().split()))}', D + "/bag.log")
    jd(CUR, dict(dir=D, pids={k: p.pid for k, p in P.items()})); t = time.time(); ok = {}
    while time.time() - t < 15:
        time.sleep(0.5); ok = health(D, {k: p.pid for k, p in P.items()})
        if all(ok.values()): break
    if not all(ok.values()): stop(); sys.exit(f"NOT RECORDING {[k for k, v in ok.items() if not v]} -> recorder closed, do not start the trial; see {D}")
    say("recording left + right + bag ->", D); return D


def health(D, pids):
    o = {}
    for s in ("left", "right"):
        try: j = json.load(open(f"{D}/video/{s}_status.json")); o[s] = alive(pids[s]) and not j["error"] and j["frames"] > 5 and time.time() - j["last_wall"] < 3
        except Exception: o[s] = False
    o["bag"] = alive(pids["bag"]) and bool(glob.glob(D + "/bag/*.mcap")); return o


def mark(kind, note="", t=None, who="operator"):
    c = cur() or sys.exit("nothing is being recorded"); r = dict(t=t or time.time(), kind=kind, note=note, by=who); open(c["dir"] + "/marks.jsonl", "a").write(json.dumps(r, ensure_ascii=False) + "\n"); say("mark:", kind, note); return r


def keys():
    cur() or sys.exit("nothing is being recorded"); print("  ".join(f"[{k}] {v}" for k, v in KEYS.items()), "  [q] quit\nThe time is taken at the key press.  These keys do NOT stop the robot: use the e-stop first, mark afterwards.")
    fd = sys.stdin.fileno(); old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while cur():
            if not select.select([fd], [], [], 0.5)[0]: continue
            k = os.read(fd, 1).decode(errors="ignore").lower(); t = time.time()
            if k == "q": break
            if k not in KEYS: continue
            note = ""
            if k == "n": termios.tcsetattr(fd, termios.TCSADRAIN, old); note = input("note: "); tty.setcbreak(fd)
            if cur(): mark(KEYS[k], note, t)
    finally: termios.tcsetattr(fd, termios.TCSADRAIN, old)


def link_run(D, man):
    """find the folder written by trial_auto*.py in its own console output, keep a copy of its small result files"""
    log = open(D + "/console.log", errors="replace").read() if os.path.exists(D + "/console.log") else ""; m = re.findall(r"data -> (\S+)", log); r = m[-1] if m else None; k = re.findall(r"recorded as (T\d+)", log)
    if k: r = f"{RUN}/trials/{k[-1]}"
    man["run_dir"] = r; a = re.findall(r"grasp attempt A(\d+)", log); man["grasp_attempt"] = f"{S1}/F_attempts/A{a[-1]}_Prep" if a else None
    if r and os.path.isdir(r):
        for f in ("events.jsonl", "result.json", "VERDICT.txt", "STOPPED.txt"):
            if os.path.exists(f"{r}/{f}"): os.makedirs(D + "/run_copy", exist_ok=True); shutil.copy2(f"{r}/{f}", D + "/run_copy/")


def stop(rc=None):
    c = cur()
    if not c: return say("nothing is being recorded")
    D, P = c["dir"], c["pids"]; ok = health(D, P); man = json.load(open(D + "/manifest.json")); man["t_stop"] = time.time(); still(D + "/end")
    for p in P.values():
        if alive(p): os.kill(p, signal.SIGTERM)           # rosbag2 in the background ignores SIGINT; it flushes on SIGTERM
    t = time.time()
    while any(alive(p) for p in P.values()) and time.time() - t < 120:
        for p in P.values():
            try: os.waitpid(p, os.WNOHANG)
            except ChildProcessError: pass
        time.sleep(0.2)
    left = [k for k, p in P.items() if alive(p)]; man.update(recorders_alive_at_stop=ok, not_closed=left, exit_code=rc); link_run(D, man); jd(D + "/manifest.json", man)
    if left: say(f"ERROR: {left} still running after 120 s, pids {P}; recording left open")
    else: os.remove(CUR)
    r = subprocess.run([sys.executable, REC + "/rec_check.py", D], capture_output=True, text=True); print((r.stdout + r.stderr).strip(), flush=True); say("closed ->", D); say("now:  e2e_rec.py verdict"); return D


def run(a):
    if not a.cmd: sys.exit("run needs:  -- <trial command>")
    D = start(a); P = cur()["pids"]; rc = None; lost = set(); old = signal.signal(signal.SIGINT, lambda *_: say("Ctrl-C goes to the trial; recording continues until it has ended"))
    try:
        p = subprocess.Popen(a.cmd, cwd=RUN, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED="1"), preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        def watch():
            while p.poll() is None:
                time.sleep(2)
                for k, v in health(D, P).items():
                    if not v and k not in lost: lost.add(k); say(f"WARNING: recorder '{k}' has stopped delivering; the trial is NOT interrupted"); mark("recorder_lost", k, who="recorder")
        threading.Thread(target=watch, daemon=True).start()
        with open(D + "/console.log", "a") as f:
            for l in p.stdout: sys.stdout.write(l); sys.stdout.flush(); f.write(f"{time.time():.3f} {l}"); f.flush()
        rc = p.wait()
    finally: stop(rc); signal.signal(signal.SIGINT, old)
    return rc


def verdict(case):
    D = case or sorted(d for d in glob.glob(CASES + "/2*") if os.path.isdir(d))[-1]; D = D if os.path.isdir(D) else f"{CASES}/{D}"; print("case:", D, "\nEnter = not known (stored as null, never as 'no')")
    def ask(q, kind):
        while True:
            s = input(q + " ").strip().lower()
            if not s: return None
            if kind == "yn" and s in ("y", "n"): return s == "y"
            if kind == "int" and s.isdigit(): return int(s)
            if kind == "txt": return s
    M = [json.loads(l) for l in open(D + "/marks.jsonl")] if os.path.exists(D + "/marks.jsonl") else []; print("marks during the trial:", {k: sum(m["kind"] == k for m in M) for k in sorted({m["kind"] for m in M})} or "none")
    o = dict(t=time.time(), reached=ask("Reach: jaw over the needle? y/n", "yn"), needle_in_jaw=ask("Grasp, by eye after the lift, WITHOUT looking at grasp_check: needle held? y/n", "yn"), placed=ask("Placing: tip at the entry, orientation acceptable? y/n", "yn"),
             unintended_contacts=ask("unintended contacts (tool / needle with phantom or anything else), number:", "int"), interventions=ask("operator interventions (e-stop, hand on the arm, manual command), number:", "int"), slips=ask("needle slips in the jaw, number:", "int"),
             dropped=ask("needle dropped? y/n", "yn"), tip_hidden_at_end=ask("needle tip hidden in the final view? y/n", "yn"), excluded_reason=ask("protocol violation that excludes this trial (empty = counts):", "txt"), note=ask("note:", "txt"))
    f = D + "/operator.json"
    if os.path.exists(f): os.rename(f, D + time.strftime("/operator_before_%Y%m%d_%H%M%S.json"))
    jd(f, o); say("written:", f)


def main():
    av = sys.argv[1:]; cmd = None
    if "--" in av: i = av.index("--"); cmd = av[i + 1:]; av = av[:i]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="do", required=True)
    for n in ("run", "start"):
        q = sp.add_parser(n); q.add_argument("label"); q.add_argument("--setting"); q.add_argument("--config"); q.add_argument("--occlusion", choices=("none", "partial", "full")); q.add_argument("--independent", type=int, choices=(0, 1), default=1); q.add_argument("--note", default="")
    sp.add_parser("stop"); sp.add_parser("keys"); sp.add_parser("status"); q = sp.add_parser("mark"); q.add_argument("kind", choices=sorted(KEYS.values())); q.add_argument("note", nargs="*"); q = sp.add_parser("still"); q.add_argument("tag"); q.add_argument("--ref")
    q = sp.add_parser("verdict"); q.add_argument("case", nargs="?"); a = ap.parse_args(av); a.cmd = cmd
    if a.do == "run": sys.exit(run(a) or 0)
    elif a.do == "start": start(a)
    elif a.do == "stop": stop()
    elif a.do == "keys": keys()
    elif a.do == "mark": mark(a.kind, " ".join(a.note))
    elif a.do == "verdict": verdict(a.case)
    elif a.do == "still":
        c = cur(); d = (c["dir"] + "/stills/" if c else CASES + "/static/") + time.strftime("%Y%m%d_%H%M%S_") + re.sub(r"[^A-Za-z0-9_.-]", "_", a.tag); os.makedirs(d); ok = still(d); jd(d + "/tag.json", dict(tag=a.tag, reference=a.ref, t=time.time())); sys.exit(0 if ok else 1)
    else:
        c = cur(); print(f"RECORDING {c['dir']} {health(c['dir'], c['pids'])}" if c else "idle"); print(f"{len(glob.glob(CASES + '/2*'))} cases, {shutil.disk_usage(RUN).free / 1e9:.0f} GB free")


if __name__ == "__main__": main()
