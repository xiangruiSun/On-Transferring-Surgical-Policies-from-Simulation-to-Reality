# Trial recorder: stereo video, robot data and evaluation metrics

Records one trial from both endoscope cameras together with the robot state, operator marks and the calibration in use,
and computes quantitative metrics with confidence intervals offline.

The recorder is **read-only toward the robot**: it subscribes to topics and never publishes. `run` starts the trial command given
after `--`; that command is what moves the robot.

## Usage

```bash
cd full_run/tools/rec
# terminal 1: record, run the trial, close and check the recording
python3 e2e_rec.py run E01 --setting S1 --config C1 --occlusion none -- python3 trial_auto.py
# terminal 2: one key = one time-stamped event (c contact, i intervention, s slip, d drop, e e-stop, o occlusion, n note)
python3 e2e_rec.py keys
# after the trial: operator assessment; judge the grasp before looking at the automatic grasp check
python3 e2e_rec.py verdict
# side-by-side review video with time, stage and marks
python3 rec_review.py ../../rec_cases/<case>
# all trials: trials.csv (one row per trial), summary.md / summary.json (with intervals)
source /opt/ros/jazzy/setup.bash; source ~/ros2_ws/install/setup.bash
python3 rec_stats.py ../../rec_cases/2* --out ../../rec_cases/stats
```

`start` / `stop` record by hand, `still <tag> --ref "known value"` saves a static stereo pair with the robot state, `status` shows
what is running. Give `--independent 0` for a resumed trial or a needle that was not re-laid. **The keys do not stop the robot: use
the e-stop first and mark afterwards.**

## Recorded data

`full_run/rec_cases/<date_time_label>/` (set `E2E_CASES` to change the location)

| file | content |
|---|---|
| `video/left.mp4`, `right.mp4` | unrectified stereo images, 1300 × 1024, H.264 (crf 16), no text burnt in |
| `video/*_frames.csv` | header time stamp of every frame. This is the time base; the mp4 is only nominally 30 fps |
| `bag/` | PSM1 joints, pose, effort and jaw, motion commands, ECM, setup joints, states and errors (mcap) |
| `start/`, `end/`, `stills/` | rectified stereo pair (8-frame mean), robot state, camera_info |
| `params/`, `manifest.json` | calibration, pad plane, entry site, roll model; SHA-256 of the code used |
| `marks.jsonl`, `operator.json` | live marks and the assessment after the trial; unknown is stored as null |
| `console.log`, `run_copy/` | time-stamped trial output, events and result |
| `check.json`, `metrics.json` | integrity check, metrics of this trial |

Nothing is deleted or overwritten, whatever the exit code of the trial. If a recorder process fails, a warning is printed and marked;
the trial is not interrupted.

The cameras are not hardware-synchronised, so pair frames by time stamp. Bench test with live cameras and a stationary robot (41 s):
29.97 fps per eye, no lost frames, left–right offset 11.9 ms (median) and 12.6 ms (maximum); about 280 MB per minute and eye.

## Metrics

| metric | source |
|---|---|
| needle position error: height, lateral, 3D | tip seen in the final stereo pair against the entry site; a predicted tip gives no error value |
| needle orientation error | kinematic: reached tool orientation against the taught needle pose for this grip; visual: needle plane in the final pair, once with FoundationStereo and once with NCC depth |
| execution time | Reach + Grasp, Place, total, total of successful trials, time the tool was moving |
| actions and corrections | policy actions, scripted steps, placing moves, corrective movements, tool path length |
| safety | software stops with reasons, operator interventions, slips, drops, dVRK faults |
| unintended contacts | operator marks and video review. Effort transients are listed only as places to look at |
| stereo depth consistency | FoundationStereo against NCC at the needle tip, grouped by occlusion tag and by visible needle length |
| calibration and kinematics | tip carried by kinematics and hand–eye calibration against the tip seen in stereo, grouped by wrist rotation |
| grasp verification | image check, jaw check and combined decision against the operator: TP, FP, FN, TN, sensitivity, specificity |

Intervals are Wilson for proportions, t for means, exact Poisson for event counts, and a bootstrap over trials for per-snapshot errors.
Every independent trial counts, including stopped and failed ones. Exclusions need a written reason and are listed. Operator and machine
verdicts are reported separately. The scoring criteria of the paper are in [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md).

## Limits

- The tip is measured with the same stereo camera that guides the robot. FoundationStereo against NCC shows agreement, not absolute
  accuracy; that needs an object of known size (`still --ref`).
- The needle plane from a single view is weak. If the FoundationStereo and NCC values differ a lot, use the kinematic error.
- This automated chain does not use FoundationPose, so nothing here measures it.
- Per-stage placing times and corrective movements are read from `events.jsonl`. The `trial_auto.py` in this repository does not write
  that file; time is then estimated from file times, and stop reasons are not available.
- The recorder has been tested on live cameras with a stationary robot, not yet in a moving trial.
