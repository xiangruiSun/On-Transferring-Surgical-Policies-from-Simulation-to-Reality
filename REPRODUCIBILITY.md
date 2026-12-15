# Physical evaluation and implementation parameters

The paper reports separate Reach, Grasp and Place evaluations. The automated demonstration in full_run/trial_auto.py has its own machine verdict. The paper uses the stage criteria below.

## Initialization and calibration

- Use the PSM1 and stereo ECM setup described in [the setup guide](full_run/README.md). Start Reach at the calibrated base pose with empty jaws and a needle visible in both views. For Place, localize the entry marker and initialize the held needle relative to the gripper from a reliable observation. Pose propagation during occlusion assumes a fixed grasp.
- Repeat camera–robot registration and the roll fit after ECM or setup-joint motion. Moving only the phantom requires updating the pad surface and entry site. Moving the needle requires a new pose estimate.
- [Example calibration](S1/C_r6cal/calibration_tcp.json) stores the affine map as a 4 × 3 matrix M. Multiply the row vector [x, y, z, 1] in ECM coordinates (mm) by M to obtain camera coordinates (mm). The example tool-frame TCP offset is (−2.70, 1.08, 23.81) mm. Use the local fit for each setup. The same file records the reference orientation, base transform, ECM joints and PSM1 setup transform.

## Reach policy

The simulation reset bounds are relative to nominal poses. Needle x and y each vary by ±3 mm. The yaw range expands from ±30° to ±45°. The gripper starts within ±5 mm along each translation axis. See the [needle reset configuration](https://github.com/xiangruiSun/surgical-rl-only/blob/main/src/SurgicAI/RL/needle_reset_ranges.py) and [Approach environment](https://github.com/xiangruiSun/surgical-rl-only/blob/main/src/SurgicAI/RL/Approach_env.py).

The Reach observation concatenates the current pose, goal and pose difference before normalization. The adapter applies the training step scales to the normalized motion components. The [Reach wrapper](S1/code/attempt.py) schedules a dry run followed by command gains of 0, 0.5 and 1. The paper scores Reach within 5 mm and 15° of the approach goal over at most 200 actions. The 20 repeats use a fixed configuration.

## Verification and scoring

- Online checks. In [attempt.py](S1/code/attempt.py), grasp_check compares jaw position and effort against an empty closure after a two-second hold. The thresholds are Δq ≥ 0.0015 rad and Δeffort ≤ −0.015 in the recorded effort units. When a needle trace is detected on the pad, the symmetric mean nearest-point distance to the initial trace must be at least 15 pixels. A smaller distance triggers rejection. When no trace is detected, the decision uses jaw feedback alone.
- Physical outcomes. Grasp success requires retention through lift and the two-second hold. For Place, the operator assesses the retained needle’s position and orientation at the entry site after settling. Loss of visibility that prevents assessment counts as failure.
- Offline analysis. Failure categories, closure-roll groups, surface-height groups and workspace maps summarize recorded outcomes. The roll comparison uses the 47 of 50 grasp trials with a recorded closure roll.
