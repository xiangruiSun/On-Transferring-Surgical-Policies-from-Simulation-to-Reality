# Setting 2 — placing trial 07 (2026-11-05) — RESULT: success (user)
Start (user accepted): wrist 100/20/-70; j0 -1.2099, j1 -0.3922, ins 152.33 mm (start move sent twice: start_move then start_move2). Same grasp as trials 01-06 (grip 170.8 deg); calibration in ../trial01/calibration_setting2.
Before the start move: retracted 2 x 3 mm from the trial 06 placed pose.
Placing: waypoint at the calibration pose (wp, path clearance min 9.8 mm) -> best reachable orientation (br, 20.8 deg by the model, wrist pitch/yaw 3 deg margin) -> phase2 to 8 mm (c1, --ins-eff 1.0; 23 steps, insertion effort change -0.81 = pull-out friction) -> settling move 0.6 mm (c1b) -> 3.5 mm (c2; 10 steps, no guard trips, insertion effort change 0.062).
Final (final/): q -1.4128 -0.2989 158.84 mm, wrist -31.1/-72.2/76.6, jaw -0.233; tip read by eye at right (935.3, 794.2), left (821.0, 795.7).
Stereo metric (tip_metric.py): ~4.0 mm above the entry (3.2-4.8 for +-1 px disparity), lateral 0.2 mm. Trial 06 for comparison: 5.3 mm, 0.4 mm.
