# Setting 1 — placing trial 03 (2026-11-05) — RESULT: success (user)

Entry = right blue sticker (user). Same setting-1 calibration as trial 01 (../trial01/calibration_setting1/).

## Steps
1. user grasped the needle by hand; jaw clamped to -0.25 rad (effort -0.24). Start pose: jaw ~2 mm above tissue, shaft crossing the left of the image, needle nearly edge-on.
2. `cp_step.py` 8 mm sideways for a view (`placing/snap0`; first snap `snap0_out_of_view`); stickers measured — the shaft was detected as a blob, removed (Z < 60 mm; original kept as `m/measure_with_shaft_blob.json`)
3. retract 15 mm along the shaft; phase 1 `place_repro.py` WITHOUT grip correction (hinge high above the site) -> `placing/r1a/hover`
4. `cp_step.py` 10 mm for a clear needle view (`placing/gview`); grip from explicit wide-range stereo points (`grip_fit_pts.py`): 168 deg from the demo, shape rms 0.78 mm (agrees with 172 deg from the first view)
5. learned orientation unreachable with this grip (no IK within wrist limits); closest reachable orientation 28.6 deg off (`best_reach.py`, `placing/br`, 186 deg roll, min clearance 4.2 mm)
6. hover correction `phase2.py`: 8 mm (`placing/c1`), 2 mm (`placing/c2`); measured ~5 mm, extra move (`placing/c3_dry`) stopped by the insertion-effort guard (+0.40) at contact; retracted 1.5 mm (`placing/final`)
7. final (stereo, by eye): tip ~0.6 mm lateral from the entry, ~1-2.6 mm above; needle ~29 deg from the taught angle (workspace limit for this grip)

## Folders
- `recording/` rosbag (robot data, no images) + stills
- `placing/` all inputs, outputs, logs, dry runs
- `code/` scripts used (copies), incl. new best_reach.py, grip_fit_pts.py
