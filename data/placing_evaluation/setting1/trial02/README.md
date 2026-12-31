# Setting 1 — placing trial 02 (2026-11-05) — RESULT: success (user)

Entry = right blue sticker (user). Same setting-1 calibration as trial 01 (see ../trial01/calibration_setting1/).

## Steps
1. user grasped the needle by hand; jaw clamped slowly to -0.25 rad (measured -0.223, effort -0.29)
2. snapshot + FoundationStereo depth (`placing/snap0`), site frame (`placing/m/measure.json`, entry = smaller-area sticker = right), grip (`placing/grip.json`: 48 deg from the taught demo, shape rms 0.31 mm), pad-only depth (`placing/padsnap`)
3. phase 1 `place_repro.py --lift 15`: lift + hover (`placing/r1/hover`), wrist [136.7, 1.1, -28.7] deg
4. hover correction `phase2.py`: tip measured in stereo (right 1096,667 / left 973,669) -> 8 mm above the entry (`placing/c1`)
5. tip re-measured (right 1048.7,422.8 / left 928.8,424; it was ~1.7 mm from the prediction) -> 2 mm above the entry (`placing/c2`)
6. final (stereo, read by eye): tip ~17 px (~0.8 mm) from the entry-sticker centre, ~1.2 mm above the sticker surface; guards never triggered (insertion effort change <= 0.06, jaw effort -0.22)

## Folders
- `recording/` rosbag (robot data, no images) + stills: start, hover, tip_h8, tip_h2, end
- `placing/` all inputs, outputs, logs and dry runs
- `code/` scripts used (copies)
