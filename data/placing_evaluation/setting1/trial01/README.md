# Setting 1 — placing trial 01 (2026-11-05) — RESULT: success (user)

Task: autonomous placing of a hand-grasped needle at the entry site (right blue sticker), real dVRK PSM1 (ProGrasp).

## Timeline
- 14:19  Setting-1 hand-eye calibration passed (test 0.41 / 0.26 / 0.65 mm, rms 0.13) -> `calibration_setting1/`
- user grasped the needle by hand; jaw clamped to -0.25 rad (effort -0.30)
- 14:32  recording part 1 started (`recording/part1_*`, includes video until it was deleted on request; robot data kept)
- site frame + grip measured (`placing/snap0`, `placing/m/measure.json`, `placing/grip.json`: grip 52 deg from the taught demo, rms 0.37 mm)
- phase 1 (`place_repro.py --lift 15`): lift + move to hover (`placing/r1/hover`)
- phase 2 (straight descent) stopped at step 26/30 by the insertion-effort guard: needle tip touching tissue ~9 mm from the entry (`placing/r2`)
- 14:47  recording part 2 (`recording/part2_*`, robot data only + stills): hover correction with `phase2.py`
  - tip measured in stereo (`placing/c0`) -> tip to 8 mm above the entry (`placing/c1`, still `tip_h8`)
  - tip to 2 mm above the entry (`placing/c2`, still `tip_h2`; tip hidden behind the jaw, position from the model)
- user: "this is good and this is the first trial" -> success; jaw opened, needle released

## Folders
- `recording/` rosbag (mcap, PSM1/ECM/SUJ/PSM2 state, PSM1 commands, camera_info; no images), start/end + extra stills (stereo PNG + state.json), notes, results
- `placing/` all placing inputs/outputs: snapshots with FoundationStereo depth, measurements, logs (`log.jsonl`), dry runs
- `calibration_setting1/` calibration result, manifest, logs, base snapshot, pad plane
- `code/` the scripts used (copies; originals in ~/rl_live/sim2real_20261105/)

Originals stay in ~/rl_live/sim2real_20261105/W_place/setting_1/ and ~/rl_live/sim2real_20261105/S1/.
