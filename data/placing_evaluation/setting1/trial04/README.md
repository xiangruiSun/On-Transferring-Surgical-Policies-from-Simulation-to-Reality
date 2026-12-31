# Setting 1 — placing trial 04 (2026-11-05) — RESULT: success (user)
Start pose S4 chosen by Claude, approved by user ("this one is okay"; note: better starts are on/close to the phantom):
joints j0 -1.282, j1 -0.373, ins 129.3 mm, wrist roll/pitch/yaw -120/40/40 deg (hinge at right-image (1000,800), ~30 mm above the pad).
Same grasp as trial 03 (grip 168 deg, code/grip.json), entry = right sticker (code/measure.json), pad-only depth = composite of 3 maps.
Steps: start_pose.py (retract, rotate, insert) -> recording -> best_reach.py (closest reachable orientation, 28.6 deg off) ->
phase2.py tip to 8 mm (c1) -> re-measure -> tip to 2.5 mm (c2) -> final snapshot (final).
Final: tip ~0.7 mm lateral, ~1.5 (NCC) to ~4 (eye) mm above the entry; no guard trips.
