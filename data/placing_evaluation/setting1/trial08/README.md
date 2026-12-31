# Setting 1 — placing trial 08 (2026-11-05) — RESULT: success (user: "ok this is good")
Start S8c (user approved, "1 cm left more" than S7c): needle flat near the top of the "D", joints j0 -1.484, j1 -0.5075, ins 131.85 mm, wrist -60/10/50; no contact. Same grasp as trials 03-07 (grip 168 deg).
The needle centre was aimed 10 mm left of S7c with the needle model; the real shift was only ~3-5 mm by eye (model off by ~4-8 mm after the large wrist change). See code/start_search_needle_left.py.
Placing: best reachable orientation (28.6 deg off) by the retract/rotate/insert route -> phase2 8 mm (c1) -> 3.5 mm (c2; read 5.2 mm by eye) -> 3 mm (c3) stopped by the insertion-effort guard at step 4/5 (+0.46, rising steadily from step 1; jaw effort unchanged) -> retract 1.5 mm (final3).
Final (tr8 final3, ins 151.7 mm): tip on the entry sticker, read by eye at right (1040.3, 481.7), left (923.3, 482.8).
Stereo read: ~5.5 mm above the entry level (4.8-6.2 for +/-1 px disparity), ~1.2 mm lateral. Height is uncertain: the guard stopped 1.2 mm of insertion deeper than this pose, which fits a much smaller gap than the stereo read. The guard stop was not confirmed as needle-tip contact (it could be other tool contact or friction drift, as in trial 05).
Recording folder: recording/trial_10_160652 (robot data + stills). placing/ has all inputs, outputs, logs, dry runs. code/ has script copies.
