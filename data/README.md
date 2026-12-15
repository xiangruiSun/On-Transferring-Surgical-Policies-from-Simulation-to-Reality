# Recorded trials: reach -> grasp -> place on the dVRK

Full autonomous trials with the frozen program (V4.4), 2026-12-15, setting `1215b`, calibration `calib1211`. The needle was laid by hand
before each trial; each trial is one unbroken recording without intervention.

| | E07 | E08 |
|---|---|---|
| grasp | success | success |
| final placing (judged by the operator) | success | success |
| needle tip above the entry point | 4.6 mm | 4.6 mm |
| needle tip beside the entry point | 0.8 mm | 1.1 mm |
| rotation left out before the planned orientation | 17.8 deg | 39.9 deg |
| video length | 324 s | 328 s |

* Tip positions are the program's own stereo measurement (uncertainty about 1 mm), not an external reference.
* The last part of the rotation is left out when the needle tip can no longer be seen; position is reached, orientation only partly.
* Contacts and slips were not scored (`null` in `operator.json`).
* These are the trials recorded after the program was frozen. Exploratory trials are in [`exploratory/`](exploratory/README.md). This is not a
  success-rate estimate over all attempts.

Each folder: `video/` original left / right endoscope video (H.264, 1300 x 1024, 30 fps, not rectified: camera parameters in `start_state.json`, frame times in `*_frames.csv`), `bag/` ROS 2 bag
(mcap: joints, poses, efforts, commands), `params/` calibration and placing parameters, `events.jsonl` program events, `result.json` final
measurement, `manifest.json` file hashes and tags, `check.json` recording check.

Videos and bags are stored with Git LFS (about 7 GB in total). `git lfs install` before cloning; to clone without them: `GIT_LFS_SKIP_SMUDGE=1 git clone <url>`,
one trial only: `git lfs pull --include "data/E07/**"`.
