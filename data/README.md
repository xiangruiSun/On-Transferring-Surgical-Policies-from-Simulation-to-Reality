# Recorded trials: reach -> grasp -> place on the dVRK

## Reach, grasp, and place outcomes

Each row gives the operator’s final assessment for one trial ID. A resumed or stepwise recording continues the same trial. An earlier segment can end with `placed: false` before the operator confirms placement in the final segment.

| Trial | Execution | Overall outcome |
|---|---|---|
| [E01](exploratory/E01/20261215_151614_E01_resume3/operator.json) | Resumed | success |
| [E02](exploratory/E02/20261215_152719_E02_stepwise/operator.json) | Stepwise continuation | success |
| [E03](exploratory/E03/20261215_154013_E03_stepwise/operator.json) | Stepwise continuation | success |
| [E06](exploratory/E06/20261215_163608_E06_resume3/operator.json) | Resumed | success |
| [E07](E07/operator.json) | Uninterrupted autonomous run | success |
| [E08](E08/operator.json) | Uninterrupted autonomous run | success |

Only E07 and E08 completed the full sequence without intervention. The four [exploratory trials](exploratory/README.md) document development of the procedure and are excluded from the autonomous evaluation.

## Uninterrupted trials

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
