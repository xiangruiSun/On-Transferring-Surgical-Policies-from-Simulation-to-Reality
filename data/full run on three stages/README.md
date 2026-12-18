# Full run on three stages

Each trial covers reaching, grasping, and placing the needle on the dVRK. The operator judged final placement after the last segment. A pause or restart within a trial does not count as a separate attempt.

| Trial | Grasp | Final placement | Overall outcome |
|---|---|---|---|
| [E01](E01/) | success | success | success |
| [E02](E02/) | success | success | success |
| [E03](E03/) | success | success | success |
| [E06](E06/) | success | success | success |
| [E07](E07/) | success | success | success |
| [E08](E08/) | success | success | success |

## Reading the recordings

E01, E02, E03, and E06 contain numbered segments in execution order. When a segment ends before placement, its local placement flag describes that point in the sequence. The final segment records the trial outcome. These recordings include resumed execution and assisted steps. The operator notes retain the details of interventions and contacts.

E07 and E08 each contain one uninterrupted recording with the frozen V4.4 program, including original stereo video and robot data. The six outcomes describe the recorded trials. They do not estimate the rate of unaided success across all attempts.

## Final stereo measurements

| Measurement | E07 | E08 |
|---|---:|---:|
| Needle tip above entry | 4.6 mm | 4.6 mm |
| Lateral offset from entry | 0.8 mm | 1.1 mm |
| Rotation remaining | 17.8° | 39.9° |
| Video duration | 324 s | 328 s |

The stereo measurements have an estimated uncertainty of about 1 mm. Rotation stopped when the tip left view, so the needle reached the target position with partial orientation alignment. Contacts and slips were unscored in E07 and E08.

## Files

Each recording includes a ROS 2 bag, calibration parameters, frame times, and a manifest. Numbered segments may include console logs, robot states, and a `run_copy/` directory. E07 and E08 also include left and right H.264 video at 1300 × 1024 and 30 fps, camera parameters in `start_state.json`, program events, results, and recording checks.

Videos and bags use Git LFS. To download one trial after cloning, run `git lfs pull --include="data/full run on three stages/E07/**"`.
