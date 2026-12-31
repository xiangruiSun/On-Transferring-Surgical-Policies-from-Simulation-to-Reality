# dVRK needle manipulation experiments

## Manuscript results

[Table 1 — Controller comparison](placing_comparison/README.md) · [Table 2 — Six full sequences](<full run on three stages/README.md>)

Each linked page includes the reported table, a CSV download, and the scope of the underlying records. The standalone placement study covers a separate set of 30 trials.

## [Reach, grasp, and place](<full run on three stages/README.md>)

In six trials, the robot reached for a needle on the pad, grasped it, and positioned its tip above the entry point for insertion. The operator assessed final placement once per trial. Four trials included resumed or assisted steps, and two ran without interruption.

## [Needle placement with and without RL](placing_comparison/README.md)

Starting with the needle already grasped, we compared the geometric controller with the same controller augmented by a learned rotation policy. We tested five starting positions, one unshifted and four displaced by 4 mm left, right, up, or down in the image. Each pair used the same grasp and initial needle-pose estimate. We assessed tip position, orientation, tissue contact, and manual assistance.

## [Standalone needle placement](placing_evaluation/README.md)

An operator assessed pre-insertion alignment in 30 trials, ten per setting. The trial table, the summary, and the text records of each trial are included; stereo stills are stored as JPEG, and the bag files are not in the repository. Tip position estimates from the controller are entered for 11 trials; independent measurements and angular errors are pending.
