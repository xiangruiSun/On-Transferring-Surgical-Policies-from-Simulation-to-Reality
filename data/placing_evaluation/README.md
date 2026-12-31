# Standalone needle placement evaluation

[Table 1 — Controller comparison](../placing_comparison/README.md) · [Table 2 — Six full sequences](<../full run on three stages/README.md>)

The two manuscript tables cover different trials from the 30 standalone placements below.

The operator judged the retained needle ready for insertion in 29 of 30 trials across three settings. This assessment covers pre-insertion alignment only. Tip position estimates from the controller's stereo reads are entered for 11 trials. Independent reference measurements and angular errors are pending.

[Trial records](trials.csv) · [Quantitative summary](summary.csv)

## Measurements at the settled pose

Express all measurements in the same 3D frame. Position error is the Euclidean distance in millimeters from the needle tip to the center of the suturing site. Angular error is the smaller angle between the needle tangent at the tip and the local surface normal at the site center. For unit vectors, take the arccosine of the absolute dot product and convert to degrees (0–90°). Reversing either vector leaves the error unchanged.

## Recording results

All 30 slots are matched to their recordings. `trials.csv` gives the recording ID, the operator outcome, the source folder, and notes for each trial. Position errors are entered only where the trial record states both the height above the entry and the lateral offset of the final tip (setting 2, all ten trials; setting 1, trial 2). These values come from the stereo reads that guided the controller, so they are controller estimates and not independent measurements. The controller holds the tip about 3.5 mm above the site by design, and this height is part of the reported distance. Angular error was not measured and stays blank.

Each mean in `summary.csv` covers the trials with a position value, including unsuccessful placements where measured. The sample size is given for each metric.

## Trial data

`setting1/`, `setting2/`, and `setting3/` each hold `trial01/` to `trial10/`:

| Folder | Content |
|---|---|
| `recording/` | ROS 2 bag with robot states and commands, stereo stills at the start and end, and the recorder's result file. Setting 1 trial 1 has two parts. |
| `placing/` | Per-step logs, robot states, and stereo stills of the placement. |
| `code/` | Copies of the scripts and inputs used for the trial. |
| `README.md` | Start pose, steps, final pose, and the operator outcome as noted on the day. |

`trial01/` of each setting also holds that setting's calibration. The bags contain no images; the recordings have no video.

The repository holds the text records of each trial (notes, logs, robot states, bag metadata, code) and the stereo stills. The stills were recorded as PNG and are stored here as JPEG (quality 88) under the same names, so a file listed as `right_rect.png` in a log is `right_rect.jpg` here. The ROS 2 bag files (`.mcap`, about 3.2 GB) are too large for this repository and are kept in a [OneDrive folder](https://livejohnshopkins-my.sharepoint.com/:f:/r/personal/xsun97_jh_edu/Documents/transfering_surgicai_data?d=wedec9a83669b4e5eaefe44d35b818d61&csf=1&web=1&e=F55ofz) as `placing_bags_setting1.zip`, `placing_bags_setting2.zip`, and `placing_bags_setting3.zip`. Each archive unpacks to the folder layout used here (`settingN/trialNN/recording/<recording ID>/bag/`), next to the `metadata.yaml` files already in the repository. The depth arrays (`.npy`, `.npz`) are not included.
