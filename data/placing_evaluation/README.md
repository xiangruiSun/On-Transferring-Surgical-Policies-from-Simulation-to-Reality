# Standalone needle placement evaluation

[Table 1 — Controller comparison](../placing_comparison/README.md) · [Table 2 — Six full sequences](<../full run on three stages/README.md>)

The two manuscript tables cover different trials from the 30 standalone placements below.

The operator judged the retained needle ready for insertion in 29 of 30 trials across three settings. This assessment covers pre-insertion alignment only. Quantitative measurements and independent reference data are pending.

[Trial records](trials.csv) · [Quantitative summary](summary.csv)

## Measurements at the settled pose

Express all measurements in the same 3D frame. Position error is the Euclidean distance in millimeters from the needle tip to the center of the suturing site. Angular error is the smaller angle between the needle tangent at the tip and the local surface normal at the site center. For unit vectors, take the arccosine of the absolute dot product and convert to degrees (0–90°). Reversing either vector leaves the error unchanged.

## Recording results

Each setting has ten blank slots. Match each slot to a recording ID before entering the operator outcome and measurements. Record the reference method and source path. Distinguish independent measurements from controller estimates. Leave unavailable values blank and explain omissions in the notes.

Compute each mean over all measurable trials, including unsuccessful placements. Report the sample size for each metric and pool individual observations for the overall mean. The summary currently contains only the reported trial and operator success counts.
