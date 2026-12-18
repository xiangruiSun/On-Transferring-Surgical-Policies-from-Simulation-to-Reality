# Needle placing with and without RL

| Start | Without RL | With RL |
|---|---|---|
| P02 | not completed | success |
| P03 | success | success |
| P04 | success | success |
| P05 | success (GEO05) | success (shared GEO05) |
| P06 | success (GEO06) | success (shared GEO06) |

For P05 and P06, [results.csv](results.csv) includes separate rows for each method. The with-RL rows copy the outcome, height, lateral offset, orientation error, and elapsed time from GEO05 and GEO06, respectively. The rows marked `copied` represent the same physical executions as the geometric rows. Count each trial ID once. Only P02–P04 have distinct executions for a paired comparison.

The [camera montage](final_views.jpg) shows GEO05 and GEO06 at lower left. The lower-right panels show interrupted attempts RL09 and RL10, which are excluded from the table.

## Procedure

The geometric controller places the needle without RL. With RL enabled, a learned policy can replace a rotation step when safety checks allow it. Otherwise the controller uses the geometric step.

The paired attempts used one grasp. The arm returned to the placing start between attempts, and the two methods shared the starting position and needle-pose estimate within each pair.

Success required a lateral offset of at most 2 mm, a tip height of 0.5–6.5 mm above the entry point, an orientation error of at most 20°, no tissue contact, and no manual assistance. P01 was a procedural test and is excluded. Neither method completed it.
