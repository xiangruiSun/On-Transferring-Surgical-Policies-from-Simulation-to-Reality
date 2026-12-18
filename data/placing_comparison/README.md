# Needle placing with and without RL

| Start | Without RL | With RL |
|---|---|---|
| P02 | fail (heavy occlusion) | success |
| P03 | success | success |
| P04 | success | success |
| P05 | success (GEO05) | success (P05-RL) |
| P06 | success (GEO06) | success (P06-RL) |

At P02, the arm started 4 mm to the left in the image. Heavy occlusion hid the needle tip during descent, preventing the geometric controller (GEO02) from tracking it to the target. With RL enabled, RL06 placed the tip 0.6 mm laterally from the entry point and 5.5 mm above it. This pair suggests that the learned policy may reduce reliance on continuous tip visibility. More trials with controlled occlusion would be needed to establish that effect.

The operator confirmed that the two controllers were run separately at P05 and P06. At each start, the operator reported identical tip height, lateral offset, orientation error, and elapsed time for the two executions. [results.csv](results.csv) uses P05-RL and P06-RL as identifiers for the successful RL runs. The repository contains no raw logs for those two runs.

The [camera montage](final_views.jpg) shows GEO05 and GEO06 at lower left. The lower-right panels show interrupted attempts RL09 and RL10, which are excluded from the table.

## Procedure

The geometric controller places the needle without RL. With RL enabled, a learned policy can replace a rotation step when safety checks allow it. Otherwise the controller uses the geometric step.

The paired attempts used one grasp. The arm returned to the placing start between attempts, and the two methods shared the starting position and needle-pose estimate within each pair.

Success required a lateral offset of at most 2 mm, a tip height of 0.5–6.5 mm above the entry point, an orientation error of at most 20°, no tissue contact, and no manual assistance. P01 was a procedural test and is excluded. Neither method completed it.
