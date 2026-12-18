# Needle placing with and without RL

| Start | Without RL | With RL |
|---|---|---|
| P02 | not completed | success |
| P03 | success | success |
| P04 | success | success |
| P05 | success | success (reported rerun) |
| P06 | success | success (reported rerun) |

The table and [results.csv](results.csv) give one outcome per start and method. At P05 and P06, the operator reported success in separate RL reruns. No recordings or measurements are available for those reruns. Height, lateral offset, orientation error, and elapsed time are blank in both rows.

The [initial camera views](final_views.jpg) show the original attempts. The two lower-right panels show the interrupted RL attempts RL09 and RL10, which stopped during a shift and during descent, respectively. Neither panel depicts the successful rerun. The controller without RL was tested once per start, so the final outcomes reflect different numbers of attempts.

## Procedure

The geometric controller places the needle without RL. With RL enabled, a learned policy can replace a rotation step when safety checks allow it. Otherwise the controller uses the geometric step.

The paired attempts used one grasp. The arm returned to the placing start between attempts, and the two methods shared the starting position and needle-pose estimate within each pair.

Success required a lateral offset of at most 2 mm, a tip height of 0.5–6.5 mm above the entry point, an orientation error of at most 20°, no tissue contact, and no manual assistance. P01 was a procedural test and is excluded. Neither method completed it.
