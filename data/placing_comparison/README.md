# Needle placing with and without RL (2026-12-17)

| Start | Without RL | With RL |
|---|---|---|
| P02 | not completed | success |
| P03 | success | success |
| P04 | success | success |
| P05 | success | not completed; success after rerun* |
| P06 | success | not completed; success after rerun* |
| **First runs** | **4/5** | **3/5** |

\* The reruns were done separately and are reported without recordings or measurements. They are not part of the first-run count, and the arm without RL was not rerun.

- **Without RL:** geometric placing controller. **With RL:** the same controller, with a learned policy that can replace a rotation step when safety checks allow it; otherwise the geometric step is used.
- All runs used one grasp. The arm was returned to the placing start between runs, and both methods used the same start and the same needle-pose estimate within a pair.
- Success: tip within 2 mm laterally and 0.5-6.5 mm above the entry point, orientation error at most 20 deg, no tissue contact, no manual help.
- An earlier pair (P01), run to test the procedure, is not included. Neither method completed it.
- With five pairs, these results do not show a difference between the methods.

`results.csv` has the values for each trial. `final_views.jpg` shows the last camera view of each first run.
