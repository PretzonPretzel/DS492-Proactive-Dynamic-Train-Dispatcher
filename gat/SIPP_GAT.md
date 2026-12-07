# SIPP with GAT initial priorities

The challenge SIPP runtime normally sorts trains by estimated timetable slack
before sequentially reserving routes. This experiment provides an optional
callback that replaces that initial order with scores from the previously
trained GAT checkpoint. The SIPP search, reservations, safety guards and later
replanning order remain unchanged. Without the callback, the original slack
ordering remains in effect.

`gat/sipp_priority.py` constructs the same 24-feature train graph used by the
GAT departure-priority experiment, with waypoint routes built before SIPP
planning. It scores all initial trains and sorts them from highest to lowest
actor logit. Ties preserve the SIPP order. Because the checkpoint was trained
for departure conflicts, applying it to all trains at initial planning is an
out-of-distribution transfer experiment; no SIPP-specific training is claimed.

The paired evaluator runs unmodified-order SIPP and SIPP+GAT on the same saved
scenario hashes, checks that train tasks remain unchanged, and reports native
normalized reward, completion, intermediate-stop visits, and whether the GAT
changed the initial order. The three development scenarios each have one train,
so their smoke results do not test multi-train priority changes. The public set
contains multi-train scenarios. The native SIPP default does not enforce
intermediate-stop service, so completion and reward do not imply passenger
service compliance. Public examples are not the 35 hidden competition cases.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-ecml/bin/python -m gat.evaluate_sipp \
  --split test --workers 4 --output benchmarks/ecml2026/runs/sipp_gat_example
```

The command uses `benchmarks/ecml2026/runs/final_1694364/best.pt` by default;
pass `--checkpoint` for another trusted compatible checkpoint. Each run requires
a new output directory. `config.json` records input and source hashes,
`episodes.json` records each paired result and GAT scores, and `results.json`
is written only if all scenarios succeed. To run development followed by the
public cases on Slurm, submit `sbatch gat/jobs/sipp_gat.sbatch`.

## No slack priority baseline

The evaluator also runs `sipp_handle`: it plans trains in the environment's
original agent order, regardless of the slack ranking. This is an ordering
baseline, not simultaneous or order-free planning: SIPP still reserves paths
sequentially, and its later replans retain the original earliest-arrival rule.
The baseline is evaluated on the same scenario hashes as both other methods.
