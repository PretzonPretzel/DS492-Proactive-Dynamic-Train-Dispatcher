# Graph-attention PPO train dispatch pipeline

## Purpose

This pipeline trains a policy to prioritize departures when multiple trains
compete for track access. It combines Flatland simulation, waypoint-aware
routing, a graph-attention network, and Proximal Policy Optimization (PPO).
A fixed service-aware dispatcher supplies routes and movement checks; the
learned policy selects priority only at conflicting departure decisions. It
does not change train tasks or independently choose every movement.


## Pipeline overview

```text
Saved Flatland scenarios and timetables
        |
        v
Load state and compute waypoint-aware routes
        |
        v
Construct train conflict graph and eligible-departure mask
        |
        v
GAT actor scores candidates; graph critic estimates return
        |
        v
Select departure priority and apply dispatcher movement checks
        |
        v
Simulate, calculate training reward, and update PPO
        |
        v
Select checkpoint on validation; evaluate frozen policy
```

## Files

| File | Responsibility |
| --- | --- |
| `main.py` | Entry point for setup and the training/evaluation run. |
| `data.py` | Acquire the pinned starterkit and build or verify the scenario manifest. |
| `environment.py` | Load and step Flatland scenarios, track waypoint service and calculate metrics; provide the shortest-path reference. |
| `waypoint_dispatch.py` | Compute routes through ordered waypoint groups and coordinate service-aware dispatch with the pinned deadlock-avoidance planner. |
| `graph.py` | Build train features and conflict edges, identify departure candidates, and apply the chosen admission priority. |
| `architecture.py` | Define the graph-attention actor and graph-level critic. |
| `ppo.py` | Sample or select actions, calculate advantages, and update the model with PPO. |
| `reward.py` | Calculate the cooperative training reward. |
| `train.py` | Run simulation workers, training, validation, checkpoint selection, evaluation, and reporting. |
| `service_dispatch.py`, `paper_baselines.py` | Load and verify the pinned planner and provide service-dispatch support. |
| `gat_ppo.py` | Re-export the graph, model, and PPO functions for compatibility. |
| `evaluation.py`, `learning.py`, `manual_rail.py` | Shared evaluation, baseline-learning, and manual-rail support used by the ported code and tests. |

## Input processing and routing

Setup generates separate training and validation scenarios and records their
hashes, alongside the public test examples. At runtime, each scenario contains
the rail layout, train configurations, ordered waypoint groups, departure and
arrival constraints, and the episode horizon. `Scenario` tracks each train's
current waypoint and whether it stopped at an intermediate group.

The service-aware router computes direction-aware paths through the ordered
waypoints. The shortest-path reference follows waypoint distances and waits for
required intermediate stops and departure times. It is an evaluation baseline;
it does not use the learned departure-priority policy.

## Graph and policy

Each train is represented by a node with 24 features, including state, position,
direction, timetable information, route length, waypoint progress, speed,
malfunction status, and eligibility. Live trains are connected when their
remaining routes share a cell. Self-connections are included; graphs are padded
to 32 nodes and larger scenarios are rejected.

The actor-critic has two four-head graph-attention layers with width 64. The
actor produces a logit per train, masking trains that are not eligible for the
current conflict. The critic pools active node representations to estimate the
cooperative return. Training samples a candidate from the masked categorical
distribution; evaluation selects the highest-scoring candidate. The dispatcher
then applies its admission rule and retains the route and movement checks.

## Reward and PPO

The training-only reward for each native simulator step is:

```text
2.0 × newly completed trains / number of trains
+ 0.5 × newly served intermediate stops / max(1, scheduled stops)
- 0.1 × live trains / number of trains / episode horizon
```

A served intermediate stop is recorded when the train stops at the waypoint;
this count alone does not establish full timetable compliance. The environment
also accumulates the unchanged native ECML reward and penalty categories for
evaluation. The training reward and native evaluation reward are different
quantities and should not be compared as if they were the same score.

PPO uses complete on-policy episodes, a clipped policy objective, a value loss,
entropy regularization, and generalized advantage estimation. The discount is
`0.999` per simulator step, and the elapsed steps between learned decisions
are accounted for in the discount and accumulated reward. The defaults are
four update epochs, batch size 128, clip 0.2, entropy coefficient 0.01, and
Adam learning rate 0.0003. A run with no PPO updates fails rather than claiming
a trained policy.

## Training and evaluation

Follow the installation and setup commands in [README.md](../evaluation/ecml2026/README.md). For
example, after setup, run from the repository root:

```bash
.venv-ecml/bin/python gat/main.py \
  --device cpu --workers 2 --episodes 128 \
  --batch-episodes 16 --validation-interval 32
```

Use a new output directory inside `evaluation/ecml2026/runs` for each run. Training
samples scenarios from the training split. Validation selects the best trained
checkpoint by completion rate, then scheduled-stop visit rate, then native
normalized reward. The selected checkpoint is frozen before evaluation.

Evaluation compares the learned policy with the shortest-path reference and
the fixed service planner on the 27 public examples and a separately generated
set of 27 unseen scenarios. Comparisons are paired by scenario. Public examples
are local pilot tests, not official competition scores, and a single training
seed does not establish performance across seeds.

## Outputs and metrics

The default output directory is `evaluation/ecml2026/runs/gat_ppo_admission_v1`.
The main artifacts are:

- `config.json`: configuration, reward definition, dataset and source hashes.
- `latest.pt` and `best.pt`: latest and validation-selected checkpoints.
- `progress.json` and `learning_curve.json`: training progress and validation history.
- `frozen_checkpoint.json`: selected checkpoint hash and selection information.
- `results.json` and per-policy episode JSON files: evaluation metrics and paired comparisons.
- `REPORT.md`: report written when the entire pipeline completes successfully.

Completion is the fraction of trains reaching their targets. Stop visit rate is
the number of served intermediate stops divided by scheduled opportunities.
Native normalized reward reflects the simulator's reward calculation, while
per-episode metrics also include delay, penalty categories, runtime, and step
counts. Admission decisions and changed-priority steps show how often the
learned priority was used and differed from the fixed admission ordering. A
stop visit does not by itself imply an on-time or otherwise compliant service.

The runner does not resume an existing experiment. Check `progress.json` and
`REPORT.md` before treating a run as complete; no results are implied merely
by the presence of this code or documentation.
