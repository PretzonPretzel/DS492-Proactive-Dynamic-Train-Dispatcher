# Graph-attention PPO dispatch pipeline

This ports the previous service-aware GAT + PPO experiment. Each train is a node;
shared remaining route cells form edges. A two-layer graph-attention actor gives
eligible conflicting departures priority scores, and a graph critic supports
PPO. These scores are learned action logits, not causal importance. The waypoint
router and deadlock-avoidance planner retain control of routes and safe movements.
This is graph attention (GAT), not a standard transformer architecture.

The pipeline stages are:

- `data.py`, `environment.py`, and `waypoint_dispatch.py`: load immutable Flatland scenarios, observe trains, and route through ordered stops.
- `graph.py`: construct conflict graphs and apply admission decisions.
- `architecture.py`: graph-attention actor and critic.
- `ppo.py`: action sampling and clipped PPO updates.
- `reward.py`: cooperative training reward. Native ECML reward is separately computed by `environment.py` for evaluation.
- `train.py`: simulation, validation checkpoint selection, paired evaluation, metrics, and reports.

All files above are in `gat/`. The entry point is `gat/main.py`.


## Installation
We can reuse the docker or build your own environment with the instruction below

The commands below run from the repository root (the directory containing
`gat/` and `benchmarks/`). Install Python 3.12 with `venv`, Git, and network
access first.

Create and activate the virtual environment, then install the pinned CPU
dependencies:

```bash
python3.12 -m venv .venv-ecml
source .venv-ecml/bin/activate
python -m pip install --upgrade pip
python -m pip install -r benchmarks/ecml2026/requirements.lock
```

For CUDA, install `benchmarks/ecml2026/requirements.cuda.lock` instead of the
CPU lock, and use `--device cuda` when training. The CUDA environment requires
a compatible NVIDIA GPU and driver.

Prepare the data and pinned dispatcher, then start training:

```bash
python gat/main.py setup
python gat/main.py --device cpu --workers 2 --episodes 128 --batch-episodes 16 --validation-interval 32
```

Setup downloads the pinned ECML starterkit and author planner, generates
disjoint train/validation data, and loads the 27 public examples. In a later
shell, reactivate the environment with `source .venv-ecml/bin/activate` from
the repository root. Run `deactivate` to leave it. For options, run
`python gat/main.py --help`.

Choose a new `--output` directory inside `benchmarks/ecml2026` for each run;
the default is `benchmarks/ecml2026/runs/gat_ppo_admission_v1`. The runner does
not resume existing runs. Only load scenario and checkpoint files you trust.

Training uses completion and scheduled-stop rewards plus an elapsed-time cost.
Validation chooses a trained checkpoint using completion, stop service, then
native normalized reward. The frozen checkpoint is evaluated against shortest
path and the fixed planner on public and separately generated unseen scenarios.
`progress.json`, `learning_curve.json`, `results.json`, per-episode JSON, and
`REPORT.md` record progress and metrics. A run with no learned decisions fails
instead of presenting an untrained policy as a completed experiment. Public
examples are local pilot results, not official competition scores.

For the complete design, reward, and metrics description, see [pipeline documentation](PIPELINE_DOCUMENTATION.md).

For the SIPP initial-priority transfer experiment, see [SIPP with GAT initial priorities](SIPP_GAT.md).

## Experimental multi-agent departure requests

Run `python gat/main.py --multi-agent --device cpu --output benchmarks/ecml2026/runs/multi_agent_example` after setup (choose a new output directory). Existing episode, batch and validation options also apply. The default centralized priority policy remains available without the flag.

At each departure conflict, every candidate train independently samples a binary request or yield using a shared GAT actor. The actor sees graph-based information, so this is not a strictly local-observation policy. A single centralized graph critic and the existing cooperative system reward train the joint policy using PPO. Shared parameters are updated jointly; trains do not have separate networks or individual rewards. At evaluation, requests are deterministic. Yielding trains are held; the existing admission guard resolves simultaneous requests in its fixed order. If all candidates yield, all are held and another decision can occur on a later step. Routing and movement remain with the fixed dispatcher.

This is an experimental cooperative multi-agent variant, not evidence of improved performance. Joint action probabilities are clipped by PPO as a whole and can become sensitive to the number of candidates. The fixed guard's handle-order tie-breaking can favor some trains, and all-yield behavior can delay progress. Compare against the centralized policy and planner across multiple seeds before drawing conclusions. Output filenames retain the `gat_ppo` label for compatibility; `config.json` records `multi_agent` and the architecture.
