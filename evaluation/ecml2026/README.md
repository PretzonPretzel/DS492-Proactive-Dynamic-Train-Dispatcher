# ECML 2026 Flatland-RL Evaluation Pipeline

## Requirements

- Python 3.12
- Flatland-RL 4.2.6
- Git
- Docker Desktop (optional, for containerized evaluation)

## Installation

Clone the project repository:

```bash
git clone -b feature/ecml2026-evaluation https://github.com/PretzonPretzel/DS492-Proactive-Dynamic-Train-Dispatcher.git
cd DS492-Proactive-Dynamic-Train-Dispatcher/evaluation/ecml2026
```

Create and activate a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r submission/requirements.txt
```

Extract the 27 benchmark scenarios:

```bash
python -m zipfile -e reinforcement_learning/curriculum/example_curriculum.zip reinforcement_learning/curriculum/curriculum
```

### Demo Video Dependencies

To reproduce the Flatland demonstration video, install the additional dependencies:

```bash
python -m pip install -r demo/requirements.txt
```

## Running the Evaluation

### Single Scenario

```bash
python -m dev.evaluate \
  --glob "reinforcement_learning/curriculum/curriculum/example_curriculum/00_scene_1_ll-2_a-1.pkl" \
  --jobs 1 \
  --out dev/results/sipp_test.csv
```

### All 27 Scenarios

```bash
python -m dev.evaluate \
  --glob "reinforcement_learning/curriculum/curriculum/example_curriculum/*.pkl" \
  --jobs 1 \
  --out dev/results/sipp_full.csv
```

Results are saved as CSV files in `dev/results/`.

## Docker Evaluation

Build the Docker image:

```bash
docker build --platform linux/amd64 -t ds492-sipp -f Dockerfile .
```

Create an output directory:

```bash
mkdir -p outputs
```

Run the evaluation:

```bash
docker run --rm \
  --platform linux/amd64 \
  -v "$(pwd)/outputs:/tmp" \
  ds492-sipp \
  flatland-trajectory-generate-from-policy \
  --data-dir /tmp \
  --rewards flatland.envs.rewards.ECML2026Rewards \
  --env-path reinforcement_learning/sampling/level_0_scenario_1.pkl
```

Generated trajectories and simulation logs are saved in `outputs/`.

## Evaluation Results

The SIPP baseline was evaluated locally across all 27 example curriculum scenarios using Python 3.12.16 and Flatland-RL 4.2.6.

| Metric | Result |
|---|---|
| Scenarios evaluated | 27/27 |
| Total normalized reward | 25.3510 / 27 |
| Average normalized reward | 0.9390 |
| Train completion rate | 100% |

These results reproduce the performance reported by the winning SIPP implementation on the example curriculum. They are not scores from the full competition's 35-scenario evaluation.

## Future Work

The evaluation framework will be extended to compare SIPP against our GAT + PPO train dispatching controller under identical simulation conditions. Additional evaluations will examine performance across different traffic densities and railway configurations.
