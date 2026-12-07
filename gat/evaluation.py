"""Frozen, resumable evaluation and native Flatland trajectory artifacts."""
from __future__ import annotations
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time
import traceback
import numpy as np
import torch
from .data import ROOT, digest, load_manifest, write_json
from .environment import Scenario
from .learning import Learner


@contextmanager
def deadline(seconds):
    def expired(*_):
        raise TimeoutError(f"Scenario exceeded {seconds} seconds")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def batch(observations, handles):
    local = np.stack([observations[h] for h in handles])
    pool = np.broadcast_to(np.mean(np.stack(list(observations.values())), axis=0), local.shape).copy()
    return local, pool


def episode(path, learner=None, reference=None, seed=0, artifact=None, timeout=1800):
    started = time.monotonic()
    rng = np.random.default_rng(seed)
    with deadline(timeout):
        scenario = Scenario(path)
        e = scenario.env
        trajectory = None
        if artifact is not None:
            from flatland.trajectories.trajectories import Trajectory
            from flatland.envs.persistence import RailEnvPersister
            artifact = Path(artifact)
            artifact.mkdir(parents=True, exist_ok=True)
            trajectory = Trajectory.create_empty(artifact, ep_id=Path(path).stem)
            (artifact / "serialised_state").mkdir(exist_ok=True)
            RailEnvPersister.save(e, str(artifact / "serialised_state" / f"{trajectory.ep_id}.pkl"))
        observations = scenario.observe() if learner is not None else None
        if learner is not None:
            learner.model.eval()
        while not e.dones["__all__"]:
            handles = scenario.live
            if reference == "random":
                actions = {h: int(rng.choice(np.flatnonzero(scenario.mask(h)))) for h in handles}
            elif reference == "shortest_path":
                actions = {h: scenario.shortest_action(h) for h in handles}
            else:
                local, pool = batch(observations, handles)
                masks = np.stack([scenario.mask(h) for h in handles])
                predicted, _, _ = learner.act(local, masks, pool, explore=False)
                actions = dict(zip(handles, map(int, predicted)))
            if trajectory is not None:
                from flatland.envs.rail_env_action import RailEnvActions
                for h, action in actions.items():
                    trajectory.action_collect(e._elapsed_steps, h, RailEnvActions.from_value(action))
            rewards, dones, infos = scenario.step(actions)
            if trajectory is not None:
                for a in e.agents:
                    trajectory.position_collect(e._elapsed_steps, a.handle, a.current_configuration)
                    trajectory.rewards_dones_infos_collect(e._elapsed_steps, a.handle, float(rewards.get(a.handle, 0)),
                        {k: v.get(a.handle) for k, v in infos.items()}, dones[a.handle])
            if learner is not None and not dones["__all__"]:
                observations = scenario.observe()
        metrics = scenario.metrics()
        native = float(e.rewards.normalize(*scenario.returns, num_agents=len(e.agents), max_episode_steps=e._max_episode_steps))
        if not np.isclose(native, metrics["normalized_reward"]):
            raise AssertionError("Normalized reward differs from native Flatland")
        if trajectory is not None:
            trajectory.arrived_collect(e._elapsed_steps, metrics["completion_rate"], native)
            trajectory.persist()
    return {**metrics, "status": "ok", "runtime_seconds": time.monotonic()-started}


def evaluate_entries(entries, root=ROOT, learner=None, reference=None, seed=0, output=None):
    root = Path(root)
    output = Path(output) if output is not None else None
    checkpoint_training = learner.model.training if learner else None
    results = []
    try:
        for entry in entries:
            result_path = output / entry["id"] / "result.json" if output else None
            if result_path is not None and result_path.exists():
                result = json.loads(result_path.read_text())
                if result.get("reference") != reference or result.get("policy_seed") != seed:
                    raise ValueError("Cached evaluation policy/seed mismatch")
                if result.get("scenario_sha256") != entry["sha256"]:
                    raise ValueError("Evaluation scenario changed")
            else:
                started = time.monotonic()
                try:
                    result = episode(root / entry["path"], learner, reference, seed,
                        artifact=result_path.parent if result_path else None)
                except Exception as exc:
                    result = {"status": "timeout" if isinstance(exc, TimeoutError) else "error",
                              "error": str(exc), "traceback": traceback.format_exc(), "runtime_seconds": time.monotonic()-started}
                result.update(scenario=entry["id"], scenario_sha256=entry["sha256"], reference=reference, policy_seed=seed)
                if result_path:
                    write_json(result_path, result)
            results.append(result)
    finally:
        if learner:
            learner.model.train(checkpoint_training)
    return results


def validate(learner, entries, root):
    results = evaluate_entries(entries, root=root, learner=learner)
    failures = [r for r in results if r["status"] != "ok"]
    if failures:
        raise RuntimeError(f"Validation failed: {failures[0]}")
    return {"normalized_reward": float(np.mean([r["normalized_reward"] for r in results])),
            "completion_rate": float(np.mean([r["completion_rate"] for r in results]))}


def evaluate_checkpoint(checkpoint, root, output, split="test"):
    manifest = load_manifest(root)
    checkpoint = Path(checkpoint)
    learner, state = Learner.load(checkpoint)
    output = Path(output)
    provenance = {"checkpoint_sha256": digest(checkpoint), "scenario_manifest_sha256": digest(Path(root)/"data/manifest.json"),
                  "method": learner.config.method, "seed": learner.config.seed, "split": split,
                  "training_transitions": state["transitions"]}
    metadata = output / "evaluation.json"
    if metadata.exists() and json.loads(metadata.read_text()) != provenance:
        raise ValueError("Output directory belongs to another checkpoint or dataset")
    write_json(metadata, provenance)
    return evaluate_entries(manifest["splits"][split], root, learner=learner, output=output)


def native_analysis(trajectory_root, output):
    """Export official Flatland analysis tables separately for each policy/seed."""
    import tempfile
    from flatland.evaluators.trajectory_analysis import data_frame_for_trajectories, persist_data_frame_for_trajectories
    trajectory_root, output = Path(trajectory_root), Path(output)
    marker = output / "complete.json"
    signatures = {p.parent.name: digest(p) for p in sorted(trajectory_root.glob("*/result.json"))}
    if marker.exists():
        if json.loads(marker.read_text())["results"] != signatures:
            raise ValueError("Analysis inputs changed")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".analysis-") as directory:
        temporary = Path(directory)
        actions, positions, arrived, rewards, env_stats, agent_stats = data_frame_for_trajectories(trajectory_root)
        persist_data_frame_for_trajectories(agent_stats, actions, arrived, positions, rewards, env_stats, temporary)
        write_json(temporary / "complete.json", {"results": signatures})
        temporary.rename(output)
