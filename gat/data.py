"""Pinned upstream acquisition and immutable, disjoint scenario manifests."""
from __future__ import annotations
import hashlib
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path
import numpy as np

REVISION = "54edacd63951bb7fe493aba24e399adc7a32bf53"
URL = "https://github.com/flatland-association/ecml2026-starterkit.git"
ROOT = Path("benchmarks/ecml2026")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def episode_digest(env):
    """Hash task content, not pickle bytes or incidental generator RNG state."""
    agents = []
    for a in env.agents:
        agents.append({k: repr(getattr(a, k, None)) for k in (
            "initial_configuration", "targets", "waypoints", "waypoints_earliest_departure",
            "waypoints_latest_arrival", "earliest_departure", "latest_arrival", "speed_counter")})
    payload = {"rail": hashlib.sha256(env.rail.grid.tobytes()).hexdigest(),
               "agents": agents, "horizon": int(env._max_episode_steps)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def acquire(root=ROOT):
    upstream = Path(root) / "upstream"
    if not upstream.exists():
        upstream.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", URL, str(upstream)], check=True)
    subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", REVISION], check=True)
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise ValueError("Starterkit revision mismatch")
    subprocess.run(["git", "-C", str(upstream), "diff", "HEAD", "--exit-code", "--quiet"], check=True)
    return upstream


def setup(root=ROOT, train_count=90, validation_count=30):
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.rewards import ECML2026Rewards
    root = Path(root)
    manifest_path = root / "data/manifest.json"
    if manifest_path.exists():
        return load_manifest(root)
    upstream = acquire(root)
    sys.path.insert(0, str(upstream.resolve()))
    from reinforcement_learning.create_curriculum_envs import create_curriculum_env
    test_dir = root / "data/test"
    test_dir.mkdir(parents=True, exist_ok=True)
    archive = upstream / "reinforcement_learning/curriculum/example_curriculum.zip"
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            if entry.filename.endswith(".pkl"):
                (test_dir / Path(entry.filename).name).write_bytes(z.read(entry))
    test_paths = sorted(test_dir.glob("*.pkl"))
    if len(test_paths) != 27:
        raise ValueError(f"Expected 27 public examples, found {len(test_paths)}")
    manifest = {"label": "public-example pilot results", "revision": REVISION,
                "archive_sha256": digest(archive), "splits": {}}
    seen = set()
    def record(path, seed=None):
        env, _ = RailEnvPersister.load_new(str(path), rewards=ECML2026Rewards())
        if seed is not None and env.random_seed != seed:
            raise ValueError(f"Cached scenario seed mismatch: {path}")
        signature = episode_digest(env)
        if signature in seen:
            raise ValueError(f"Duplicate episode across dataset: {path}")
        seen.add(signature)
        return {"id": path.stem, "path": str(path.relative_to(root)), "seed": seed,
                "sha256": digest(path), "episode_sha256": signature,
                "agents": len(env.agents), "max_steps": int(env._max_episode_steps)}
    manifest["splits"]["test"] = [record(p) for p in test_paths]
    for split, count, start in (("train", train_count, 10000), ("validation", validation_count, 20000), ("development", 3, 30000)):
        entries = []
        directory = root / "data" / split
        directory.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            seed = start + i
            random.seed(seed)
            np.random.seed(seed)
            scene = ("scene_1", "scene_4", "scene_5")[i % 3]
            n = (1, 10, 25)[(i // 3) % 3]
            length = (2, 3, 4)[(i // 9) % 3]
            path = directory / f"{split}_{seed}_{scene}_ll{length}_a{n}.pkl"
            if not path.exists():
                env = create_curriculum_env(scene=scene, n_agents_range=(n, n), line_length=length)
                env.reset(random_seed=seed)
                RailEnvPersister.save(env, str(path))
            entries.append(record(path, seed))
            print(f"generated {split} {i+1}/{count}", flush=True)
        manifest["splits"][split] = entries
    write_json(manifest_path, manifest)
    return manifest


def load_manifest(root=ROOT):
    root = Path(root)
    manifest = json.loads((root / "data/manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    seen = set()
    seeds = set()
    for split, entries in manifest["splits"].items():
        for e in entries:
            if digest(root / e["path"]) != e["sha256"]:
                raise ValueError(f"Scenario modified: {e['path']}")
            if e["episode_sha256"] in seen:
                raise ValueError("Scenario overlap detected")
            seen.add(e["episode_sha256"])
            if e["seed"] is not None:
                if e["seed"] in seeds:
                    raise ValueError("Seed overlap detected")
                seeds.add(e["seed"])
    return manifest
