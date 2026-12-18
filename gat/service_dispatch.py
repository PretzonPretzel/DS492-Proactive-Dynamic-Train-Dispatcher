#!/usr/bin/env python3
"""Paired service-aware dispatch evaluation; native rewards and immutable tasks."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
from flatland.core.env_observation_builder import ObservationBuilder
from gat.data import (
    ROOT, REVISION, digest, episode_digest, load_manifest, write_json)
from gat.environment import Scenario
from gat.evaluation import deadline
from gat.waypoint_dispatch import make_dispatcher
from gat.paper_baselines import acquire, task_signature

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / ROOT


class StateOnlyObservation(ObservationBuilder):
    """Both controllers use observable environment state, not tree features."""
    def reset(self):
        pass

    def get(self, handle=0):
        return None


def load_author():
    source = acquire('deadlock_avoidance')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy import (
        DeadLockAvoidancePolicy, _send_flatland_deadlock_avoidance_policy_data_change_signal_to_reset_lru_cache)
    return DeadLockAvoidancePolicy, _send_flatland_deadlock_avoidance_policy_data_change_signal_to_reset_lru_cache


def evaluate(entry, policy, output, switches=True):
    started = time.monotonic()
    with deadline(300):
        scenario = Scenario(ROOT / entry['path'])
        env = scenario.env
        signature = task_signature(env)
        builder = StateOnlyObservation()
        builder.set_env(env)
        env.obs_builder = builder
        cleanup = lambda: None
        dispatcher = None
        if policy == 'service_dla':
            author, cleanup = load_author()
            dispatcher = make_dispatcher(scenario, author, switches=switches)
        try:
            while not env.dones['__all__']:
                if dispatcher is None:
                    actions = {h: scenario.shortest_action(h) for h in scenario.live}
                else:
                    actions = dispatcher.actions()
                if signature != task_signature(env):
                    raise RuntimeError('Controller modified the scored task')
                scenario.step(actions)
            if signature != task_signature(env):
                raise RuntimeError('Scored task changed')
            result = scenario.metrics()
            result['scheduled_stop_opportunities'] = sum(max(0, len(a.waypoints)-2) for a in env.agents)
            result['scheduled_stop_visits'] = len(scenario.served)
            result['required_stop_hold_steps'] = dispatcher.required_holds if dispatcher else None
            native = float(env.rewards.normalize(*scenario.returns, num_agents=len(env.agents),
                                                 max_episode_steps=env._max_episode_steps))
            if not np.isclose(native, result['normalized_reward']):
                raise RuntimeError('Native scoring mismatch')
            result.update(status='ok', runtime_seconds=time.monotonic()-started,
                          scored_task_unchanged=True)
        finally:
            cleanup()
    return result


def fresh_entries(output):
    """Separate newly generated paired test corpus; fixed before evaluation."""
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.rewards import ECML2026Rewards
    manifest_file = output / 'fresh_manifest.json'
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        for entry in manifest['entries']:
            if digest(ROOT / entry['path']) != entry['sha256']:
                raise RuntimeError('Fresh scenario changed')
        return manifest['entries']
    sys.path.insert(0, str(ROOT / 'upstream'))
    from reinforcement_learning.create_curriculum_envs import create_curriculum_env
    existing = load_manifest(ROOT)
    seen = {e['episode_sha256'] for entries in existing['splits'].values() for e in entries}
    entries = []
    directory = output / 'fresh_scenarios'
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(27):
        seed = 40000+i
        random.seed(seed)
        np.random.seed(seed)
        scene = ('scene_1', 'scene_4', 'scene_5')[i % 3]
        agents = (1, 10, 25)[(i//3) % 3]
        length = (2, 3, 4)[(i//9) % 3]
        path = directory / f'fresh_{seed}_{scene}_ll{length}_a{agents}.pkl'
        env = create_curriculum_env(scene=scene, n_agents_range=(agents, agents), line_length=length)
        env.reset(random_seed=seed)
        RailEnvPersister.save(env, str(path))
        reloaded, _ = RailEnvPersister.load_new(str(path), rewards=ECML2026Rewards())
        signature = episode_digest(reloaded)
        if signature in seen:
            raise RuntimeError('Fresh corpus overlaps an existing scenario')
        seen.add(signature)
        entries.append({'id':path.stem, 'path':str(path.relative_to(ROOT)), 'seed':seed,
                        'sha256':digest(path), 'episode_sha256':signature})
        print(json.dumps({'generated':path.stem}), flush=True)
    write_json(manifest_file, {'revision':REVISION, 'entries':entries})
    return entries


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    load_author()
    source_files = [Path(__file__), REPO/'gat/waypoint_dispatch.py']
    provenance = {'source_sha256':{str(p.relative_to(REPO)):digest(p) for p in source_files},
        'flatland':importlib.metadata.version('flatland-rl'),
        'dataset_sha256':digest(ROOT/'data/manifest.json'),
        'switches_heuristic':not args.no_switches, 'entering_prevention':True,
        'reward':'unchanged native ECML2026Rewards', 'learned_component':False,
        'acceptance':'higher equal-scenario completion and no lower opportunity-weighted scheduled-stop visits',
        'author_revision':'c5b344d43e231e26e54520732e0f63d6796785a7'}
    metadata = output/'provenance.json'
    if metadata.exists() and json.loads(metadata.read_text()) != provenance:
        raise RuntimeError('Experiment configuration/source changed; use a new output directory')
    write_json(metadata, provenance)
    entries = fresh_entries(output) if args.split == 'fresh' else load_manifest(ROOT)['splits'][args.split]
    rows = {}
    for policy in args.policies:
        rows[policy] = []
        for entry in entries:
            path = output/args.split/policy/entry['id']/'result.json'
            if path.exists():
                result = json.loads(path.read_text())
                if result['scenario_sha256'] != entry['sha256']:
                    raise RuntimeError('Cached scenario mismatch')
            else:
                try:
                    result = evaluate(entry, policy, path.parent, switches=not args.no_switches)
                except Exception as exc:
                    result = {'status':'error', 'error':str(exc), 'traceback':traceback.format_exc()}
                result.update(policy=policy, scenario=entry['id'], scenario_sha256=entry['sha256'])
                write_json(path, result)
            rows[policy].append(result)
            print(json.dumps({'split':args.split, 'policy':policy, 'scenario':entry['id'],
                'status':result['status'], 'completion':result.get('completion_rate'),
                'stop_visits':result.get('scheduled_stop_visits'), 'error':result.get('error')}), flush=True)
        successful = all(r['status']=='ok' for r in rows[policy])
        summary = {'policy':policy, 'split':args.split, 'complete':successful, 'episodes':len(entries)}
        if successful:
            summary.update(completion=float(np.mean([r['completion_rate'] for r in rows[policy]])),
                normalized_reward=float(np.mean([r['normalized_reward'] for r in rows[policy]])),
                stop_visits=sum(r['scheduled_stop_visits'] for r in rows[policy]),
                stop_opportunities=sum(r['scheduled_stop_opportunities'] for r in rows[policy]))
        write_json(output/args.split/policy/'summary.json', summary)
        print(json.dumps(summary), flush=True)
    if any(r['status']!='ok' for results in rows.values() for r in results):
        raise SystemExit('Incomplete evaluation; inspect saved errors')
    if set(rows) == {'shortest_path', 'service_dla'}:
        baseline, candidate = rows['shortest_path'], rows['service_dla']
        deltas = np.array([b['completion_rate']-a['completion_rate'] for a,b in zip(baseline,candidate)])
        opportunities = sum(r['scheduled_stop_opportunities'] for r in baseline)
        stops_a = sum(r['scheduled_stop_visits'] for r in baseline)
        stops_b = sum(r['scheduled_stop_visits'] for r in candidate)
        comparison = {'split':args.split, 'episodes':len(entries),
            'shortest_path_completion':float(np.mean([r['completion_rate'] for r in baseline])),
            'candidate_completion':float(np.mean([r['completion_rate'] for r in candidate])),
            'completion_delta':float(deltas.mean()),
            'wins':int((deltas>1e-10).sum()), 'ties':int((abs(deltas)<=1e-10).sum()),
            'losses':int((deltas < -1e-10).sum()),
            'shortest_path_stop_visit_rate':stops_a/opportunities if opportunities else None,
            'candidate_stop_visit_rate':stops_b/opportunities if opportunities else None,
            'acceptance_passed':bool(deltas.mean()>0 and stops_b>=stops_a)}
        write_json(output/args.split/'comparison.json', comparison)
        print(json.dumps(comparison), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('development','validation','test','fresh'), default='development')
    parser.add_argument('--policies', nargs='+', choices=('shortest_path','service_dla'),
                        default=['shortest_path','service_dla'])
    parser.add_argument('--no-switches', action='store_true')
    parser.add_argument('--output', type=Path, default=REPO/'evaluation/ecml2026/runs/service_dispatch_v1')
    run(parser.parse_args())
