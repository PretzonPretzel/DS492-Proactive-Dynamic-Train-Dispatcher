#!/usr/bin/env python3
"""Evaluate unchanged ECML paper author policies on this repo's frozen corpus.

External pretrained controller results have unknown training overlap and are not
matched-budget comparisons against the locally trained seven-method pilot.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
from gat.data import digest, load_manifest, write_json
from gat.environment import Scenario
from gat.evaluation import deadline, native_analysis

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO/'ecml2026'
SOURCES = {
    'deadlock_avoidance': ('flatland-baselines', 'https://github.com/flatland-association/flatland-baselines.git', 'c5b344d43e231e26e54520732e0f63d6796785a7'),
    'adaptive_completion': ('adaptive-completion', 'https://github.com/dynamik1703/ecml2026-starterkit.git', '7d07d9391784231e2ee9eca08ae07b73c233d1c3'),
}


def acquire(method):
    name, url, revision = SOURCES[method]
    source = ROOT/'paper_upstream'/name
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git','clone','--depth','1',url,str(source)],check=True)
        subprocess.run(['git','-C',str(source),'fetch','--depth','1','origin',revision],check=True)
        subprocess.run(['git','-C',str(source),'-c','core.fileMode=false','checkout','--detach',revision],check=True)
    actual = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if actual != revision:
        raise ValueError(f'Unexpected author revision for {method}: {actual}')
    subprocess.run(['git','-C',str(source),'-c','core.fileMode=false','diff','HEAD','--exit-code','--quiet'],check=True)
    return source


@contextmanager
def author_runtime(method, source):
    previous_cwd = Path.cwd()
    previous_env = dict(os.environ)
    sys.path.insert(0,str(source))
    if method == 'adaptive_completion':
        for key in list(os.environ):
            if key.startswith('ECML_'):
                del os.environ[key]
        for line in (source/'Dockerfile').read_text().splitlines():
            match = re.fullmatch(r'ENV (ECML_[A-Z0-9_]+)=(.*)', line)
            if match:
                os.environ[match[1]] = match[2].strip().strip('"')
    os.chdir(source)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        sys.path.remove(str(source))
        os.environ.clear()
        os.environ.update(previous_env)


def policy_and_builder(method, source):
    if method == 'deadlock_avoidance':
        from flatland_baselines.deadlock_avoidance_heuristic.policy.deadlock_avoidance_policy import DeadLockAvoidancePolicy
        from flatland_baselines.deadlock_avoidance_heuristic.observation.full_env_observation import FullEnvObservation
        return DeadLockAvoidancePolicy(seed=0), FullEnvObservation()
    from submission.adaptive_completion_policy import AdaptiveCompletionPolicy
    from submission.my_observation_builder import MyObservationBuilder
    from submission import runtime_context
    runtime_context.set_seed(0)
    checkpoint = source/'submission/checkpoint.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return AdaptiveCompletionPolicy(checkpoint_path=str(checkpoint)), MyObservationBuilder()


def task_signature(env):
    return repr([(a.initial_configuration, a.targets, a.waypoints,
                  a.waypoints_earliest_departure, a.waypoints_latest_arrival) for a in env.agents])


def run_episode(method, source, entry, directory):
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.rail_env_action import RailEnvActions
    from flatland.trajectories.trajectories import Trajectory
    started = time.monotonic()
    with deadline(1800):
        scenario = Scenario(ROOT/entry['path'])
        env = scenario.env
        task = task_signature(env)
        policy, builder = policy_and_builder(method, source)
        env.obs_builder = builder
        builder.set_env(env)
        builder.reset()
        directory.mkdir(parents=True, exist_ok=True)
        trajectory = Trajectory.create_empty(directory, ep_id=entry['id'])
        (directory/'serialised_state').mkdir(exist_ok=True)
        RailEnvPersister.save(env, str(directory/'serialised_state'/f"{entry['id']}.pkl"))
        inference_seconds = 0.0
        max_inference_seconds = 0.0
        actions_count = 0
        while not env.dones['__all__']:
            handles = env.get_agent_handles()
            start_action = time.monotonic()
            observations = builder.get_many(handles)
            with torch.inference_mode():
                actions = policy.act_many(handles, [observations[h] for h in handles])
            elapsed = time.monotonic()-start_action
            inference_seconds += elapsed
            max_inference_seconds = max(max_inference_seconds,elapsed)
            if task_signature(env) != task:
                raise AssertionError('Author policy changed the scored task')
            actions = {int(h):RailEnvActions.from_value(a) for h,a in actions.items()}
            actions_count += len(actions)
            for h,action in actions.items():
                trajectory.action_collect(env._elapsed_steps,h,action)
            rewards,dones,infos = scenario.step(actions)
            for a in env.agents:
                trajectory.position_collect(env._elapsed_steps,a.handle,a.current_configuration)
                trajectory.rewards_dones_infos_collect(env._elapsed_steps,a.handle,float(rewards.get(a.handle,0)),
                    {k:v.get(a.handle) for k,v in infos.items()},dones[a.handle])
        if task_signature(env) != task:
            raise AssertionError('Scored task mutated during the episode')
        metrics = scenario.metrics()
        native = float(env.rewards.normalize(*scenario.returns,num_agents=len(env.agents),max_episode_steps=env._max_episode_steps))
        if not np.isclose(native,metrics['normalized_reward']):
            raise AssertionError('Scoring mismatch')
        trajectory.arrived_collect(env._elapsed_steps,metrics['completion_rate'],native)
        trajectory.persist()
    return {**metrics,'status':'ok','runtime_seconds':time.monotonic()-started,
        'inference_seconds':inference_seconds,'max_step_inference_seconds':max_inference_seconds,
        'actions_count':actions_count,'scored_task_unchanged':True}


def run(method, split, output):
    source = acquire(method)
    manifest = load_manifest(ROOT)
    directory = output/split/method
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint = source/'submission/checkpoint.pt'
    provenance = dict(method=method,split=split,source_url=SOURCES[method][1],revision=SOURCES[method][2],
        manifest_sha256=digest(ROOT/'data/manifest.json'),
        flatland_version=importlib.metadata.version('flatland-rl'),torch_version=torch.__version__,
        device='cpu',policy_seed=0,author_source_unchanged=True,
        checkpoint_sha256=digest(checkpoint) if checkpoint.exists() else None,
        pretrained_training_overlap='unknown' if method=='adaptive_completion' else 'not applicable',
        source_runtime_note='Author adaptive Docker pins 4.2.5; rerun here on competition-compatible 4.2.6.',
        runner_sha256=digest(Path(__file__)))
    metadata = directory/'provenance.json'
    if metadata.exists() and json.loads(metadata.read_text())!=provenance:
        raise ValueError('Existing paper run provenance differs; choose a new output directory')
    write_json(metadata,provenance)
    write_json(directory/'status.json',dict(complete=False,phase='evaluation',expected=len(manifest['splits'][split])))
    results=[]
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    with author_runtime(method,source):
        write_json(directory/'author_environment.json',{k:v for k,v in os.environ.items() if k.startswith('ECML_')})
        for entry in manifest['splits'][split]:
            path = directory/entry['id']/'result.json'
            if path.exists():
                result=json.loads(path.read_text())
                if result['scenario_sha256']!=entry['sha256']:
                    raise ValueError('Scenario cache mismatch')
            else:
                started=time.monotonic()
                try:
                    result=run_episode(method,source,entry,path.parent)
                except Exception as exc:
                    result=dict(status='timeout' if isinstance(exc,TimeoutError) else 'error',error=str(exc),
                        traceback=traceback.format_exc(),runtime_seconds=time.monotonic()-started)
                result.update(method=method,scenario=entry['id'],scenario_sha256=entry['sha256'])
                write_json(path,result)
            results.append(result)
            print(json.dumps(dict(method=method,split=split,scenario=entry['id'],status=result['status'],
                reward=result.get('normalized_reward'),completion=result.get('completion_rate'),error=result.get('error'))),flush=True)
    complete=all(r['status']=='ok' for r in results)
    summary=dict(method=method,split=split,complete=complete,successful=sum(r['status']=='ok' for r in results),expected=len(results),provenance=provenance)
    if complete:
        for key in ('normalized_reward','completion_rate','intermediate_stop_compliance','runtime_seconds'):
            summary[key]=float(np.mean([r[key] for r in results]))
        native_analysis(directory,output/'analysis'/split/method)
    write_json(directory/'summary.json',summary)
    write_json(directory/'status.json',dict(complete=complete,phase='finished',successful=summary['successful'],expected=len(results)))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=list(SOURCES),default=list(SOURCES))
    parser.add_argument('--split',choices=('development','test'),default='development')
    parser.add_argument('--output',type=Path,default=REPO/'evaluation/ecml2026/runs/paper_baselines_2026-11-02')
    args=parser.parse_args()
    args.output=args.output.resolve()
    failed=False
    for method in args.methods:
        summary=run(method,args.split,args.output)
        print(json.dumps(summary),flush=True)
        failed |= not summary['complete']
    if failed:
        raise SystemExit('Some paper scenarios failed; inspect saved tracebacks.')


if __name__=='__main__':
    main()
