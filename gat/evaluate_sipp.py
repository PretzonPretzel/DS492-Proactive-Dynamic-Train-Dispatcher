"""Paired evaluation of SIPP with slack, handle, and pretrained GAT ordering."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from .data import digest, load_manifest, write_json
from .environment import Scenario
from .evaluation import deadline
from .sipp_priority import GATInitialPriority

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'ecml2026'
sys.path.insert(0, str(REPO / 'evaluation/ecml2026'))
from submission.planner.runtime import PlannerRuntime


def signature(env):
    return repr([(a.initial_configuration, a.targets, a.waypoints,
                  a.waypoints_earliest_departure, a.waypoints_latest_arrival,
                  a.earliest_departure, a.latest_arrival, a.speed_counter.max_speed)
                 for a in env.agents])


class HandleOrder:
    """Plan in the environment's original agent order, irrespective of slack."""
    def __init__(self):
        self.reference_order = self.initial_order = None
        self.scores = None

    def __call__(self, env, reference_order):
        self.reference_order = list(reference_order)
        self.initial_order = [a.handle for a in env.agents]
        return self.initial_order


def episode(entry, method, checkpoint):
    torch.set_num_threads(1)
    for key in list(os.environ):
        if key.startswith('PLANNER_'):
            del os.environ[key]
    start = time.monotonic()
    path = ROOT / entry['path']
    if digest(path) != entry['sha256']:
        raise ValueError('Scenario hash mismatch')
    with deadline(1800):
        scenario = Scenario(path)
        env = scenario.env
        task = signature(env)
        runtime = PlannerRuntime()
        if method == 'sipp_gat':
            priority = GATInitialPriority(scenario, checkpoint)
        elif method == 'sipp_handle':
            priority = HandleOrder()
        elif method == 'sipp':
            priority = None
        else:
            raise ValueError(f'Unknown method: {method}')
        runtime.priority_order = priority
        while not env.dones['__all__']:
            actions = runtime.act(env)
            scenario.step(actions)
        if signature(env) != task:
            raise RuntimeError('Controller changed train tasks')
        metrics = scenario.metrics()
        native = float(env.rewards.normalize(*scenario.returns, num_agents=len(env.agents),
                                             max_episode_steps=env._max_episode_steps))
        if not np.isclose(native, metrics['normalized_reward']):
            raise AssertionError('Native reward mismatch')
        metrics.update(status='ok', scenario=entry['id'], scenario_sha256=entry['sha256'],
                       method=method, stop_visits=len(scenario.served),
                       stop_opportunities=sum(max(0,len(a.waypoints)-2) for a in env.agents),
                       runtime_seconds=time.monotonic()-start,
                       planner_seconds=runtime._time_spent, task_unchanged=True,
                       reference_order=priority.reference_order if priority else None,
                       initial_order=priority.initial_order if priority else None,
                       gat_order=priority.initial_order if method == 'sipp_gat' else None,
                       gat_scores=priority.scores if method == 'sipp_gat' else None)
        return metrics


def worker(task):
    entry, method, checkpoint = task
    try:
        return episode(entry, method, checkpoint)
    except Exception as e:
        return dict(status='error', scenario=entry['id'], scenario_sha256=entry['sha256'],
                    method=method, error=str(e), traceback=traceback.format_exc())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=REPO/'evaluation/ecml2026/runs/final_1694364/best.pt')
    parser.add_argument('--split', choices=['development','test'], default='test')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    checkpoint=args.checkpoint.resolve()
    entries=load_manifest(ROOT)['splits'][args.split]
    config=dict(split=args.split, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                manifest_sha256=digest(ROOT/'data/manifest.json'),
                source_sha256={str(p.relative_to(REPO)):digest(p) for p in [Path(__file__),
                    REPO/'gat/sipp_priority.py',REPO/'gat/graph.py',REPO/'gat/architecture.py',
                    REPO/'gat/waypoint_dispatch.py',REPO/'evaluation/ecml2026/submission/planner/runtime.py',
                    REPO/'evaluation/ecml2026/submission/planner/sipp.py',
                    REPO/'evaluation/ecml2026/submission/planner/netgraph.py']})
    write_json(out/'config.json',config)
    tasks=[(entry, method, checkpoint) for entry in entries for method in ('sipp', 'sipp_handle', 'sipp_gat')]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(worker, task) for task in tasks]
        for future in as_completed(futures):
            row=future.result(); rows.append(row)
            write_json(out/'episodes.json',rows)
            print(json.dumps({k:row.get(k) for k in ('scenario','method','status','normalized_reward','completion_rate','stop_visits','error')}),flush=True)
    if len(rows)!=len(tasks) or any(r['status']!='ok' for r in rows):
        raise RuntimeError('Evaluation incomplete; see episodes.json')
    by={m: sorted((r for r in rows if r['method']==m),key=lambda r:r['scenario']) for m in ('sipp','sipp_handle','sipp_gat')}
    pairs = [(r['scenario'],r['scenario_sha256']) for r in by['sipp']]
    if any([(r['scenario'],r['scenario_sha256']) for r in by[method]] != pairs for method in ('sipp_handle', 'sipp_gat')):
        raise RuntimeError('Scenario pairing mismatch')
    result={}
    for method,group in by.items():
        result[method]=dict(scenarios=len(group),mean_completion=float(np.mean([r['completion_rate'] for r in group])),
            mean_normalized_reward=float(np.mean([r['normalized_reward'] for r in group])),
            sum_normalized_reward=float(sum(r['normalized_reward'] for r in group)),
            completed_trains=sum(round(r['completion_rate']*r['agents']) for r in group),
            total_trains=sum(r['agents'] for r in group),
            stop_visits=sum(r['stop_visits'] for r in group),stop_opportunities=sum(r['stop_opportunities'] for r in group))
    result['handle_order_differs_from_slack']=sum(r['reference_order']!=r['initial_order'] for r in by['sipp_handle'])
    result['changed_initial_orders']=sum(r['reference_order']!=r['gat_order'] for r in by['sipp_gat'])
    result['complete']=True
    write_json(out/'results.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main()
