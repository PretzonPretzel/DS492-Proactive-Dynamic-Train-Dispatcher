#!/usr/bin/env python3
"""Train GPU GAT+PPO admission priorities and evaluate the frozen checkpoint.

Example: .venv-ecml/bin/python gat/main.py --episodes 512 --workers 8
"""
from __future__ import annotations

import argparse
from collections import deque
import importlib.metadata
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
from gat.service_dispatch import ROOT, StateOnlyObservation, load_author, task_signature
from gat.data import (
    digest, episode_digest, load_manifest, write_json)
from gat.environment import Scenario
from gat.waypoint_dispatch import make_dispatcher
from gat.reward import training_reward
from gat.gat_ppo import (
    GraphActorCritic, act_batch, conflicting_candidates, graph_observation,
    ppo_update, resolve_admission)

GAMMA = .999


class DispatchEpisode:
    def __init__(self, entry, policy):
        if digest(ROOT/entry['path']) != entry['sha256']:
            raise ValueError('Scenario bytes changed')
        self.started = time.monotonic()
        self.entry, self.policy = entry, policy
        self.scenario = Scenario(ROOT/entry['path'])
        self.env = self.scenario.env
        self.signature = task_signature(self.env)
        builder = StateOnlyObservation()
        builder.set_env(self.env)
        self.env.obs_builder = builder
        self.dispatcher, self.cleanup = None, lambda: None
        if policy != 'shortest_path':
            author, self.cleanup = load_author()
            self.dispatcher = make_dispatcher(self.scenario, author, switches=False,
                                             entering_prevention=policy == 'planner')
        self.pending = None
        self.decisions = self.changed_actions = self.agent_transitions = 0
        self.stop_count = sum(max(0,len(a.waypoints)-2) for a in self.env.agents)

    def advance(self, chosen=None):
        scenario, env = self.scenario, self.env
        reward, duration = 0., 0
        actions = None
        if self.pending is not None:
            raw, entering, candidates = self.pending
            if self.policy == 'multi_agent':
                from gat.multi_agent import resolve_requests
                actions = resolve_requests(self.dispatcher, raw, entering, candidates, chosen)
            else:
                if chosen not in candidates:
                    raise ValueError('Unmasked admission priority')
                actions = resolve_admission(self.dispatcher, raw, entering, chosen)
            reference = resolve_admission(self.dispatcher, raw, entering)
            self.changed_actions += int(actions != reference)
            self.decisions += 1
            self.pending = None
        while not env.dones['__all__']:
            if time.monotonic()-self.started > 300:
                raise TimeoutError('Episode exceeded 300 seconds')
            if actions is None:
                if self.policy == 'shortest_path':
                    actions = {h:scenario.shortest_action(h) for h in scenario.live}
                else:
                    actions = self.dispatcher.actions()
                    if self.policy in ('gat_ppo', 'multi_agent'):
                        entering, candidates = conflicting_candidates(scenario, self.dispatcher, actions)
                        if candidates:
                            self.pending = (actions, entering, candidates)
                            return {'done':False, 'graph':graph_observation(scenario,self.dispatcher,candidates),
                                    'reward':reward, 'duration':duration}
                        actions = resolve_admission(self.dispatcher, actions, entering)
            before_completed, before_stops = len(scenario.arrival_times), len(scenario.served)
            live_count = len(scenario.live)
            self.agent_transitions += live_count
            scenario.step(actions)
            # Explicit training-only cooperative objective; native scoring is
            # preserved and reported separately. No rewards for skipping stops.
            step_reward = training_reward(len(scenario.arrival_times)-before_completed,
                                          len(scenario.served)-before_stops, live_count,
                                          len(env.agents), self.stop_count, env._max_episode_steps)
            reward += GAMMA**duration * step_reward
            duration += 1
            actions = None
        if task_signature(env) != self.signature:
            raise RuntimeError('Controller changed the scored task')
        metrics = scenario.metrics()
        metrics.update(scenario=self.entry['id'], scenario_sha256=self.entry['sha256'],
                       scheduled_stop_visits=len(scenario.served),
                       scheduled_stop_opportunities=self.stop_count,
                       admission_decisions=self.decisions, changed_priority_steps=self.changed_actions,
                       agent_transitions=self.agent_transitions, status='ok',
                       scored_task_unchanged=True, runtime_seconds=time.monotonic()-self.started)
        self.cleanup()
        return {'done':True, 'metrics':metrics, 'reward':reward, 'duration':duration}


def worker(connection):
    torch.set_num_threads(1)
    episode = None
    try:
        while True:
            command, payload = connection.recv()
            if command == 'close':
                break
            if command == 'reset':
                entry, policy = payload
                episode = DispatchEpisode(entry,policy)
                connection.send(episode.advance())
            elif command == 'step':
                connection.send(episode.advance(payload))
            else:
                raise ValueError(command)
    except EOFError:
        pass
    except BaseException:
        connection.send({'error':traceback.format_exc()})
    finally:
        if episode is not None:
            episode.cleanup()
        connection.close()


class EpisodePool:
    def __init__(self, workers):
        self.connections, self.processes = [], []
        context = mp.get_context('spawn')
        for _ in range(workers):
            parent, child = context.Pipe()
            process = context.Process(target=worker,args=(child,),daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def close(self):
        for connection in self.connections:
            try:
                connection.send(('close',None))
            except (BrokenPipeError, EOFError):
                pass
        for process in self.processes:
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for connection in self.connections:
            connection.close()

    def run(self, entries, policy, model=None, device='cpu', sample=False):
        pending = deque(enumerate(entries))
        busy, sequences, results = {}, {}, {}
        completed_sequences = []
        started = time.monotonic()
        def assign(connection):
            if pending:
                index, entry = pending.popleft()
                busy[connection] = index
                sequences[connection] = []
                connection.send(('reset',(entry,policy)))
        for connection in self.connections:
            assign(connection)
        while busy:
            available = wait(list(busy),timeout=30)
            if not available:
                if any(not p.is_alive() for p in self.processes):
                    raise RuntimeError('Simulator worker exited unexpectedly')
                if time.monotonic()-started > max(600, len(entries)*300):
                    raise TimeoutError('Evaluation workers stalled')
                continue
            graphs, ready = [], []
            for connection in available:
                message = connection.recv()
                if 'error' in message:
                    raise RuntimeError(message['error'])
                sequence = sequences[connection]
                if sequence:
                    sequence[-1].update(reward=message['reward'],duration=message['duration'])
                if message['done']:
                    index = busy.pop(connection)
                    results[index] = message['metrics']
                    completed_sequences.append(sequence)
                    assign(connection)
                else:
                    ready.append(connection)
                    graphs.append(message['graph'])
            if ready:
                if policy == 'multi_agent':
                    from gat.multi_agent import act_batch as multi_act
                    actions, logprobs, values = multi_act(model,graphs,device,sample)
                else:
                    actions, logprobs, values = act_batch(model,graphs,device,sample)
                for connection, graph, action, logprob, value in zip(ready,graphs,actions,logprobs,values):
                    action = action if policy == 'multi_agent' else int(action)
                    sequences[connection].append({'graph':graph,'action':action,
                                                   'logprob':float(logprob),'value':float(value)})
                    connection.send(('step',action))
        return [results[i] for i in range(len(entries))], completed_sequences


def summarize(rows):
    stops = sum(r['scheduled_stop_visits'] for r in rows)
    opportunities = sum(r['scheduled_stop_opportunities'] for r in rows)
    return {'episodes':len(rows), 'completion':float(np.mean([r['completion_rate'] for r in rows])),
            'normalized_reward':float(np.mean([r['normalized_reward'] for r in rows])),
            'stop_visits':stops, 'stop_opportunities':opportunities,
            'stop_visit_rate':stops/opportunities if opportunities else None,
            'admission_decisions':sum(r['admission_decisions'] for r in rows),
            'changed_priority_steps':sum(r['changed_priority_steps'] for r in rows),
            'environment_steps':sum(r['environment_steps'] for r in rows),
            'agent_transitions':sum(r['agent_transitions'] for r in rows)}


def new_test_entries(output, seed_start):
    """Fix an untouched scenario corpus after checkpoint selection."""
    from flatland.envs.persistence import RailEnvPersister
    from flatland.envs.rewards import ECML2026Rewards
    sys.path.insert(0,str(ROOT/'upstream'))
    from reinforcement_learning.create_curriculum_envs import create_curriculum_env
    existing = load_manifest(ROOT)
    seen = {e['episode_sha256'] for entries in existing['splits'].values() for e in entries}
    previous = REPO/'evaluation/ecml2026/runs/service_dispatch_v5/fresh_manifest.json'
    if previous.exists():
        seen.update(e['episode_sha256'] for e in json.loads(previous.read_text())['entries'])
    entries = []
    directory = output/'unseen_scenarios'
    directory.mkdir(parents=True)
    for i in range(27):
        seed = seed_start+i
        random.seed(seed)
        np.random.seed(seed)
        scene = ('scene_1','scene_4','scene_5')[i%3]
        agents, length = (1,10,25)[(i//3)%3], (2,3,4)[(i//9)%3]
        path = directory/f'unseen_{seed}_{scene}_ll{length}_a{agents}.pkl'
        env = create_curriculum_env(scene=scene,n_agents_range=(agents,agents),line_length=length)
        env.reset(random_seed=seed)
        RailEnvPersister.save(env,str(path))
        reloaded, _ = RailEnvPersister.load_new(str(path),rewards=ECML2026Rewards())
        signature = episode_digest(reloaded)
        if signature in seen:
            raise RuntimeError('Untouched scenario overlaps an existing corpus')
        seen.add(signature)
        entries.append({'id':path.stem,'path':os.path.relpath(path, ROOT), 'seed':seed,
                        'sha256':digest(path), 'episode_sha256':signature})
    write_json(output/'unseen_manifest.json',{'entries':entries})
    return entries


def comparison(reference, candidate):
    if [(r['scenario'],r['scenario_sha256']) for r in reference] != [
            (r['scenario'],r['scenario_sha256']) for r in candidate]:
        raise RuntimeError('Unpaired evaluation')
    delta = np.array([b['completion_rate']-a['completion_rate'] for a,b in zip(reference,candidate)])
    rng = np.random.default_rng(104729)
    interval = np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
    return {'completion_delta':float(delta.mean()), 'paired_scenario_bootstrap_95_interval':interval.tolist(),
            'wins':int((delta>1e-10).sum()),'ties':int((abs(delta)<=1e-10).sum()),
            'losses':int((delta< -1e-10).sum()),
            'higher_completion_and_no_lower_stop_service':bool(delta.mean()>0 and
                sum(r['scheduled_stop_visits'] for r in candidate)>=sum(r['scheduled_stop_visits'] for r in reference))}


def checkpoint(path, model, optimizer, state):
    temporary = path.with_suffix('.tmp')
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'state':state,
                'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),
                'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},temporary)
    temporary.replace(path)


def run(args):
    from filelock import FileLock
    output = args.output.resolve()
    if not output.is_relative_to(REPO.resolve()):
        raise ValueError(f'Output must be inside {REPO.resolve()} for scenario manifest paths')
    output.mkdir(parents=True,exist_ok=True)
    with FileLock(str(output/'.lock'),timeout=0):
        if (output/'config.json').exists():
            raise FileExistsError('Use a new output directory; this experimental runner does not resume')
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        device = torch.device(args.device)
        if args.multi_agent:
            from gat.multi_agent import MultiAgentActorCritic
            model = MultiAgentActorCritic().to(device)
        else:
            model = GraphActorCritic().to(device)
        learned_policy = 'multi_agent' if args.multi_agent else 'gat_ppo'
        optimizer = torch.optim.Adam(model.parameters(),lr=3e-4)
        manifest = load_manifest(ROOT)
        load_author()[1]()  # Acquire and verify the pinned planner before hashing its source.
        sources = [Path(__file__), REPO/'gat/service_dispatch.py',
                   *(REPO/'gat'/name for name in ('gat_ppo.py', 'graph.py', 'architecture.py', 'ppo.py', 'reward.py')),
                   REPO/'gat/multi_agent.py', REPO/'gat/waypoint_dispatch.py',
                   REPO/'gat/environment.py',
                   ROOT/'paper_upstream/flatland-baselines/flatland_baselines/deadlock_avoidance_heuristic/policy/deadlock_avoidance_policy.py']
        config = {**vars(args),'output':str(output),'device':str(device),
                  'torch':torch.__version__,'flatland':importlib.metadata.version('flatland-rl'),
                  'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None,
                  'dataset_sha256':digest(ROOT/'data/manifest.json'),
                  'source_sha256':{str(p.relative_to(REPO)):digest(p) for p in sources},
                  'architecture':('shared binary train actors, centralized pooled critic' if args.multi_agent else 'train-pointer actor, pooled critic') + '; two 64-wide four-head additive GAT layers',
                  'policy_scope':'priority among conflicting ready-to-depart trains; frozen service/DLA routing',
                  'training_reward':'2*completed/agents + 0.5*served/max(1,scheduled_stops) - 0.1*live/agents/horizon each native step',
                  'evaluation_reward':'unchanged native ECML2026Rewards',
                  'ppo':{'gamma_per_environment_step':GAMMA,'gae_lambda_per_decision':.95,
                         'epochs':4,'batch_size':128,'clip':.2,'entropy':.01,'learning_rate':3e-4},
                  'selection':'validation completion, then opportunity-weighted stop rate, then native reward; trained checkpoints only',
                  'unseen_seed_range':[args.unseen_seed,args.unseen_seed+26]}
        write_json(output/'config.json',config)
        print(json.dumps({'started':True,'output':str(output),'device':str(device),'gpu':config['gpu']}),flush=True)
        pool = EpisodePool(args.workers)
        rng = np.random.default_rng(args.seed)
        state = {'episodes':0,'agent_transitions':0,'environment_steps':0,'decisions':0,'updates':0,
                 'best_key':[-1,-1,-1],'best_episodes':None,'history':[]}
        started = time.monotonic()
        try:
            while state['episodes'] < args.episodes:
                count = min(args.batch_episodes,args.episodes-state['episodes'])
                entries = [manifest['splits']['train'][int(i)] for i in rng.integers(0,len(manifest['splits']['train']),count)]
                model.eval()
                rows, sequences = pool.run(entries,learned_policy,model,device,sample=True)
                model.train()
                if args.multi_agent:
                    from gat.multi_agent import ppo_update as multi_update
                    stats = multi_update(model,optimizer,sequences,device)
                else:
                    stats = ppo_update(model,optimizer,sequences,device)
                summary = summarize(rows)
                state['episodes'] += count
                for key in ('agent_transitions','environment_steps'):
                    state[key] += summary[key]
                state['decisions'] += stats['decisions']
                state['updates'] += stats['updates']
                progress = {'phase':'training','episodes':state['episodes'], 'training':summary,
                            'ppo':stats,'elapsed_seconds':time.monotonic()-started}
                print(json.dumps(progress),flush=True)
                if state['episodes'] % args.validation_interval == 0 or state['episodes'] == args.episodes:
                    model.eval()
                    validation, _ = pool.run(manifest['splits']['validation'],learned_policy,model,device)
                    metrics = summarize(validation)
                    key = [metrics['completion'],metrics['stop_visit_rate'] or 0.,metrics['normalized_reward']]
                    history = {'training_episodes':state['episodes'],**metrics}
                    state['history'].append(history)
                    if key > state['best_key']:
                        state['best_key'],state['best_episodes'] = key,state['episodes']
                        checkpoint(output/'best.pt',model,optimizer,state)
                        write_json(output/'best_validation_episodes.json',validation)
                    write_json(output/'learning_curve.json',state['history'])
                    print(json.dumps({'phase':'validation',**history}),flush=True)
                checkpoint(output/'latest.pt',model,optimizer,state)
                write_json(output/'progress.json',{**state,'phase':'training','elapsed_seconds':time.monotonic()-started})
            if state['updates'] == 0:
                raise RuntimeError('No PPO updates occurred; cannot call this a trained policy')
            payload = torch.load(output/'best.pt',map_location=device,weights_only=False)
            model.load_state_dict(payload['model'])
            model.eval()
            frozen = {'checkpoint_sha256':digest(output/'best.pt'),'best_episodes':state['best_episodes'],
                      'selection':config['selection'],'source_sha256':config['source_sha256'],
                      'unseen_seed_range':config['unseen_seed_range']}
            write_json(output/'frozen_checkpoint.json',frozen)
            write_json(output/'progress.json',{**state,'phase':'evaluation','elapsed_seconds':time.monotonic()-started})
            sets = {'public_test':manifest['splits']['test'],
                    'unseen':new_test_entries(output,args.unseen_seed)}
            results = {}
            for split, entries in sets.items():
                results[split] = {}
                all_rows = {}
                for policy in ('shortest_path','planner','gat_ppo'):
                    rows, _ = pool.run(entries,learned_policy if policy == 'gat_ppo' else policy,model,device)
                    all_rows[policy] = rows
                    write_json(output/split/f'{policy}_episodes.json',rows)
                    results[split][policy] = summarize(rows)
                    write_json(output/'results.json',results)
                    print(json.dumps({'phase':'evaluation','split':split,'policy':policy,**results[split][policy]}),flush=True)
                for reference in ('shortest_path','planner'):
                    results[split][f'gat_ppo_vs_{reference}'] = comparison(all_rows[reference],all_rows['gat_ppo'])
                write_json(output/'results.json',results)
            for relative, sha in config['source_sha256'].items():
                if digest(REPO/relative) != sha:
                    raise RuntimeError(f'Experiment source changed during run: {relative}')
            if digest(output/'best.pt') != frozen['checkpoint_sha256']:
                raise RuntimeError('Frozen checkpoint changed')
            write_json(output/'progress.json',{**state,'phase':'complete','elapsed_seconds':time.monotonic()-started,
                       'evaluation_controller_episodes':162,'training_complete':True})
            lines = ['# GAT + PPO admission-priority pilot','',
                     'Single training seed; hybrid planner plus learned departure priorities. This is not a reproduction of Mohanty et al. (2020).',
                     '',f"Training: {state['episodes']} episodes, {state['agent_transitions']} agent transitions, {state['decisions']} learned priority decisions, {state['updates']} optimizer steps.",
                     f"Validation-selected checkpoint after {state['best_episodes']} training episodes. Evaluation checkpoint SHA256: `{frozen['checkpoint_sha256']}`.",'',
                     '| Set | Controller | Completion | Scheduled stops served | Native normalized reward |',
                     '|---|---|---:|---:|---:|']
            for split, result in results.items():
                for policy in ('shortest_path','planner','gat_ppo'):
                    r = result[policy]
                    lines.append(f"| {split} | {policy} | {100*r['completion']:.2f}% | {100*r['stop_visit_rate']:.2f}% | {r['normalized_reward']:.4f} |")
            lines += ['', 'Public tests were inspected in earlier experiments; the unseen corpus was generated after checkpoint selection and checked for overlap with training, validation, public tests, and the earlier fresh corpus.',
                      'Native evaluation rewards and tasks are unchanged. Training uses the explicitly recorded completion/service objective. The policy cannot change routes or override required holds or DLA movement checks.',
                      'Confidence intervals in results.json resample scenarios, not training seeds. These results do not establish a universal guarantee or isolate GAT versus an MLP; both require further experiments.']
            (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
            print(json.dumps({'complete':True,'report':str(output/'REPORT.md')}),flush=True)
        finally:
            pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--multi-agent', action='store_true', help='Use shared binary train agents with a centralized critic')
    parser.add_argument('--episodes',type=int,default=512)
    parser.add_argument('--batch-episodes',type=int,default=64)
    parser.add_argument('--validation-interval',type=int,default=128)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--unseen-seed',type=int,default=50000)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--output',type=Path,default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = REPO / 'evaluation/ecml2026/runs' / ('multi_agent_ppo_v1' if args.multi_agent else 'gat_ppo_admission_v1')
    if args.episodes < 1 or args.workers < 1 or args.batch_episodes < 1:
        parser.error('episodes, workers and batch-episodes must be positive')
    if args.validation_interval < 1 or args.validation_interval % args.batch_episodes:
        parser.error('validation interval must be a positive multiple of batch-episodes')
    run(args)


if __name__ == '__main__':
    main()
