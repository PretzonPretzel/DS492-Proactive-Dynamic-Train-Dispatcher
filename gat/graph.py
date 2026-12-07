"""Train conflict graph construction and admission decisions."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

MAX_NODES = 32
FEATURES = 24

def graph_observation(scenario, dispatcher, candidates):
    env = scenario.env
    n = len(env.agents)
    if n > MAX_NODES:
        raise ValueError(f'Graph supports at most {MAX_NODES} trains, received {n}')
    nodes = np.zeros((MAX_NODES, FEATURES), np.float32)
    adjacency = np.eye(MAX_NODES, dtype=bool)
    active = np.zeros(MAX_NODES, bool)
    choices = np.zeros(MAX_NODES, bool)
    choices[candidates] = True
    route_cells = [{wp.position for wp in (dispatcher._set_paths.get(h) or [])}
                   for h in range(n)]
    for h, a in enumerate(env.agents):
        if int(a.state) == 6:
            continue
        active[h] = True
        row, col = a.position or a.initial_position
        direction = a.direction if a.direction is not None else a.initial_direction
        idx = scenario.cursor[h]
        horizon = max(1, env._max_episode_steps)
        route_len = len(dispatcher._set_paths.get(h) or [])
        node = [row/env.height, col/env.width,
                math.sin(direction*math.pi/2), math.cos(direction*math.pi/2)]
        node += [float(int(a.state) == s) for s in range(7)]
        node += [env._elapsed_steps/horizon,
                 (a.earliest_departure-env._elapsed_steps)/horizon,
                 (a.latest_arrival-env._elapsed_steps)/horizon,
                 route_len/horizon,
                 (len(a.waypoints)-idx-1)/max(1, len(a.waypoints)-1),
                 float((h, idx) in scenario.stopped), float(a.speed_counter.speed),
                 float(a.malfunction_handler.in_malfunction), float(choices[h]),
                 0., float(a.position is not None),
                 idx/max(1, len(a.waypoints)-1), float(scenario.at_group(h))]
        nodes[h] = np.clip(node, -2, 2)
    for h in range(n):
        for j in range(h+1, n):
            if active[h] and active[j] and route_cells[h].intersection(route_cells[j]):
                adjacency[h,j] = adjacency[j,h] = True
    nodes[:,20] = (adjacency.sum(-1)-1) / max(1, n-1)
    return {'nodes':nodes, 'adjacency':adjacency, 'active':active, 'choices':choices}


def conflicting_candidates(scenario, dispatcher, actions):
    # Native enum READY_TO_DEPART == 1; import locally to keep the model usable
    # in tests without a simulator instance.
    from flatland.envs.step_utils.states import TrainState
    entering = [h for h in scenario.live if scenario.env.agents[h].state == TrainState.READY_TO_DEPART
                and actions.get(h) in (1,2,3)]
    conflicts = set()
    for a in entering:
        for b in entering:
            if a != b and len(dispatcher._get_free(a,b)) < dispatcher.min_free_cell:
                conflicts.update((a,b))
    return entering, sorted(conflicts)


def resolve_admission(dispatcher, actions, entering, chosen=None):
    """Pinned entering-prevention rule, with the chosen priority processed last.

    The fixed planner normally lets later handles win this ordering. No agent's
    task, physical state, route, or native reward is altered here.
    """
    order = [h for h in entering if h != chosen]
    if chosen is not None:
        order.append(chosen)
    permitted = set(entering)
    for a in order:
        for b in order:
            if a != b and a in permitted and b in permitted:
                if len(dispatcher._get_free(a,b)) < dispatcher.min_free_cell:
                    permitted.remove(a)
    result = dict(actions)
    for h in entering:
        if h not in permitted:
            result[h] = 4
    return result
