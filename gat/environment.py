"""Shared Flatland observations, legal actions, waypoint state, and metrics."""
from collections import defaultdict, deque
import numpy as np
from flatland.envs.observations import TreeObsForRailEnv
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rail_env_action import RailEnvActions
from flatland.envs.rewards import ECML2026Rewards
from flatland.envs.step_utils.states import TrainState

TREE_FIELDS = ("dist_own_target_encountered", "dist_other_target_encountered",
    "dist_other_agent_encountered", "dist_potential_conflict", "dist_unusable_switch",
    "dist_to_next_branch", "dist_min_to_target", "num_agents_same_direction",
    "num_agents_opposite_direction", "num_agents_malfunctioning", "speed_min_fractional",
    "num_agents_ready_to_depart")
EXTRA_DIM = 22
OBS_DIM = 21 * 12 + EXTRA_DIM
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


class RecordingRewards(ECML2026Rewards):
    """Capture native penalty categories without evaluating reward callbacks twice."""
    def __init__(self):
        super().__init__()
        self.categories = defaultdict(float)

    def _record(self, values):
        for key, value in values.items():
            self.categories[str(key)] += float(value)
        return sum(values.values())

    def step_reward(self, *args, **kwargs):
        return self._record(self._proxy.step_reward(*args, **kwargs))

    def end_of_episode_reward(self, *args, **kwargs):
        return self._record(self._proxy.end_of_episode_reward(*args, **kwargs))


def normalized_reward(returns, horizon):
    values = np.asarray(returns, dtype=float)
    return float(np.maximum(values, -horizon).sum() / (horizon * len(values)) + 1)


def flatten_tree(tree, scale, agents):
    result = []
    def walk(node, depth):
        missing = node is None or not hasattr(node, "childs")
        result.extend([-np.inf] * 12 if missing else [getattr(node, name) for name in TREE_FIELDS])
        if depth < 2:
            for direction in "LFRB":
                walk(None if missing else node.childs.get(direction), depth + 1)
    walk(tree, 0)
    values = np.asarray(result, dtype=np.float32).reshape(21, 12)
    divisors = np.array([max(scale, 1)] * 7 + [max(agents, 1)] * 3 + [1, max(agents, 1)], dtype=np.float32)
    values = np.nan_to_num(values / divisors, nan=-1, posinf=1, neginf=-1)
    return np.clip(values, -1, 1).ravel().tolist()


class Scenario:
    def __init__(self, path):
        self.rewards = RecordingRewards()
        self.tree = TreeObsForRailEnv(max_depth=2)
        self.env, _ = RailEnvPersister.load_new(str(path), rewards=self.rewards, obs_builder=self.tree)
        # load_new resets the builder before restoring the actual agents in 4.2.6.
        self.tree.set_env(self.env)
        self.tree.reset()
        self.cursor = {a.handle: 1 for a in self.env.agents}
        self.stopped = set()
        self.served = set()
        self.distance_cache = {}
        self.returns = np.zeros(len(self.env.agents), dtype=float)
        self.arrival_times = {}

    @property
    def live(self):
        return [a.handle for a in self.env.agents if a.state != TrainState.DONE]

    def group(self, handle, index=None):
        agent = self.env.agents[handle]
        index = self.cursor[handle] if index is None else index
        return agent.waypoints[min(index, len(agent.waypoints) - 1)]

    def at_group(self, handle, index=None):
        a = self.env.agents[handle]
        return a.current_configuration is not None and any(
            wp.position == a.position and (wp.direction is None or wp.direction == a.direction) for wp in self.group(handle, index))

    def update_waypoints(self):
        for a in self.env.agents:
            h, idx = a.handle, self.cursor[a.handle]
            if self.at_group(h) and a.state == TrainState.STOPPED:
                self.stopped.add((h, idx))
                if idx < len(a.waypoints) - 1:
                    self.served.add((h, idx))
            if (h, idx) in self.stopped and not self.at_group(h) and idx < len(a.waypoints) - 1:
                self.cursor[h] += 1

    def mask(self, handle):
        a = self.env.agents[handle]
        mask = np.zeros(5, dtype=bool)
        mask[0] = mask[4] = True
        config = a.current_configuration or a.initial_configuration
        if a.state != TrainState.DONE:
            for action in (1, 2, 3):
                cell_valid, _, transition_valid, _, action_valid = self.env.rail._check_action_on_agent(RailEnvActions.from_value(action), config)
                mask[action] = cell_valid and transition_valid and action_valid
        return mask

    def observe(self):
        trees = self.tree.get_many(self.env.get_agent_handles())
        result = {}
        e = self.env
        for a in e.agents:
            h = a.handle
            row, col = a.position or a.initial_position
            idx = min(self.cursor[h], len(a.waypoints) - 1)
            wp = self.group(h)[0]
            ed = a.waypoints_earliest_departure[idx]
            la = a.waypoints_latest_arrival[idx]
            horizon = max(e._max_episode_steps, 1)
            extras = [float(a.state == i) for i in range(7)]
            extras += [row / e.height, col / e.width, (a.direction if a.direction is not None else a.initial_direction) / 3,
                wp.position[0] / e.height, wp.position[1] / e.width, (wp.direction / 3 if wp.direction is not None else -1),
                idx / max(len(a.waypoints)-1, 1), e._elapsed_steps / horizon,
                ((la if la is not None else horizon)-e._elapsed_steps) / horizon,
                ((ed if ed is not None else 0)-e._elapsed_steps) / horizon,
                (a.earliest_departure-e._elapsed_steps) / horizon,
                float(a.speed_counter.speed), float(a.malfunction_handler.in_malfunction),
                float(self.at_group(h)), float((h, idx) in self.stopped)]
            vector = flatten_tree(trees.get(h), e.width + e.height, len(e.agents)) + extras
            result[h] = np.clip(np.asarray(vector, dtype=np.float32), -1, 1)
            assert result[h].shape == (OBS_DIM,)
        return result

    def step(self, actions):
        _, rewards, dones, infos = self.env.step(actions)
        for h, reward in rewards.items():
            self.returns[h] += float(reward)
        for a in self.env.agents:
            if a.state == TrainState.DONE and a.handle not in self.arrival_times:
                self.arrival_times[a.handle] = self.env._elapsed_steps
        self.update_waypoints()
        return rewards, dones, infos

    def distances(self, group):
        key = tuple(sorted((tuple(w.position), direction) for w in group
            for direction in (range(4) if w.direction is None else (int(w.direction),))))
        if key in self.distance_cache:
            return self.distance_cache[key]
        e = self.env
        dist = np.full((e.height, e.width, 4), np.inf, dtype=np.float32)
        queue = deque()
        for pos, direction in key:
            dist[pos[0], pos[1], direction] = 0
            queue.append((pos[0], pos[1], direction))
        while queue:
            r, c, direction = queue.popleft()
            dr, dc = DELTAS[direction]
            pr, pc = r-dr, c-dc
            if 0 <= pr < e.height and 0 <= pc < e.width:
                for previous in range(4):
                    if e.rail.get_transition(((pr, pc), previous), direction) and dist[pr, pc, previous] > dist[r, c, direction] + 1:
                        dist[pr, pc, previous] = dist[r, c, direction] + 1
                        queue.append((pr, pc, previous))
        self.distance_cache[key] = dist
        return dist

    def shortest_action(self, handle):
        e, a = self.env, self.env.agents[handle]
        if e._elapsed_steps + 1 < a.earliest_departure:
            return 0
        idx = self.cursor[handle]
        target_idx = idx
        if self.at_group(handle) and idx < len(a.waypoints)-1:
            ed = a.waypoints_earliest_departure[idx] or 0
            if (handle, idx) not in self.stopped or e._elapsed_steps + 1 < ed:
                return 4
            target_idx += 1
        dist = self.distances(self.group(handle, target_idx))
        candidates = []
        config = a.current_configuration or a.initial_configuration
        for action in (1, 2, 3):
            transition = e.rail.apply_action_independent(RailEnvActions.from_value(action), config)
            if transition is not None and self.mask(handle)[action]:
                (pos, direction), _ = transition
                candidates.append((dist[pos[0], pos[1], direction], action))
        return min(candidates)[1] if candidates else 4

    def metrics(self):
        e = self.env
        intermediates = sum(max(0, len(a.waypoints)-2) for a in e.agents)
        return {"normalized_reward": normalized_reward(self.returns, e._max_episode_steps),
            "completion_rate": len(self.arrival_times) / len(e.agents),
            "intermediate_stop_compliance": len(self.served) / intermediates if intermediates else 1.0,
            "delay_steps": sum(max(0, self.arrival_times.get(a.handle, e._elapsed_steps)-a.latest_arrival) for a in e.agents),
            "penalties": dict(self.rewards.categories), "environment_steps": e._elapsed_steps,
            "agents": len(e.agents), "max_steps": int(e._max_episode_steps)}
