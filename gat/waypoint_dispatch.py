"""Ordered-waypoint routing combined with pinned author deadlock avoidance.

Only observable current train state, infrastructure, and published timetables
are used. The controller never changes agent tasks or the native reward.
"""
from collections import defaultdict
import heapq
import math

from flatland.envs.rail_env_action import RailEnvActions
from flatland.envs.rail_trainrun_data_structures import Waypoint
from flatland.envs.step_utils.states import TrainState

DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def configuration(value):
    position, direction = value
    return (tuple(map(int, position)), int(direction))


class WaypointRouter:
    """Reverse dynamic programming over ordered, flexible waypoint groups."""
    def __init__(self, env):
        self.env = env
        self.maps = {}
        self.edges = {}
        self.predecessors = {}

    def successors(self, state):
        if state not in self.edges:
            candidates = {}
            for action in (1, 2, 3):
                cell, nxt, transition, processed, valid = self.env.rail._check_action_on_agent(
                    RailEnvActions.from_value(action), state)
                if cell and transition and valid and nxt is not None:
                    candidates[configuration(nxt)] = processed
            self.edges[state] = tuple(sorted(candidates))
        return self.edges[state]

    def previous(self, state):
        if state not in self.predecessors:
            (r, c), direction = state
            dr, dc = DELTAS[direction]
            pr, pc = r-dr, c-dc
            previous = []
            if 0 <= pr < self.env.height and 0 <= pc < self.env.width:
                for d in range(4):
                    if self.env.rail.get_transition(((pr, pc), d), direction):
                        previous.append(((pr, pc), d))
            self.predecessors[state] = tuple(previous)
        return self.predecessors[state]

    @staticmethod
    def groups(waypoints):
        return tuple(tuple(sorted({(tuple(map(int, w.position)), d)
                     for w in group for d in (range(4) if w.direction is None else (int(w.direction),))}))
                     for group in waypoints)

    def distances(self, groups):
        if not groups:
            return None
        if groups in self.maps:
            return self.maps[groups]
        suffix = self.distances(groups[1:])
        # Native Flatland completes a train immediately on reaching any final
        # target, even when intermediate service is still outstanding. Avoid
        # those cells on earlier legs rather than exploiting early completion.
        forbidden = {state[0] for state in groups[-1]} if len(groups) > 1 else set()
        dist = {}
        heap = []
        for goal in groups[0]:
            if goal[0] in forbidden:
                continue
            cost = 0 if suffix is None else suffix.get(goal, math.inf)
            if math.isfinite(cost):
                dist[goal] = cost
                heapq.heappush(heap, (cost, goal))
        while heap:
            cost, state = heapq.heappop(heap)
            if dist.get(state) != cost:
                continue
            for previous in self.previous(state):
                if previous[0] in forbidden:
                    continue
                if cost + 1 < dist.get(previous, math.inf):
                    dist[previous] = cost + 1
                    heapq.heappush(heap, (cost + 1, previous))
        self.maps[groups] = dist
        return dist

    def route(self, initial, waypoints):
        state = configuration(initial)
        groups = self.groups(waypoints)
        result = [Waypoint(*state)]
        while groups:
            dist = self.distances(groups)
            cost = dist.get(state, math.inf)
            if not math.isfinite(cost):
                return None
            suffix = self.distances(groups[1:])
            terminal = 0 if suffix is None else suffix.get(state, math.inf)
            if state in groups[0] and cost == terminal:
                groups = groups[1:]
                continue
            following = [nxt for nxt in self.successors(state)
                         if dist.get(nxt, math.inf) == cost - 1]
            if not following:
                raise RuntimeError("Waypoint distance map disagrees with rail action graph")
            state = following[0]
            result.append(Waypoint(*state))
        return result


def make_dispatcher(scenario, author_class, entering_prevention=True, switches=True):
    """Adapt source through subclassing; do not edit the pinned author checkout."""
    class ServiceDispatcher(author_class):
        def __init__(self):
            super().__init__(seed=0, use_entering_prevention=entering_prevention,
                             use_switches_heuristic=switches)
            self.scenario = scenario
            self.router = WaypointRouter(scenario.env)
            self.route_cache = {}
            self.required_holds = 0

        def _find_alternative(self, agent):
            # The parent alternative handler can drop scheduled stops. Routes
            # here are recomputed from the unchanged ordered waypoint task.
            return

        def _rebuild_opp_agent_map(self, handle, overlap):
            self.opp_agent_map[handle] = set()
            for position in overlap:
                other = self.agent_positions[position]
                if other == -1 or other == handle:
                    continue
                route = self._set_paths.get(other) or []
                # At an initial dead end, the first MOVE_FORWARD reverses the
                # stored direction. Compare the intended outgoing direction.
                heading = (route[1].direction if len(route)>1 and
                           route[0].direction != route[1].direction and
                           self.rail_env.rail.is_dead_end(position)
                           else self.rail_env.agents[other].direction)
                if any(direction != heading for direction in
                       self.shortest_distance_positions_directions_agent_map[handle][position]):
                    self.opp_agent_map[handle].add(other)

        def _start_step(self):
            self._build_agent_position_map()
            for agent in self.rail_env.agents:
                h = agent.handle
                if agent.state == TrainState.DONE:
                    self._set_paths[h] = None
                    continue
                index = self.scenario.cursor[h]
                if self.scenario.at_group(h) and index < len(agent.waypoints)-1:
                    index += 1
                state = configuration(agent.current_configuration or agent.initial_configuration)
                key = (h, state, index)
                if key not in self.route_cache:
                    self.route_cache[key] = self.router.route(state, agent.waypoints[index:])
                # Parent implementation trims lists; keep cached paths immutable.
                route = self.route_cache[key]
                self._set_paths[h] = None if route is None else list(route)
            # Rebuild route sets rather than incrementally removing cells: an
            # ordered service can revisit the same configuration in later legs.
            for agent in self.rail_env.agents:
                self.init_shortest_distance_positions(agent, agent.handle)
            for agent in self.rail_env.agents:
                h = agent.handle
                self.opp_agent_map[h] = set()
                self.shortest_distance_agent_map[h].fill(0)
                self.shortest_distance_agent_len[h] = 0
                if agent.state == TrainState.DONE or self._set_paths[h] is None:
                    continue
                overlap = self.shortest_distance_positions_agent_map[h].intersection(
                    self._collect_all_agent_positions())
                self._rebuild_opp_agent_map(h, overlap)
                self._rebuild_shortest_distance_agent_map(agent, h)
            self._extract_agent_can_move()

        def actions(self):
            env = self.scenario.env
            handles = list(env.get_agent_handles())
            actions = self.act_many(handles, [env] * len(handles))
            for h in self.scenario.live:
                agent = env.agents[h]
                index = self.scenario.cursor[h]
                if env._elapsed_steps + 1 < agent.earliest_departure:
                    actions[h] = 0
                elif self.scenario.at_group(h) and index < len(agent.waypoints)-1:
                    departure = agent.waypoints_earliest_departure[index] or 0
                    if (h, index) not in self.scenario.stopped or env._elapsed_steps + 1 < departure:
                        actions[h] = 4
                        self.required_holds += 1
            return {h: int(getattr(action, 'value', action)) for h, action in actions.items()
                    if h in self.scenario.live}

    return ServiceDispatcher()
