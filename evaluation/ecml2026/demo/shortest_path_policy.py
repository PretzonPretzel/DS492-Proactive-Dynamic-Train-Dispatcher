
from typing import Any, Dict, List

from flatland.envs.RailEnvPolicy import RailEnvPolicy
from flatland.envs.step_utils.states import TrainState

from submission.planner.netgraph import (
    NetGraph,
    DO_NOTHING,
    MOVE_FORWARD,
    MOVE_LEFT,
    MOVE_RIGHT,
)


class ShortestPathPolicy(RailEnvPolicy):
    """
    Independent shortest-path routing baseline.

    Each train selects the legal next track segment
    with the shortest remaining distance to its goal.

    Unlike SIPP, this policy does not use:
    - Shared track reservations
    - Train-to-train coordination
    - Conflict prediction
    - Time-aware path planning
    """

    def __init__(self):
        super().__init__()

        self.graph = None
        self.distances = {}

    def _setup(self, env):
        self.graph = NetGraph(env)

        for agent in env.agents:
            goals = frozenset(
                self.graph.node_of(
                    position,
                    int(direction),
                )
                for position, direction in agent.targets
            )

            self.distances[agent.handle] = (
                self.graph.dist_to_goals(goals)
            )

        print(
            f"Shortest-path controller initialized "
            f"for {env.get_num_agents()} trains"
        )

    def _get_action(self, env, handle):
        agent = env.agents[handle]

        # Completed trains require no further actions
        if agent.state == TrainState.DONE:
            return DO_NOTHING

        # Wait for Flatland's scheduled departure
        if agent.state == TrainState.WAITING:
            return DO_NOTHING

        # Trains not yet on the map attempt to depart.
        # Flatland enforces earliest departure times.
        if agent.position is None:
            return MOVE_FORWARD

        # Current railway node
        node = self.graph.node_of(
            agent.position,
            int(agent.direction),
        )

        # Find legal outgoing railway connections
        successors = self.graph.successors(node)

        if len(successors) == 0:
            return DO_NOTHING

        distances = self.distances[handle]

        # Prefer forward movement when distances tie
        action_priority = {
            MOVE_FORWARD: 0,
            MOVE_LEFT: 1,
            MOVE_RIGHT: 2,
        }

        best_action = DO_NOTHING
        best_score = (float("inf"), float("inf"))

        for next_node in successors:
            next_node = int(next_node)

            distance = int(distances[next_node])

            # Skip unreachable destinations
            if distance == 65535:
                continue

            action = self.graph.action_for(
                node,
                next_node,
            )

            score = (
                distance,
                action_priority.get(action, 3),
            )

            if score < best_score:
                best_score = score
                best_action = action

        return int(best_action)

    def act_many(
        self,
        handles: List[int],
        observations: List[Any],
        **kwargs,
    ) -> Dict[int, int]:

        if not observations:
            return {}

        # Our existing observation builder provides
        # (environment, agent_handle) for each train.
        env = observations[0][0]

        if self.graph is None:
            self._setup(env)

        return {
            handle: self._get_action(env, handle)
            for handle in handles
        }

    def act(self, observation: Any, **kwargs):
        env, handle = observation

        if self.graph is None:
            self._setup(env)

        return self._get_action(env, handle)

