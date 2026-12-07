"""Use the existing GAT checkpoint to order SIPP's initial reservations."""
from types import SimpleNamespace
import numpy as np
import torch
from .architecture import GraphActorCritic
from .graph import graph_observation
from .ppo import pack_graphs
from .waypoint_dispatch import WaypointRouter, configuration


class GATInitialPriority:
    """Rank all trains once, before the author SIPP planner makes reservations.

    The network was trained for competing departures, so applying it to all
    initial trains is a transfer experiment, not SIPP-specific training.
    """
    def __init__(self, scenario, checkpoint, device='cpu'):
        self.scenario = scenario
        self.device = torch.device(device)
        self.model = GraphActorCritic().to(self.device)
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload['model'])
        self.model.eval()
        self.initial_order = self.reference_order = self.scores = None

    def __call__(self, env, reference_order):
        router = WaypointRouter(env)
        paths = {}
        for agent in env.agents:
            index = self.scenario.cursor[agent.handle]
            if self.scenario.at_group(agent.handle) and index < len(agent.waypoints)-1:
                index += 1
            state = configuration(agent.current_configuration or agent.initial_configuration)
            paths[agent.handle] = router.route(state, agent.waypoints[index:])
        graph = graph_observation(self.scenario, SimpleNamespace(_set_paths=paths), reference_order)
        with torch.inference_mode():
            logits, _ = self.model(*pack_graphs([graph], self.device))
        scores = logits[0].cpu().numpy()
        if not np.isfinite(scores[reference_order]).all():
            raise ValueError('Non-finite GAT priority scores')
        # Stable ties preserve the author's original slack order.
        order = sorted(reference_order, key=lambda h: -float(scores[h]))
        self.reference_order, self.initial_order = list(reference_order), order
        self.scores = {int(h): float(scores[h]) for h in reference_order}
        return order
