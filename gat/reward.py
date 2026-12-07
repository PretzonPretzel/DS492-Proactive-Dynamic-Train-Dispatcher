"""Training-only cooperative reward; native evaluation remains unchanged."""

def training_reward(completed, served, live, agents, scheduled_stops, horizon):
    if agents <= 0 or horizon <= 0:
        raise ValueError("agents and horizon must be positive")
    return (2 * completed / agents + 0.5 * served / max(1, scheduled_stops)
            - 0.1 * live / agents / horizon)
