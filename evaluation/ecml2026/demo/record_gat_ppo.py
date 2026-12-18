
from pathlib import Path
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flatland.envs.step_utils.states import TrainState
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rewards import ECML2026Rewards
from flatland.utils.rendertools import RenderTool

from gat.environment import Scenario
import torch
from gat.architecture import GraphActorCritic
from gat.ppo import act_batch
from gat.graph import conflicting_candidates, graph_observation, resolve_admission
from gat.service_dispatch import StateOnlyObservation, load_author
from gat.waypoint_dispatch import make_dispatcher


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

OUTPUT = Path("demo/gat_ppo_simulation.mp4")
EVENTS_OUTPUT = Path("demo/gat_ppo_completion_events.json")

FPS = 10

# Train marker appearance
MARKER_RADIUS = 9
MARKER_COLOR = "#FFD54A"
MARKER_OUTLINE = "#000000"
MARKER_TEXT_COLOR = "#000000"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Initialize Flatland and SIPP
# --------------------------------------------------

scenario = Scenario(SCENARIO)
env = scenario.env
builder = StateOnlyObservation()
builder.set_env(env)
env.obs_builder = builder
author, cleanup = load_author()
dispatcher = make_dispatcher(scenario, author, switches=False, entering_prevention=False)
model = GraphActorCritic()
payload = torch.load("../../evaluation/ecml2026/runs/final_1694364/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(payload["model"])
model.eval()
decisions = 0
changed_actions = 0
renderer = RenderTool(env, gl="PILSVG")

max_steps = env._max_episode_steps


# --------------------------------------------------
# Set up video recording
# --------------------------------------------------

writer = imageio.get_writer(
    str(OUTPUT),
    fps=FPS,
    codec="libx264",
    macro_block_size=16,
)

try:
    marker_font = ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        12,
    )
except OSError:
    marker_font = ImageFont.load_default()


# --------------------------------------------------
# Render frames with highlighted train markers
# --------------------------------------------------

# Train states synchronized with every video frame
train_state_frames = []

def record_frame():
    renderer.render_env(
        show=False,
        show_observations=False,
    )

    # Retrieve the current Flatland image
    frame = Image.fromarray(
        np.asarray(renderer.get_image(), dtype=np.uint8)
    ).convert("RGB")

    draw = ImageDraw.Draw(frame)

    # Convert railway grid coordinates to image pixels.
    # Account for the small renderer border.
    border_x = 2
    border_y = 2

    cell_width = (frame.width - 2 * border_x) / env.width
    cell_height = (frame.height - 2 * border_y) / env.height

    # Draw a marker for each active train
    for agent in env.agents:

        # Skip trains not currently on the railway
        if agent.position is None:
            continue

        # Completed trains are handled by the
        # right-hand panel's green checkmarks.
        if agent.state == TrainState.DONE:
            continue

        row, col = agent.position

        # Convert Flatland (row, column) to image (x, y)
        x = border_x + (col + 0.5) * cell_width
        y = border_y + (row + 0.5) * cell_height

        # Draw yellow circle with black border
        draw.ellipse(
            (
                x - MARKER_RADIUS,
                y - MARKER_RADIUS,
                x + MARKER_RADIUS,
                y + MARKER_RADIUS,
            ),
            fill=MARKER_COLOR,
            outline=MARKER_OUTLINE,
            width=2,
        )

        # Draw train ID inside the circle
        draw.text(
            (x, y),
            str(agent.handle),
            fill=MARKER_TEXT_COLOR,
            font=marker_font,
            anchor="mm",
        )

    # Add annotated frame to the recording
    writer.append_data(np.asarray(frame, dtype=np.uint8))

    # Record each train's Flatland state for this video frame
    train_state_frames.append({
        str(agent.handle): agent.state.name
        for agent in env.agents
    })


# --------------------------------------------------
# Execute simulation and track train completion
# --------------------------------------------------

steps = 0
completion_events = []
completed_trains = set()

try:
    # Capture the initial railway environment
    record_frame()

    for step in range(max_steps):

        actions = dispatcher.actions()
        entering, candidates = conflicting_candidates(scenario, dispatcher, actions)
        if candidates:
            graph = graph_observation(scenario, dispatcher, candidates)
            chosen = int(act_batch(model, [graph], "cpu", sample=False)[0][0])
            resolved = resolve_admission(dispatcher, actions, entering, chosen)
            changed_actions += int(resolved != resolve_admission(dispatcher, actions, entering))
            decisions += 1
            actions = resolved
        else:
            actions = resolve_admission(dispatcher, actions, entering)
        rewards, dones, infos = scenario.step(actions)
        steps += 1

        # Detect trains reaching their destinations
        for agent in env.agents:

            if (
                agent.state == TrainState.DONE
                and agent.handle not in completed_trains
            ):
                completed_trains.add(agent.handle)

                completion_events.append({
                    "train": agent.handle,
                    "step": steps,
                })

                print(
                    f"Train {agent.handle} "
                    f"completed at step {steps}"
                )

        # Capture the new railway state
        record_frame()

        if steps % 25 == 0:
            print(f"Recorded {steps} simulation steps")

        if dones["__all__"]:
            print(
                "All agents finished or episode terminated."
            )
            break

finally:
    writer.close()
    cleanup()


# --------------------------------------------------
# Save completion events for dynamic panel
# --------------------------------------------------

completion_data = {
    "scenario": SCENARIO,
    "total_trains": env.get_num_agents(),
    "total_steps": steps,
    "fps": FPS,
    "events": completion_events,
}

with open(EVENTS_OUTPUT, "w") as f:
    json.dump(completion_data, f, indent=4)


# --------------------------------------------------
# Final summary
# --------------------------------------------------

completion_percentage = (
    len(completed_trains) / env.get_num_agents() * 100
)

print("-" * 50)
print(f"Simulation steps: {steps}")
print(f"Completed trains: {len(completed_trains)}/{env.get_num_agents()}")
print(f"Completion rate: {completion_percentage:.1f}%")
print(f"Video saved to: {OUTPUT}")
print(f"Events saved to: {EVENTS_OUTPUT}")

# Export train states for the dynamic information panel
state_data = {
    "scenario": SCENARIO,
    "fps": FPS,
    "total_trains": env.get_num_agents(),
    "total_steps": steps,
    "frames": train_state_frames,
}

with open("demo/gat_ppo_train_states.json", "w") as f:
    json.dump(state_data, f, indent=2)

print(f"Saved {len(train_state_frames)} train-state frames")
print("Saved demo/gat_ppo_train_states.json")

print(f"Learned priority decisions: {decisions}")
print(f"Changed priority steps: {changed_actions}")
print(f"Metrics: {scenario.metrics()}")
