
from pathlib import Path
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flatland.envs.step_utils.states import TrainState
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rewards import ECML2026Rewards
from flatland.utils.rendertools import RenderTool

from demo.shortest_path_policy import ShortestPathPolicy
from submission.my_observation_builder import MyObservationBuilder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

OUTPUT = Path("demo/shortest_path_simulation.mp4")
EVENTS_OUTPUT = Path(
    "demo/shortest_path_completion_events.json"
)
STATES_OUTPUT = Path(
    "demo/shortest_path_train_states.json"
)

FPS = 10

# Train marker appearance
MARKER_RADIUS = 9
MARKER_COLOR = "#FFD54A"
MARKER_OUTLINE = "#000000"
MARKER_TEXT_COLOR = "#000000"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Initialize Flatland and Shortest-Path Controller
# --------------------------------------------------

obs_builder = MyObservationBuilder()

env, _ = RailEnvPersister.load_new(
    SCENARIO,
    obs_builder=obs_builder,
    rewards=ECML2026Rewards(),
)

# Use independent shortest-path routing instead of SIPP
policy = ShortestPathPolicy()

renderer = RenderTool(env, gl="PILSVG")

observations = env._get_observations()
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

    # Convert railway grid coordinates to image pixels
    border_x = 2
    border_y = 2

    cell_width = (frame.width - 2 * border_x) / env.width
    cell_height = (frame.height - 2 * border_y) / env.height

    # Draw a marker for each active train
    for agent in env.agents:

        # Skip trains not currently on the railway
        if agent.position is None:
            continue

        # Completed trains disappear from the map
        if agent.state == TrainState.DONE:
            continue

        row, col = agent.position

        # Convert Flatland coordinates to image pixels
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

    # Add annotated frame to recording
    writer.append_data(np.asarray(frame, dtype=np.uint8))

    # Record each train's Flatland state
    train_state_frames.append({
        str(agent.handle): agent.state.name
        for agent in env.agents
    })


# --------------------------------------------------
# Execute shortest-path simulation
# --------------------------------------------------

steps = 0
completion_events = []
completed_trains = set()

try:
    # Capture initial railway environment
    record_frame()

    for step in range(max_steps):

        # Independent shortest-path decisions
        actions = policy.act_many(
            env.get_agent_handles(),
            observations=list(observations.values()),
        )

        observations, rewards, dones, infos = env.step(actions)
        steps += 1

        # Detect completed trains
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

        # Capture current railway state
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


# --------------------------------------------------
# Save completion events
# --------------------------------------------------

completion_data = {
    "scenario": SCENARIO,
    "controller": "ShortestPathPolicy",
    "total_trains": env.get_num_agents(),
    "total_steps": steps,
    "fps": FPS,
    "events": completion_events,
}

with open(EVENTS_OUTPUT, "w") as f:
    json.dump(completion_data, f, indent=4)


# --------------------------------------------------
# Save train states for dynamic information panel
# --------------------------------------------------

state_data = {
    "scenario": SCENARIO,
    "controller": "ShortestPathPolicy",
    "fps": FPS,
    "total_trains": env.get_num_agents(),
    "total_steps": steps,
    "frames": train_state_frames,
}

with open(STATES_OUTPUT, "w") as f:
    json.dump(state_data, f, indent=2)


# --------------------------------------------------
# Final summary
# --------------------------------------------------

completion_percentage = (
    len(completed_trains) / env.get_num_agents() * 100
)

print("-" * 50)
print("Controller: ShortestPathPolicy")
print(f"Simulation steps: {steps}")
print(
    f"Completed trains: "
    f"{len(completed_trains)}/{env.get_num_agents()}"
)
print(f"Completion rate: {completion_percentage:.1f}%")
print(f"Recorded frames: {len(train_state_frames)}")
print(f"Video saved to: {OUTPUT}")
print(f"Events saved to: {EVENTS_OUTPUT}")
print(f"States saved to: {STATES_OUTPUT}")
