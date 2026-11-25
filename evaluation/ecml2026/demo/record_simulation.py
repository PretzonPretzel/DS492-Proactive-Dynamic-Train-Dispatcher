
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from flatland.envs.persistence import RailEnvPersister
from flatland.envs.rewards import ECML2026Rewards
from flatland.utils.rendertools import RenderTool

from submission.my_policy import MyPolicy
from submission.my_observation_builder import MyObservationBuilder

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

OUTPUT = Path("demo/sipp_simulation.mp4")
FPS = 10

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Use the same policy, observation builder, and reward
# configuration as the ECML 2026 evaluation.
obs_builder = MyObservationBuilder()

env, _ = RailEnvPersister.load_new(
    SCENARIO,
    obs_builder=obs_builder,
    rewards=ECML2026Rewards(),
)

policy = MyPolicy()
renderer = RenderTool(env, gl="PILSVG")

observations = env._get_observations()
max_steps = env._max_episode_steps

writer = imageio.get_writer(
    str(OUTPUT),
    fps=FPS,
    codec="libx264",
    macro_block_size=16,
)

def record_frame():
    renderer.render_env(
        show=False,
        show_observations=False,
    )

    frame = np.asarray(renderer.get_image(), dtype=np.uint8)
    writer.append_data(frame)

steps = 0

try:
    # Record the initial environment.
    record_frame()

    for step in range(max_steps):
        actions = policy.act_many(
            env.get_agent_handles(),
            observations=list(observations.values()),
        )

        observations, rewards, dones, infos = env.step(actions)
        steps += 1

        record_frame()

        if steps % 25 == 0:
            print(f"Recorded {steps} simulation steps")

        if dones["__all__"]:
            print("All agents finished or episode terminated.")
            break

finally:
    writer.close()

print(f"Simulation steps: {steps}")
print(f"Video saved to: {OUTPUT}")

