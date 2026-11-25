from flatland.envs.persistence import RailEnvPersister
from flatland.utils.rendertools import RenderTool
from PIL import Image
import numpy as np

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

# Load the existing 10-train scenario
env, _ = RailEnvPersister.load_new(SCENARIO)

# Initialize the renderer
renderer = RenderTool(env, gl="PILSVG")

# Render the initial railway environment
renderer.render_env(
    show=False,
    show_observations=False
)

# Extract the rendered image
frame = renderer.get_image()

if frame is None:
    raise RuntimeError("Flatland renderer did not produce an image.")

# Save it as a PNG
Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(
    "demo/initial_scenario.png"
)

print("Saved demo/initial_scenario.png")
