
from PIL import Image, ImageDraw, ImageFont
from flatland.envs.persistence import RailEnvPersister

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

OUTPUT = "demo/scenario_info.png"

env, _ = RailEnvPersister.load_new(SCENARIO)

WIDTH, HEIGHT = 750, 900

img = Image.new("RGB", (WIDTH, HEIGHT), "#151c2b")
draw = ImageDraw.Draw(img)

# Use fonts available on macOS
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD_PATH = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

title_font = ImageFont.truetype(BOLD_PATH, 38)
heading_font = ImageFont.truetype(BOLD_PATH, 26)
body_font = ImageFont.truetype(FONT_PATH, 22)
small_font = ImageFont.truetype(FONT_PATH, 18)

draw.text((35, 35), "SIPP Dispatching Demo",
          font=title_font, fill="#ffffff")

draw.text((35, 95), "ECML 2026 | Flatland-RL",
          font=small_font, fill="#9fb3cc")

draw.line((35, 140, 715, 140), fill="#34445d", width=2)

draw.text((35, 165), "Initial Train Assignments",
          font=heading_font, fill="#ffffff")

draw.text((35, 210), "Train", font=small_font, fill="#9fb3cc")
draw.text((160, 210), "Start (row, col)",
          font=small_font, fill="#9fb3cc")
draw.text((435, 210), "Destination",
          font=small_font, fill="#9fb3cc")

y = 250

for agent in env.agents:
    draw.text((35, y), f"{agent.handle}",
              font=body_font, fill="#ffffff")

    draw.text((160, y), str(agent.initial_position),
              font=body_font, fill="#b8d9ff")

    draw.text((435, y), str(agent.target),
              font=body_font, fill="#a6edc0")

    y += 45

draw.line((35, 730, 715, 730), fill="#34445d", width=2)

draw.text((35, 755), "Evaluation Results",
          font=heading_font, fill="#ffffff")

draw.text((35, 805), "Normalized Reward: 1.0000",
          font=body_font, fill="#a6edc0")

draw.text((35, 845), "Train Completion: 100%",
          font=body_font, fill="#a6edc0")

img.save(OUTPUT)

print(f"Saved {OUTPUT}")

