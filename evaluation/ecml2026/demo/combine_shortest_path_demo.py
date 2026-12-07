
import csv
import json

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flatland.envs.persistence import RailEnvPersister


# --------------------------------------------------
# Configuration
# --------------------------------------------------

VIDEO_PATH = "demo/shortest_path_simulation.mp4"
STATES_PATH = "demo/shortest_path_train_states.json"
SCORE_PATH = "dev/results/shortest_path_demo.csv"
OUTPUT_PATH = "demo/shortest_path_dynamic_demo.mp4"

SCENARIO = (
    "reinforcement_learning/curriculum/curriculum/"
    "example_curriculum/03_scene_1_ll-2_a-10.pkl"
)

SIM_WIDTH = 1200
PANEL_WIDTH = 1056
HEIGHT = 960

BG = "#151c2b"
WHITE = "#ffffff"
MUTED = "#9fb3cc"
GREEN = "#a6edc0"
BLUE = "#83c5ff"
YELLOW = "#ffd54a"
RED = "#ff9696"


# --------------------------------------------------
# Load simulation information
# --------------------------------------------------

with open(STATES_PATH) as f:
    state_data = json.load(f)

with open(SCORE_PATH, newline="") as f:
    score = float(next(csv.DictReader(f))["normalized_reward"])

FPS = state_data["fps"]
FRAMES = state_data["frames"]
TOTAL_TRAINS = state_data["total_trains"]

env, _ = RailEnvPersister.load_new(SCENARIO)

assignments = {
    str(agent.handle): (
        agent.initial_position,
        agent.target,
    )
    for agent in env.agents
}


# --------------------------------------------------
# Fonts
# --------------------------------------------------

FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD_PATH = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"

title_font = ImageFont.truetype(BOLD_PATH, 39)
heading_font = ImageFont.truetype(BOLD_PATH, 27)
body_font = ImageFont.truetype(FONT_PATH, 23)
status_font = ImageFont.truetype(BOLD_PATH, 22)
small_font = ImageFont.truetype(FONT_PATH, 19)


# --------------------------------------------------
# Train status labels
# --------------------------------------------------

STATUS_INFO = {
    "WAITING": ("Waiting", MUTED),
    "READY_TO_DEPART": ("Ready", BLUE),
    "READY": ("Ready", BLUE),
    "MOVING": ("Moving", BLUE),
    "STOPPED": ("Stopped", YELLOW),
    "MALFUNCTION": ("Malfunction", RED),
    "MALFUNCTION_OFF_MAP": ("Malfunction (off-map)", RED),
    "DONE": ("Completed", GREEN),
}


# --------------------------------------------------
# Draw information panel
# --------------------------------------------------

def make_panel(states, show_final=False):
    panel = Image.new("RGB", (PANEL_WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(panel)

    draw.text(
        (42, 36),
        "Shortest-Path Dispatching Demo",
        font=title_font,
        fill=WHITE,
    )

    draw.text(
        (42, 96),
        "ECML 2026 | Flatland-RL",
        font=small_font,
        fill=MUTED,
    )

    draw.line(
        (42, 146, 1014, 146),
        fill="#34445d",
        width=2,
    )

    draw.text(
        (42, 174),
        "Live Train Status",
        font=heading_font,
        fill=WHITE,
    )

    # Column headers
    draw.text((42, 230), "Train", font=small_font, fill=MUTED)
    draw.text((155, 230), "Start", font=small_font, fill=MUTED)
    draw.text((410, 230), "Destination", font=small_font, fill=MUTED)
    draw.text((720, 230), "Status", font=small_font, fill=MUTED)

    completed = 0

    # Draw one row per train
    for handle in range(TOTAL_TRAINS):
        key = str(handle)
        state = states[key]

        label, color = STATUS_INFO.get(
            state, (state.replace("_", " ").title(), MUTED)
        )

        if state == "DONE":
            completed += 1

        start, target = assignments[key]

        y = 275 + handle * 49

        draw.text(
            (42, y),
            str(handle),
            font=body_font,
            fill=WHITE,
        )

        draw.text(
            (155, y),
            str(start),
            font=body_font,
            fill=BLUE,
        )

        draw.text(
            (410, y),
            str(target),
            font=body_font,
            fill=GREEN,
        )

        draw.text(
            (720, y),
            label,
            font=status_font,
            fill=color,
        )

        # Completion checkmark
        if state == "DONE":
            draw.line(
                [
                    (992, y + 13),
                    (1000, y + 22),
                    (1017, y + 2),
                ],
                fill=GREEN,
                width=5,
            )

    # --------------------------------------------------
    # Live completion statistics
    # --------------------------------------------------

    draw.line(
        (42, 785, 1014, 785),
        fill="#34445d",
        width=2,
    )

    percentage = completed / TOTAL_TRAINS * 100

    draw.text(
        (42, 810),
        "Live Train Completion",
        font=heading_font,
        fill=WHITE,
    )

    draw.text(
        (42, 850),
        f"{completed}/{TOTAL_TRAINS} trains ({percentage:.0f}%)",
        font=body_font,
        fill=GREEN,
    )

    # Completion progress bar
    bar_x = 420
    bar_y = 859
    bar_width = 575
    bar_height = 16

    draw.rounded_rectangle(
        (
            bar_x,
            bar_y,
            bar_x + bar_width,
            bar_y + bar_height,
        ),
        radius=8,
        fill="#34445d",
    )

    fill_width = int(bar_width * completed / TOTAL_TRAINS)

    if fill_width > 0:
        draw.rounded_rectangle(
            (
                bar_x,
                bar_y,
                bar_x + fill_width,
                bar_y + bar_height,
            ),
            radius=8,
            fill=GREEN,
        )

    # Show reward only at the end
    if show_final:
        draw.text(
            (42, 920),
            f"Final Normalized Reward: {score:.4f}",
            font=body_font,
            fill=GREEN,
        )

    return panel


# --------------------------------------------------
# Combine simulation and status panel
# --------------------------------------------------

def combine_frame(frame, panel):
    sim = Image.fromarray(frame).convert("RGB")

    sim = sim.resize(
        (SIM_WIDTH, HEIGHT),
        Image.Resampling.NEAREST,
    )

    combined = Image.new(
        "RGB",
        (SIM_WIDTH + PANEL_WIDTH, HEIGHT),
        "black",
    )

    combined.paste(sim, (0, 0))
    combined.paste(panel, (SIM_WIDTH, 0))

    return np.asarray(combined)


# --------------------------------------------------
# Generate video
# --------------------------------------------------

reader = imageio.get_reader(VIDEO_PATH)

writer = imageio.get_writer(
    OUTPUT_PATH,
    fps=FPS,
    codec="libx264",
    macro_block_size=16,
)

last_frame = None

try:
    count = 0

    for i, frame in enumerate(reader):
        if i >= len(FRAMES):
            raise RuntimeError("Video contains more frames than state data.")

        states = FRAMES[i]
        panel = make_panel(states)

        writer.append_data(
            combine_frame(frame, panel)
        )

        last_frame = frame
        count += 1

        if i % 100 == 0:
            completed = sum(
                state == "DONE"
                for state in states.values()
            )

            print(
                f"Frame {i}: "
                f"{completed}/{TOTAL_TRAINS} completed"
            )

    if count != len(FRAMES):
        raise RuntimeError(
            f"Frame mismatch: video={count}, states={len(FRAMES)}"
        )

    # Five-second final results screen
    if last_frame is not None:
        final_panel = make_panel(
            FRAMES[-1],
            show_final=True,
        )

        final_frame = combine_frame(
            last_frame,
            final_panel,
        )

        for _ in range(FPS * 5):
            writer.append_data(final_frame)

finally:
    writer.close()
    reader.close()

print(f"Saved updated demo: {OUTPUT_PATH}")
