
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO_PATH = "demo/sipp_simulation.mp4"
PANEL_PATH = "demo/scenario_info.png"
OUTPUT_PATH = "demo/final_demo.mp4"

FPS = 10
RESULT_SECONDS = 5
TOTAL_FRAMES = 480  # Verified from our 479-step simulation

video_reader = imageio.get_reader(VIDEO_PATH)

# Final panel containing evaluation results
panel_final = Image.open(PANEL_PATH).convert("RGB")

# Initial panel without the final results
panel_initial = panel_final.copy()
draw = ImageDraw.Draw(panel_initial)

# Hide evaluation results until the end
draw.rectangle(
    (0, 730, panel_initial.width, panel_initial.height),
    fill="#151c2b",
)

# Create the output video
writer = imageio.get_writer(
    OUTPUT_PATH,
    fps=FPS,
    codec="libx264",
    macro_block_size=16,
)

try:
    for i, frame in enumerate(video_reader):
        frame_img = Image.fromarray(frame).convert("RGB")

	# Enlarge the railway simulation for better visibility
        frame_img = frame_img.resize(
            (1200, 960),
            Image.Resampling.NEAREST,
        )

        # Reveal results during the final 5 seconds
        show_results = i >= TOTAL_FRAMES - FPS * RESULT_SECONDS

        panel = panel_final if show_results else panel_initial

        # Resize the information panel to match video height
        video_h = frame_img.height
        panel_resized = panel.resize(
            (
                int(panel.width * video_h / panel.height),
                video_h,
            ),
            Image.Resampling.LANCZOS,
        )

        # Combine simulation and information panel
        combined = Image.new(
            "RGB",
            (
                frame_img.width + panel_resized.width,
                video_h,
            ),
            "black",
        )

        combined.paste(frame_img, (0, 0))
        combined.paste(panel_resized, (frame_img.width, 0))

        writer.append_data(np.asarray(combined))

        if i % 100 == 0:
            print(f"Processed frame {i}")

finally:
    writer.close()
    video_reader.close()

print(f"Saved updated demo: {OUTPUT_PATH}")

