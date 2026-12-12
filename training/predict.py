import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from training.model import MODEL_PATH, forward
from training.square_data import TRAINING_SEED, load_data, split_image_ids

PREVIEW_PATH = Path(__file__).with_name("prediction_preview.png")

# AI helped me build this preview

def draw_preview(pixels, actual, predicted, sample, distance):
    # enlarge the image so the marks are easy to see
    scale = 10
    grayscale = np.rint(pixels.reshape(32, 32) * 255).astype("uint8")
    square = Image.fromarray(grayscale).convert("RGB")
    square = square.resize((32 * scale, 32 * scale), Image.Resampling.NEAREST)
    overlay = ImageDraw.Draw(square)
    green, red = "#00824B", "#D52252"

    # put the ring and cross in the middle of their pixels
    x, y = (actual + 0.5) * scale
    overlay.ellipse((x - 10, y - 10, x + 10, y + 10), outline=green, width=3)
    x, y = (predicted + 0.5) * scale
    overlay.line((x - 6, y, x + 6, y), fill=red, width=3)
    overlay.line((x, y - 6, x, y + 6), fill=red, width=3)

    preview = Image.new("RGB", (650, 420), "#F5F7FA")
    preview.paste(square, (24, 76))
    labels = ImageDraw.Draw(preview)
    heading = ImageFont.load_default(size=26)
    body = ImageFont.load_default(size=18)
    ink = "#182335"
    labels.text((24, 20), f"Held-out image {sample}", font=heading, fill=ink)
    labels.text((370, 110), "True center (green ring)", font=body, fill=green)
    labels.text((370, 138), f"({actual[0]:.0f}, {actual[1]:.0f})", font=heading, fill=ink)
    labels.text((370, 204), "Predicted center (red cross)", font=body, fill=red)
    labels.text((370, 232), f"({predicted[0]:.2f}, {predicted[1]:.2f})", font=heading, fill=ink)
    labels.text((370, 316), f"{distance:.2f} pixels away", font=body, fill=ink)
    preview.save(PREVIEW_PATH)


def main():
    parser = argparse.ArgumentParser(description="Preview a prediction from the saved square model")
    parser.add_argument("--sample", type=int, default=1, help="held-out image number, starting at 1")
    args = parser.parse_args()

    images, centers = load_data()
    rng = np.random.default_rng(TRAINING_SEED)
    _, _, test_ids = split_image_ids(len(images), rng)
    if not 1 <= args.sample <= len(test_ids):
        parser.error(f"Choose a sample from 1 to {len(test_ids)}")

    # load the trained weights and make one prediction
    with np.load(MODEL_PATH, allow_pickle=False) as saved:
        weights = [saved[key] for key in ("w1", "b1", "w2", "b2")]
    image_id = test_ids[args.sample - 1]
    _, guess = forward(images[[image_id]], weights)
    actual = np.rint(centers[image_id] * 31)
    predicted = guess[0] * 31
    distance = np.linalg.norm(predicted - actual)

    draw_preview(images[image_id], actual, predicted, args.sample, distance)
    print(f"Distance from the center: {distance:.2f} pixels")
    print(f"Saved preview to {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
