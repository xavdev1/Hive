import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

IMAGES_PER_RUN = 784
TRAINING_SEED = 42
DATA_DIR = Path(__file__).with_name("data")
INDEX_PATH = DATA_DIR / "index.csv"


def generate_data():
    DATA_DIR.mkdir(exist_ok=True)

    # Read the existing index before appending new rows
    with INDEX_PATH.open("a+", newline="", encoding="utf-8") as index_file:
        index_file.seek(0)
        rows = csv.DictReader(index_file)
        last_indexed_id = max((int(row["id"]) for row in rows), default=0)

        last_image_id = 0
        for image_path in DATA_DIR.glob("square_*.png"):
            image_id = image_path.stem.removeprefix("square_")
            if image_id.isdecimal():
                last_image_id = max(last_image_id, int(image_id))

        last_id = max(last_indexed_id, last_image_id)

        writer = csv.writer(index_file)
        if index_file.tell() == 0:
            writer.writerow(["id", "filename", "x", "y"])

        for image_id in range(last_id + 1, last_id + 1 + IMAGES_PER_RUN):
            x = random.randint(2, 29)
            y = random.randint(2, 29)

            image = np.zeros((32, 32), dtype=np.uint8)
            image[y - 2:y + 3, x - 2:x + 3] = 255

            filename = f"square_{image_id:04d}.png"
            with (DATA_DIR / filename).open("xb") as output:
                Image.fromarray(image).save(output, format="PNG")

            writer.writerow([image_id, filename, x, y])
            print(f"{filename} -> center ({x}, {y})")


def split_image_ids(image_count, rng):
    # use 80 percent to train and 10 percent each for validation and testing
    ids = rng.permutation(image_count)
    return np.split(ids, [image_count * 8 // 10, image_count * 9 // 10])


def load_data():
    # Keep the most recent image for each distinct square center
    unique = {}
    with INDEX_PATH.open(newline="", encoding="utf-8") as index_file:
        for row in csv.DictReader(index_file):
            center = (int(row["x"]), int(row["y"]))
            unique[center] = row["filename"]

    images = []
    centers = []
    for center, filename in unique.items():
        with Image.open(DATA_DIR / filename) as picture:
            images.append(np.asarray(picture.convert("L")).flatten())
        centers.append(center)

    # Scale pixel values and coordinates to 0-1
    images = np.asarray(images, dtype="float32") / 255
    centers = np.asarray(centers, dtype="float32") / 31
    return images, centers


if __name__ == "__main__":
    generate_data()
