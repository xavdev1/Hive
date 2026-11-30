import csv
import random
from pathlib import Path
import numpy as np
from PIL import Image

IMAGES_PER_RUN = 784

# Keep the images and their labels together in training/data
data_dir = Path(__file__).parent / "data"
data_dir.mkdir(exist_ok=True)
index_path = data_dir / "index.csv"

# "a+" lets us read the existing index and add new rows at the end
with index_path.open("a+", newline="", encoding="utf-8") as index_file:
    index_file.seek(0)
    rows = csv.DictReader(index_file)
    last_id = max((int(row["id"]) for row in rows), default=0)

    writer = csv.writer(index_file)
    if index_file.tell() == 0:
        writer.writerow(["id", "filename", "x", "y"])

    for image_id in range(last_id + 1, last_id + 1 + IMAGES_PER_RUN):
        x = random.randint(2, 29)
        y = random.randint(2, 29)

        image = np.zeros((32, 32), dtype=np.uint8)
        image[y - 2:y + 3, x - 2:x + 3] = 255

        # :04d displays ID 1 as 0001, so filenames sort in order
        filename = f"square_{image_id:04d}.png"
        with (data_dir / filename).open("xb") as output:
            Image.fromarray(image).save(output, format="PNG")

        writer.writerow([image_id, filename, x, y])
        print(f"{filename} → center ({x}, {y})")