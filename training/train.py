import argparse
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from protocol import read_arrays, read_message, send_arrays
from training.model import forward, gradients, new_weights
from training.square_data import load_data

EPOCHS = 500

parser = argparse.ArgumentParser()
parser.add_argument("--workers", type=int, default=0, help="TCP workers to wait for (0 uses two local threads)")
args = parser.parse_args()
if args.workers < 0:
    parser.error("--workers must be zero or greater")

images, centers = load_data()
rng = np.random.default_rng(42)

# Shuffle once 392 images to learn from | 49 to check progress | 49 for the final test
ids = rng.permutation(len(images))
train_end = len(ids) * 8 // 10
val_end = len(ids) * 9 // 10
train_ids, val_ids, test_ids = np.split(ids, [train_end, val_end])
weights = new_weights(rng)


def error_in_pixels(ids):
    _, guesses = forward(images[ids], weights)
    return np.linalg.norm((guesses - centers[ids]) * 31, axis=1).mean()

def request_gradients(stream, images, targets, weights):
    # send this worker its part of the batch
    send_arrays(stream, "train", [images, targets, *weights])

    # each weight or bias array gets a gradient back
    reply = read_message(stream)
    if reply.get("type") != "gradients" or reply.get("count") != len(weights):
        raise ValueError("Unexpected gradient reply from worker")

    return read_arrays(stream, reply["count"])

def train_batch(pool, batch, streams):
    # give each worker different images and the same weights
    count = len(streams) or 2
    chunks = np.array_split(batch, min(count, len(batch)))
    jobs = []
    for index, ids in enumerate(chunks):
        inputs = (images[ids], centers[ids], weights)
        if streams:
            job = pool.submit(request_gradients, streams[index], *inputs)
        else:
            job = pool.submit(gradients, *inputs)
        jobs.append(job)

    # wait for every reply then average over the images
    replies = [job.result() for job in jobs]
    for i, weight in enumerate(weights):
        total = sum(reply[i] for reply in replies)
        weight -= 0.2 * total / len(batch)


print(f"Before training: {error_in_pixels(val_ids):.2f} validation pixels")

with ExitStack() as stack:
    streams = []
    if args.workers:
        # connect once and reuse the workers for every batch
        with socket.create_server(("0.0.0.0", 5050)) as server:
            for i in range(args.workers):
                print(f"Waiting for worker {i + 1}...")
                connection, address = server.accept()
                stack.enter_context(connection)
                streams.append(stack.enter_context(connection.makefile("rwb")))
                print(f"Connected to {address[0]}")

    pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(streams) or 2))

    # start timing after the workers connect
    started_at = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train_ids)

        # Train on up to 64 images at a time
        for start in range(0, len(order), 64):
            train_batch(pool, order[start:start + 64], streams)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: {error_in_pixels(val_ids):.2f} validation pixels")

    training_seconds = perf_counter() - started_at

print(f"Training time for {EPOCHS} epochs: {training_seconds:.3f} seconds")
print(f"Final test error: {error_in_pixels(test_ids):.2f} pixels")


# Save the weights and biases that the network learned
model_path = Path(__file__).with_name("weights") / "square_model.npz"
model_path.parent.mkdir(exist_ok=True)
w1, b1, w2, b2 = weights
np.savez(model_path, w1=w1, b1=b1, w2=w2, b2=b2)
print(f"Saved model to {model_path}")
