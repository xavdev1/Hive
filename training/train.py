import argparse
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from statistics import median
from time import perf_counter
from ipaddress import ip_address

import numpy as np

from protocol import read_arrays, read_message, send_arrays
from training.model import MODEL_PATH, forward, gradients, new_weights
from training.square_data import TRAINING_SEED, load_data, split_image_ids

EPOCHS = 500
BATCH_SIZE = 64

parser = argparse.ArgumentParser()

parser.add_argument("--workers", type=int, default=0, help="TCP workers to wait for (0 uses two local threads)")
parser.add_argument("--resume", action="store_true", help="start from the saved weights")
parser.add_argument("--compress", action="store_true", help="Compress messages for remote workers")
parser.add_argument("--balance", action="store_true", help="measure worker splits before training")

args = parser.parse_args()

if args.workers < 0:
    parser.error("--workers must be zero or greater")

if args.balance and args.workers != 2:
    parser.error("--balance requires two TCP workers")

images, centers = load_data()
rng = np.random.default_rng(TRAINING_SEED)

# Shuffle once 392 images to learn from | 49 to check progress | 49 for the final test
train_ids, val_ids, test_ids = split_image_ids(len(images), rng)

if args.resume:
    if not MODEL_PATH.is_file():
        parser.error("Run training once before using --resume")

    # load the weights from the last run
    with np.load(MODEL_PATH, allow_pickle=False) as saved:
        weights = [saved[key] for key in ("w1", "b1", "w2", "b2")]
else:
    weights = new_weights(rng)


def error_in_pixels(ids):
    _, guesses = forward(images[ids], weights)
    return np.linalg.norm((guesses - centers[ids]) * 31, axis=1).mean()

def request_gradients(stream, images, targets, weights, *, compress=False):
    # send this worker its part of the batch
    send_arrays(stream, "train", [images, targets, *weights], compress=compress)

    # each weight or bias array gets a gradient back
    reply = read_message(stream)
    if reply.get("type") != "gradients" or reply.get("count") != len(weights):
        raise ValueError("Unexpected gradient reply from worker")

    return read_arrays(stream, reply["count"], compressed_size=reply.get("compressed_size"))

def collect_gradients(pool, batch, streams, first_share=None):
    if first_share is None:
        count = len(streams) or 2
        chunks = np.array_split(batch, min(count, len(batch)))
    else:
        cut = round(len(batch) * first_share)
        chunks = (batch[:cut], batch[cut:])

    jobs = []
    for index, ids in enumerate(chunks):
        # skip a worker that got zero images
        if len(ids) == 0:
            continue

        inputs = (images[ids], centers[ids], weights)
        if streams:
            stream, compress = streams[index]
            job = pool.submit(request_gradients, stream, *inputs, compress=compress)
        else:
            job = pool.submit(gradients, *inputs)
        jobs.append(job)

    # wait for every reply before the weights can change
    return [job.result() for job in jobs]


def choose_split(pool, batch, streams):
    shares = (0, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 7 / 8, 1)
    timings = {share: [] for share in shares}

    # warm up both workers before timing them
    collect_gradients(pool, batch, streams, first_share=0.5)

    # repeat each split with the same images and weights
    for _ in range(5):
        for share in shares:
            started = perf_counter()
            collect_gradients(pool, batch, streams, first_share=share)
            timings[share].append(perf_counter() - started)

    typical = {share: median(times) for share, times in timings.items()}
    for share, seconds in typical.items():
        first_count = round(len(batch) * share)
        print(f"{first_count}/{len(batch) - first_count} images: {seconds * 1000:.2f} ms")

    # show the solo timings for comparison and choose a split that uses both
    return min(shares[1:-1], key=typical.get)


def train_batch(pool, batch, streams, first_share=None):
    replies = collect_gradients(pool, batch, streams, first_share)

    # give each image equal weight even when the chunks are different sizes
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
                print(f"Waiting for worker {i + 1}")
                connection, address = server.accept()
                stack.enter_context(connection)
                stream = stack.enter_context(connection.makefile("rwb"))

                # only compress messages going to another device
                compress = args.compress and not ip_address(address[0]).is_loopback
                streams.append((stream, compress))

                mode = " (compression on)" if compress else ""
                print(f"Connected to {address[0]}{mode}")

    pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(streams) or 2))

    # start timing after the workers connect
    started_at = perf_counter()
    first_share = None
    if args.balance:
        first_share = choose_split(pool, train_ids[:BATCH_SIZE], streams)
        print(f"Using {first_share:.1%} of each batch on the first worker")

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train_ids)

        # Train on up to 64 images at a time
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            train_batch(pool, batch, streams, first_share)

        if epoch % 10 == 0:
            print(f"Epoch {epoch}: {error_in_pixels(val_ids):.2f} validation pixels")

    training_seconds = perf_counter() - started_at

print(f"Training time for {EPOCHS} epochs: {training_seconds:.3f} seconds")
print(f"Final test error: {error_in_pixels(test_ids):.2f} pixels")


# Save the weights and biases that the network learned
output_path = MODEL_PATH
if args.balance:
    output_path = MODEL_PATH.with_name("square_model_balanced.npz")

output_path.parent.mkdir(exist_ok=True)
w1, b1, w2, b2 = weights
np.savez(output_path, w1=w1, b1=b1, w2=w2, b2=b2)
print(f"Saved model to {output_path}")
