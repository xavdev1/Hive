
<p align="center">
  <img src=".github/img/hive-logo.svg" alt="Hive logo" width="112">
</p>

<h1 align="center">Hive</h1>

<p align="center">
  <strong>One model. Many machines.</strong>
  <br>
  Training neural networks across multiple computers.
</p>

<p align="center">
  <a href="#how-it-works">Architecture</a> -
  <a href="#getting-started">Getting started</a> -
  <a href="#benchmarks">Benchmarks</a>
</p>

---

## About

Hive is a project I built to see how multiple computers could work together to train the same neural network. It's built using Python, NumPy and TCP sockets.

The model currently predicts the centre of a white square in a 32 x 32 image. I started with a simple model because I wanted to focus more on how the computers communicate, share work and train together.

I've tested Hive using my Windows PC and Chromebook, trying different workload splits and compression to see what actually improves training times.

## How it works

```mermaid
flowchart TD
    T["Trainer<br/>Model weights & batch"]
    T -->|"Weights + batch split"| A["Worker 01<br/>Compute gradients"]
    T -->|"Weights + batch split"| B["Worker 02<br/>Compute gradients"]
    A -->|"Gradient sums"| G["Combine gradients"]
    B -->|"Gradient sums"| G
    G -->|"Divide by total image count"| U["Update model weights"]
    U -->|"Next batch"| T
```

The trainer splits each batch between the workers and sends them the same model weights. Each worker calculates gradients for its own images and sends them back to the trainer.

The trainer adds the gradients together and divides them by the total number of images before updating the model weights.

Hive can train using local threads or across multiple computers over TCP. It can also test different workload splits at startup and compress data sent to remote workers.

## Getting started

These commands were tested with Python 3.12. Run them from the project folder.

### Install dependencies

```bash
python -m pip install numpy
python -m pip install pillow
```

### Local training

Generate the dataset:

```bash
python -m training.square_data
```

Train the model:

```bash
python -m training.train
```

Test the model:

```bash
python -m training.predict
```

You only need to generate the dataset once on a fresh checkout. The images and labels are saved in `training/data/`.

The dataset keeps one image per square centre and uses an approximate 80/10/10 split for training, validation and testing. Local training uses two threads by default.

Open `training/prediction_preview.png` to see the result. Make sure you're using the same dataset for training and prediction.

- **Green ring** - actual centre
- **Red cross** - predicted centre

To view a different test image:

```bash
python -m training.predict --sample 12
```

### Distributed training

Generate the dataset on the trainer first, copy Hive onto both computers and install NumPy on each worker.

Both computers need to be connected to the same local network, and TCP port `5050` needs to be reachable on the trainer.

Set `CONTROLLER_IP` in [`worker/main.py`](worker/main.py) to the trainer's local IP address. If the worker is running on the same computer as the trainer, use `127.0.0.1`

Start the trainer first, then start the workers.

**Trainer**

```bash
python -m training.train --workers 2 --balance
```

**Worker - run on each computer**

```bash
python -m worker.main
```

If you're using Linux you may need to use `python3` instead of `python`.

| Option | What it does |
| :--- | :--- |
| `--workers 2` | Waits for two TCP workers to connect. |
| `--balance` | Tests different batch splits at startup and picks the fastest one that uses both workers. |
| `--compress` | Enables lossless compression for remote workers. Disabled by default. |
| `--resume` | Starts training using the saved weights in `training/weights/square_model.npz`. |

Regular training saves the model to `training/weights/square_model.npz`, which is also used by the prediction command.

Balanced training saves separately to `training/weights/square_model_balanced.npz`.

### How balancing works

With two workers, a full batch normally splits 32/32. With `--balance`, Hive times several splits at startup, including 32/32, 8/56 and 56/8. It tries each split five times using the same images and weights. The timer includes sending the work and receiving the last reply. Hive uses the median time to pick the fastest split that gives work to both workers.

For example, `8/56` gives 8 images to the first worker that connected and 56 to the second. Hive keeps that proportion for the run. Calibration leaves the weights alone, and during training the trainer waits for all assigned workers before updating them.

## Benchmarks

I tested Hive using my Windows PC and Chromebook to see how different setups affected training times.

Each run completed **500 epochs** with an average test error of **0.35 pixels**, rounded to two decimal places.

The dataset contained 392 training images, 49 validation images and 49 test images.

The timings include startup calibration and validation during training, but not the time spent connecting workers, running the final test or saving the model.

| Rank | Configuration | Training time |
| ---: | :--- | ---: |
| 01 | PC only - uncompressed | **9.597 s** |
| 02 | PC only - compression requested (unverified) | 9.651 s |
| 03 | PC + Chromebook - balanced, uncompressed | **73.783 s** |
| 04 | PC + Chromebook - even, compressed | 111.713 s |
| 05 | Chromebook only - uncompressed | 116.406 s |
| 06 | PC + Chromebook - balanced, compressed | 124.585 s |
| 07 | Chromebook only - compressed | 139.582 s |
| 08 | PC + Chromebook - even, uncompressed | 143.216 s |

The compression option skips localhost connections. Although compression was requested in the 9.651 s run, I haven't verified whether it was actually used.

### What I found

Without compression, balancing the workload between the two computers reduced training time from 143.216 seconds to 73.783 seconds. That's a **48.5% reduction in training time** compared to splitting the work evenly.

The PC on its own was still the fastest. For a model this small, the time spent sending data between computers and waiting for workers seems to outweigh the time saved by splitting the work.

Compression didn't always improve performance either.

These results are from individual runs rather than averages across multiple runs. I'd like to test Hive with larger models and datasets to see when distributed training actually becomes faster than using one computer.

## Distributed sums

Hive also includes a smaller demo that splits a list of numbers between workers and combines their results.

Start the controller:

```bash
python -m controller.main --workers 2
```

Start two workers:

```bash
python -m worker.main
```

Enter some numbers into the controller:

```text
1 2 3 4
```

Press Enter on an empty line to finish.

Both the sum controller and the training controller use TCP port `5050`, so they need to be run separately.
