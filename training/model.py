from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("weights") / "square_model.npz"

# Rng is a random number generator / it gaves the weights there starting value
def new_weights(rng):

    # Connect pixels to hidden neurons

    w1 = rng.normal(0, 0.005, (1024, 64)).astype("float32")
    b1 = np.zeros(64, dtype="float32")

    # Each hidden neuron connects to the x and y outputs
    w2 = rng.normal(0, 0.08, (64, 2)).astype("float32")
    b2 = np.zeros(2, dtype="float32")


    # w = weights b = bias
    return [w1, b1, w2, b2]


def forward(images, weights):
    w1, b1, w2, b2 = weights

    # Combine the pixel value then apply ReLU
    hidden = np.maximum(0, images @ w1 + b1)


    # Use the hidden neurons to predict x and y
    guess = hidden @ w2 + b2

    return hidden,guess


def gradients(images, targets, weights):
    hidden, guess = forward(images, weights)
    error = guess - targets  # Predicted center minus actual center

    # Work backward through the output weights and ReLU.
    w2 = weights[2]
    hidden_error = (error @ w2.T) * (hidden > 0)

    grad_w1 = images.T @ hidden_error
    grad_b1 = hidden_error.sum(axis=0)
    grad_w2 = hidden.T @ error
    grad_b2 = error.sum(axis=0)

    return [grad_w1, grad_b1, grad_w2, grad_b2]


