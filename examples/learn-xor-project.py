"""Fit an XOR alarm with a hidden tanh layer. Python 3.10+ and NumPy."""
import numpy as np


# Columns are examples. Every input combination appears once.
X = np.array([[0., 1., 0., 1.], [0., 0., 1., 1.]])
Y = np.array([[0., 1., 1., 0.]])


def initialize(seed=17, width=4):
    rng = np.random.default_rng(seed)
    return [rng.normal(0., 0.7, (width, 2)), np.zeros((width, 1)),
            rng.normal(0., 0.7, (1, width)), np.zeros((1, 1))]


def forward_backward(params, x=X, y=Y):
    w1, b1, w2, b2 = params
    h = np.tanh(w1 @ x + b1)
    logits = w2 @ h + b2
    # The two logaddexp calls are stable forms of softplus and log sigmoid.
    loss = np.mean(np.logaddexp(0., logits) - y * logits)
    p = np.exp(-np.logaddexp(0., -logits))

    # One division accounts for the mean over the four examples.
    dz = (p - y) / y.size
    dw2 = dz @ h.T
    db2 = dz.sum(axis=1, keepdims=True)
    da = (w2.T @ dz) * (1 - h * h)
    dw1 = da @ x.T
    db1 = da.sum(axis=1, keepdims=True)
    return loss, p, [dw1, db1, dw2, db2]


def run(steps=1000, rate=0.5):
    params = initialize()
    for step in range(steps):
        loss, p, grads = forward_backward(params)
        if step % 200 == 0:
            print("Step", step, "loss", loss)
        for parameter, gradient in zip(params, grads):
            parameter -= rate * gradient
    loss, p, _ = forward_backward(params)
    print("Probabilities", p)
    print("Training accuracy", np.mean((p >= 0.5) == Y))
    return params, loss, p


if __name__ == "__main__":
    run()
