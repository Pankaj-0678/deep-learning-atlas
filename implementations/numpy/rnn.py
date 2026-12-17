"""NumPy. Predict the next weather symbol from each observed prefix."""
import numpy as np

# Each token becomes a (1, 1) column. The target is a class index.
inputs = np.array([1., -1., 1.]).reshape(3, 1, 1)
targets = [1, 0, 1]
initial = [np.array(m, float) for m in (
    [[.5]], [[.8]], [[0]], [[1], [-1]], [[0], [0]]
)]


def forward(params, xs=inputs, ys=targets):
    Wxh, Whh, bh, Why, by = params
    previous = np.zeros_like(bh)
    cache = []
    loss = 0.
    for x, target in zip(xs, ys, strict=True):
        a = Wxh @ x + Whh @ previous + bh
        h = np.tanh(a)
        scores = Why @ h + by
        # Subtract one constant before exponentiating to prevent overflow.
        shifted = scores - scores.max()
        mass = np.exp(shifted)
        probabilities = mass / mass.sum()
        loss += np.log(mass.sum()) - shifted[target, 0]
        cache.append((x, previous, a, h, scores, probabilities, target))
        previous = h
    return loss, cache


if __name__ == "__main__":
    total, trace = forward(initial)
    for x, prev, a, h, scores, p, target in trace:
        print("x, prev, a, h", x, prev, a, h)
        print("Scores, probabilities, target", scores, p, target)
    print("Summed loss", total)
