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


def evaluate(params, xs=inputs, ys=targets):
    loss, cache = forward(params, xs, ys)
    Wxh, Whh, bh, Why, by = params
    dWxh, dWhh, dbh, dWhy, dby = grads = list(map(np.zeros_like, params))
    dh_next = np.zeros_like(bh)
    for x, previous, a, h, scores, probabilities, target in reversed(cache):
        dy = probabilities.copy()
        dy[target] -= 1
        dWhy += dy @ h.T
        dby += dy
        # Add the gradient arriving through tomorrow's recurrent edge.
        dh = Why.T @ dy + dh_next
        da = (1 - h ** 2) * dh
        dWxh += da @ x.T
        dWhh += da @ previous.T
        dbh += da
        dh_next = Whh.T @ da
    predictions = [row[5].argmax() for row in cache]
    return loss, grads, predictions


if __name__ == "__main__":
    params = initial
    for step in range(20):
        loss, grads, prediction = evaluate(params)
        if step == 0:
            print("Initial objective", loss, "gradients", grads)
        params = [w - 0.01 * g for w, g in zip(params, grads)]
    loss, _, prediction = evaluate(params)
    print("Final objective on same data", loss, "output", prediction)
