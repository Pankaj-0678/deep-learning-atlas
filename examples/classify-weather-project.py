"""Classify gusty days using two normalized measurements. Standard Python 3.10+."""
from math import exp, log1p
from random import Random


def examples(n=200):
    # Original toy generator, not a forecasting system. Each observation
    # has two measurements in [-1, 1] and one sampled binary outcome.
    rng = Random(8)
    rows = []
    for _ in range(n):
        wind = rng.uniform(-1., 1.)
        pressure = rng.uniform(-1., 1.)
        chance = sigmoid(3 * wind - 2 * pressure - 0.8)
        rows.append((wind, pressure, int(rng.random() < chance)))
    return rows


def sigmoid(z):
    t = exp(-abs(z))
    return 1 / (1 + t) if z >= 0 else t / (1 + t)


def score(weights, wind, pressure):
    return weights[0] * wind + weights[1] * pressure + weights[2]


def objective(rows, weights):
    total = 0.
    grad = [0., 0., 0.]
    for wind, pressure, y in rows:
        z = score(weights, wind, pressure)
        total += max(z, 0.) - y * z + log1p(exp(-abs(z)))
        dz = sigmoid(z) - y
        for i, value in enumerate([wind, pressure, 1.]):
            grad[i] += dz * value
    return total / len(rows), [g / len(rows) for g in grad]


def evaluate(rows, weights, threshold):
    false_alarms = missed = 0
    for wind, pressure, y in rows:
        prediction = sigmoid(score(weights, wind, pressure)) >= threshold
        false_alarms += prediction and y == 0
        missed += not prediction and y == 1
    accuracy = 1 - (false_alarms + missed) / len(rows)
    # A missed gust costs twice a false alarm in this fictional task.
    return false_alarms + 2 * missed, accuracy, false_alarms, missed


def run():
    rows = examples()
    train, valid, test = rows[:140], rows[140:170], rows[170:]
    weights = [0., 0., 0.]
    for step in range(300):
        loss, grad = objective(train, weights)
        weights = [w - 0.3 * g for w, g in zip(weights, grad)]
        if step % 50 == 0:
            print("Step", step, "training log loss", loss)

    choices = [(evaluate(valid, weights, t)[0], t) for t in [0.25, 0.35, 0.5, 0.65]]
    print("Validation cost and threshold", choices)
    _, threshold = min(choices)
    result = evaluate(test, weights, threshold)
    print("Weights and bias", weights, "selected threshold", threshold)
    print("Test cost, accuracy, false alarms, missed gusts", result)
    return weights, threshold, result


if __name__ == "__main__":
    run()
