from random import Random


def dropout(x, q, rng, training=True):
    if not 0 < q <= 1:
        raise ValueError("Choose a keep probability in (0, 1]")
    scale = [1.] * len(x)
    if training:
        scale = [float(rng.random() < q) / q for _ in x]
    return [a * b for a, b in zip(x, scale)], scale


def backward(upstream, scale):
    return [g * s for g, s in zip(upstream, scale, strict=True)]


x = [2., -4., 6.]
rng = Random(3)
y, factors = dropout(x, 0.5, rng)
print("Training", y)
print("Gradient", backward([3., 1., -2.], factors))
print("Evaluation", dropout(x, 0.5, rng, training=False)[0])
