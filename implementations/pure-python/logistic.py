from math import exp, log1p


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + exp(-z))
    t = exp(z)
    return t / (1 + t)


def loss_grad(x, y, w, b):
    z = w * x + b
    loss = max(z, 0) - y * z + log1p(exp(-abs(z)))
    dz = sigmoid(z) - y
    return loss, dz * x, dz


data = [(-2., 0), (-1., 0), (1., 1), (2., 1)]
w = b = 0.
print("Single example", loss_grad(2, 1, w, b))
for _ in range(100):
    rows = [loss_grad(x, y, w, b) for x, y in data]
    loss, dw, db = [sum(column) / len(rows) for column in zip(*rows)]
    w -= 0.1 * dw
    b -= 0.1 * db
print("Probability at x = 1.5", sigmoid(1.5 * w + b))
