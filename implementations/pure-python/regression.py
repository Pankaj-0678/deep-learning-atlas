def loss_grad(data, w, b):
    loss = dw = db = 0.0
    for x, y in data:
        e = w * x + b - y
        loss += e * e
        dw += 2 * e * x
        db += 2 * e
    n = len(data)
    return loss / n, dw / n, db / n


def fit(data, steps=500, rate=0.1):
    w, b = 1.0, 0.0
    for _ in range(steps):
        loss, dw, db = loss_grad(data, w, b)
        w -= rate * dw
        b -= rate * db
    return w, b


data = [(1, 3), (2, 5)]
print("First loss and gradients", loss_grad(data, 1., 0.))
w, b = fit(data)
print("Slope and intercept", w, b)
print("At 3 km", 3 * w + b)
