"""NumPy. LSTM with packed forget, input, candidate and output rows."""
import numpy as np

# Shape (gates, hidden width, hidden width + input width).
weights = np.array([[.1, .4], [.2, -.3], [-.2, .5], [.3, .1]])[:, None, :]
initial = [weights, np.zeros_like(weights[:, :, :1])]
inputs = np.array([1., -1., 1.]).reshape(3, 1, 1)


def sigmoid(a):
    return .5 + .5 * np.tanh(a / 2)


def evaluate(params, xs=inputs, target=.2, return_dx=False):
    w, b = params
    width = w.shape[1]
    h = np.zeros((width, 1))
    previous_cell = np.zeros_like(h)
    history = []
    for x in xs:
        joined = np.vstack([h, x])
        a = w @ joined + b
        f, i, o = sigmoid(a[0]), sigmoid(a[1]), sigmoid(a[3])
        g = np.tanh(a[2])
        cell = f * previous_cell + i * g
        h = o * np.tanh(cell)
        history.append((joined, previous_cell, f, i, g, o, cell))
        previous_cell = cell

    error = h - target
    loss, dh = .5 * np.sum(error**2), error
    dw, db = np.zeros_like(w), np.zeros_like(b)
    dx = np.zeros_like(xs)
    dc_next = np.zeros_like(h)
    for t in reversed(range(len(history))):
        state = history[t]
        joined, old, f, i, g, o, cell = state
        exposed = np.tanh(cell)
        do = dh * exposed
        dc = dc_next + dh * o * (1 - exposed**2)
        df, di, dg = dc * old, dc * g, dc * i
        dc_next = dc * f
        da = np.stack([df*f*(1-f), di*i*(1-i), dg*(1-g*g), do*o*(1-o)])
        db += da
        dw += da @ joined.T
        dj = (w.transpose(0, 2, 1) @ da).sum(axis=0)
        dh, dx[t] = dj[:width], dj[width:]
    if return_dx:
        return dx
    return loss, [dw, db], h


if __name__ == "__main__":
    params = initial
    for step in range(20):
        loss, grads, prediction = evaluate(params)
        if step == 0:
            print("Initial objective", loss, "gradients", grads)
        params = [w - 0.01 * g for w, g in zip(params, grads)]
    loss, _, prediction = evaluate(params)
    print("Final objective on same data", loss, "output", prediction)
