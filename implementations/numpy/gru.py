"""NumPy. GRU with reset applied before candidate multiplication."""
import numpy as np

# Shape (gates, hidden width, hidden width + input width).
weights = np.array([[.1, .4], [.2, -.3], [-.2, .5]])[:, None, :]
initial = [weights, np.zeros_like(weights[:, :, :1])]
inputs = np.array([1., -1., 1.]).reshape(3, 1, 1)


def sigmoid(a):
    return .5 + .5 * np.tanh(a / 2)


def evaluate(params, xs=inputs, target=.2, return_dx=False):
    w, b = params
    width = w.shape[1]
    h = np.zeros((width, 1))
    history = []
    for x in xs:
        joined = np.vstack([h, x])
        a = w[:2] @ joined + b[:2]
        reset, keep = sigmoid(a[0]), sigmoid(a[1])
        gated = np.vstack([reset * h, x])
        candidate = np.tanh(w[2] @ gated + b[2])
        history.append((joined, gated, reset, keep, candidate))
        h = keep * h + (1 - keep) * candidate

    error = h - target
    loss, dh = .5 * np.sum(error**2), error
    dw, db = np.zeros_like(w), np.zeros_like(b)
    dx = np.zeros_like(xs)
    for t in reversed(range(len(history))):
        state = history[t]
        joined, gated, reset, keep, candidate = state
        previous = joined[:width]
        dkeep = dh * (previous - candidate)
        da_candidate = dh * (1 - keep) * (1 - candidate**2)
        dgated = w[2].T @ da_candidate
        dreset = dgated[:width] * previous
        da = np.stack([dreset*reset*(1-reset), dkeep*keep*(1-keep)])
        dw[:2] += da @ joined.T
        dw[2] += da_candidate @ gated.T
        db[:2] += da
        db[2] += da_candidate
        dj = (w[:2].transpose(0, 2, 1) @ da).sum(axis=0)
        dh = dh * keep + dgated[:width] * reset + dj[:width]
        dx[t] = dgated[width:] + dj[width:]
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
