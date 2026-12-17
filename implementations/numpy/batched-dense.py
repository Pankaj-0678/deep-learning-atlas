"""Run with Python and NumPy. Each column is one observation."""
import numpy as np

x = np.array([[1., 0., 2.], [0., 1., 1.]])
target = np.array([[1., 4.5, 3.], [-1., 2., 6.]])
initial = (
    np.array([[1., -1.], [-1., 2.], [1., 1.]]),  # W: hidden by input
    np.array([[.5], [-.5], [-.5]]),             # b: one column
    np.array([[1., 2., 1.], [-1., 1., 2.]]),    # U: output by hidden
    np.array([[0.], [.5]]),                     # c: one column
)


def forward(params, inputs):
    w, b, u, c = params
    if b.shape != (w.shape[0], 1) or c.shape != (u.shape[0], 1):
        raise ValueError("Give each bias one column")
    z = w @ inputs + b
    h = np.maximum(z, 0.)
    return z, h, u @ h + c


def evaluate(params, inputs=x, targets=target):
    if inputs.ndim != 2 or not inputs.shape[1]:
        raise ValueError("Use a nonempty batch of columns")
    w, _, u, _ = params
    z, h, prediction = forward(params, inputs)
    if targets.shape != prediction.shape:
        raise ValueError("Supply one target for each prediction")
    error = prediction - targets
    loss = .5 * np.mean(error ** 2)

    # Average over outputs AND examples once, at the loss.
    dy = error / error.size
    du = dy @ h.T
    dc = dy.sum(axis=1, keepdims=True)

    # Sum the two outputs' requests, then close the inactive gates.
    dh = u.T @ dy
    dz = dh * (z > 0.)
    dw = dz @ inputs.T
    db = dz.sum(axis=1, keepdims=True)
    dx = w.T @ dz
    return loss, (dw, db, du, dc), dx, prediction


def accumulate(params, inputs, targets, chunk_size):
    """Match one batch update even when the last chunk is smaller."""
    if chunk_size < 1 or not inputs.shape[1] or targets.shape[1] != inputs.shape[1]:
        raise ValueError("Check chunk size and example counts")
    totals = [np.zeros_like(p) for p in params]
    for start in range(0, inputs.shape[1], chunk_size):
        part = slice(start, start + chunk_size)
        _, grads, _, _ = evaluate(params, inputs[:, part], targets[:, part])
        # The local mean already divided by the local number of entries.
        fraction = targets[:, part].size / targets.size
        for total, grad in zip(totals, grads):
            total += fraction * grad
    return totals


if __name__ == "__main__":
    params = initial
    loss, grads, dx, pred = evaluate(params)
    print("Predictions, loss", pred, loss)
    print("Gradients W, b, U, c", grads, "input gradient", dx)
    for step in range(20):
        grads = accumulate(params, x, target, chunk_size=2)
        params = tuple(p - .06 * g for p, g in zip(params, grads))
        if step == 0:
            print("After one update", evaluate(params)[0])
    print("Final training loss", evaluate(params)[0])
    print("New column (1,1)", forward(params, np.ones((2, 1)))[2])
