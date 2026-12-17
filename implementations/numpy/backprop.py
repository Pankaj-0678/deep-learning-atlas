"""NumPy. One column per observation, one row per feature."""
import numpy as np

initial = [np.array([[v]]) for v in (0.5, 0., 3., -1.)]


def evaluate(params, x=np.array([[2.]]), target=np.array([[1.]])):
    w, b, u, c = params
    z = w @ x + b
    h = np.maximum(z, 0)
    prediction = u @ h + c
    error = prediction - target
    loss = 0.5 * np.mean(error ** 2)
    dy = error / error.size
    du = dy @ h.T
    dc = dy.sum(axis=1, keepdims=True)
    dh = u.T @ dy
    dz = dh * (z > 0)
    dw = dz @ x.T
    db = dz.sum(axis=1, keepdims=True)
    return loss, [dw, db, du, dc], prediction


if __name__ == "__main__":
    params = initial
    for step in range(20):
        loss, grads, prediction = evaluate(params)
        if step == 0:
            print("Initial objective", loss, "gradients", grads)
        params = [w - 0.01 * g for w, g in zip(params, grads)]
    loss, _, prediction = evaluate(params)
    print("Final objective on same data", loss, "output", prediction)
