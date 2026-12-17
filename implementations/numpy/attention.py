"""NumPy. Fit one selected coordinate of a three-token attention head."""
import numpy as np

tokens = np.array([[1., 0.], [0., 1.], [1., 1.]])
initial = [np.eye(2) for _ in range(3)]


def evaluate(params, x=tokens, causal=False, return_dx=False):
    wq, wk, wv = params
    q, k, v = x @ wq, x @ wk, x @ wv
    scale = np.sqrt(k.shape[1])
    logits = q @ k.T / scale
    if causal:
        logits[np.triu_indices(len(x), k=1)] = -np.inf
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = mass / mass.sum(axis=1, keepdims=True)
    out = p @ v
    # Probe just the first coordinate. For training use a bounded loss.
    loss = out[0, 0]
    dout = np.zeros_like(out)
    dout[0, 0] = 1
    dv = p.T @ dout
    dp = dout @ v.T
    ds = p * (dp - (p * dp).sum(axis=1, keepdims=True))
    dq = ds @ k / scale
    dk = ds.T @ q / scale
    dx = dq @ wq.T + dk @ wk.T + dv @ wv.T
    grads = [x.T @ g for g in (dq, dk, dv)]
    if return_dx:
        return dx
    return loss, grads, out


if __name__ == "__main__":
    probe, gradients, output = evaluate(initial)
    print("Output", output, "probe", probe, "gradients", gradients)
    print("Input gradient", evaluate(initial, return_dx=True))
    # Move the probe toward zero by minimizing half its square.
    params = initial
    for step in range(20):
        probe, grads, _ = evaluate(params)
        params = [w - .01 * probe * g for w, g in zip(params, grads)]
    print("Updated probe", evaluate(params)[0])
