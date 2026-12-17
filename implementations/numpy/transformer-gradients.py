"""NumPy. One causal head, pre-normalization, tied weights, manual gradients."""
import numpy as np

# 'we see we see' gives three input positions and three next-token labels.
ids = np.array([0, 1, 0])
labels = np.array([1, 0, 1])
embedding = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
position = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .2, 0.]])
initial = [embedding, position, np.ones(3), np.zeros(3)]
initial.extend(np.eye(3) for _ in range(4))  # Q, K, V and output maps
initial.extend([np.ones(3), np.zeros(3), .5 * np.eye(3), .25 * np.eye(3)])


def softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    mass = np.exp(shifted)
    return mass / mass.sum(axis=1, keepdims=True)


def norm(x, gain, bias):
    centered = x - x.mean(axis=1, keepdims=True)
    inv = 1 / np.sqrt((centered**2).mean(axis=1, keepdims=True) + 1e-5)
    z = centered * inv
    return z * gain + bias, (gain, z, inv)


def reverse_norm(dout, saved):
    gain, z, inv = saved
    u = dout * gain
    mean_u = u.mean(axis=1, keepdims=True)
    mean_uz = (u * z).mean(axis=1, keepdims=True)
    dx = inv * (u - mean_u - z * mean_uz)
    return dx, (dout * z).sum(axis=0), dout.sum(axis=0)


def evaluate(params, tokens=ids, targets=labels, trace=False):
    e, pos, g1, b1, wq, wk, wv, wo, g2, b2, a, b = params
    x = e[tokens] + pos
    n, cache1 = norm(x, g1, b1)
    q, k, v = n @ wq, n @ wk, n @ wv
    scale = np.sqrt(q.shape[1])
    scores = q @ k.T / scale
    scores[np.triu_indices(len(x), 1)] = -np.inf
    p = softmax(scores)
    context = p @ v
    y = x + context @ wo
    m, cache2 = norm(y, g2, b2)
    hidden = np.tanh(m @ a)
    z = y + hidden @ b
    logits = z @ e.T
    probs = softmax(logits)
    rows = np.arange(len(tokens))
    shifted = logits - logits.max(axis=1, keepdims=True)
    losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[rows, targets]
    if trace:
        for name, value in [('input', x), ('norm1', n), ('attention', p),
                            ('context', context), ('residual', y), ('norm2', m),
                            ('hidden', hidden), ('output', z), ('logits', logits),
                            ('probabilities', probs), ('losses', losses)]:
            print(name, value.shape, value)

    dl = probs.copy()
    dl[rows, targets] -= 1
    dl /= len(rows)
    de = dl.T @ z
    dz = dl @ e
    db = hidden.T @ dz
    dh = (dz @ b.T) * (1 - hidden**2)
    da = m.T @ dh
    dy_branch, dg2, db2 = reverse_norm(dh @ a.T, cache2)
    dy = dz + dy_branch
    dwo = context.T @ dy
    dc = dy @ wo.T
    dv = p.T @ dc
    dp = dc @ v.T
    ds = p * (dp - (dp * p).sum(axis=1, keepdims=True))
    dq, dk = ds @ k / scale, ds.T @ q / scale
    dwq, dwk, dwv = [n.T @ grad for grad in (dq, dk, dv)]
    dn = dq @ wq.T + dk @ wk.T + dv @ wv.T
    dx_branch, dg1, db1 = reverse_norm(dn, cache1)
    dx = dy + dx_branch
    np.add.at(de, tokens, dx)  # Repeated IDs must accumulate, including both 'we' rows.
    grads = [de, dx, dg1, db1, dwq, dwk, dwv, dwo, dg2, db2, da, db]
    return losses.mean(), grads, probs


if __name__ == "__main__":
    loss, grads, _ = evaluate(initial, trace=True)
    print("Mean loss", loss, "embedding gradient", grads[0])
    params = initial
    for step in range(100):
        _, grads, _ = evaluate(params)
        params = [w - .05 * g for w, g in zip(params, grads)]
    loss, _, probs = evaluate(params)
    print("Training loss", loss, "predictions", probs.argmax(axis=1))
