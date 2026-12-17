"""NumPy. Memorize the reversal of one short message using teacher forcing."""
import numpy as np

names = ['A', 'B', 'stop', 'start']
basis = np.eye(4)
# Each row of the identity supplies a one-hot token feature.
source = (0, 1)
labels = (1, 0, 2)
rng = np.random.default_rng(7)
width = 5
initial = [rng.normal(0, .35, shape) for shape in (
    (width, width+4), (width, width+4), (3, width)
)]


def step(w, state, token):
    joined = np.concatenate((state, basis[token]))
    return np.tanh(w @ joined), joined


def evaluate(params, xs=source, ys=labels):
    encoder, decoder, read = params
    state = np.zeros(width)
    enc, dec = [], []
    for token in xs:
        state, joined = step(encoder, state, token)
        enc.append((state, joined))
    loss = 0.
    predictions = []
    for token, target in zip((3,) + ys[:-1], ys, strict=True):
        state, joined = step(decoder, state, token)
        scores = read @ state
        logits = scores - scores.max()
        p = np.exp(logits) / np.exp(logits).sum()
        loss += np.log(np.exp(logits).sum()) - logits[target]
        predictions.append(names[p.argmax()])
        p[target] -= 1
        dec.append((state, joined, p))

    de, dd, dr = grads = list(map(np.zeros_like, params))
    dh = np.zeros(width)
    for state, joined, dy in reversed(dec):
        dr += np.outer(dy, state)
        da = (dh + read.T @ dy) * (1 - state**2)
        dd += np.outer(da, joined)
        dh = (decoder.T @ da)[:width]
    # The decoder's initial state was the encoder's last state.
    for state, joined in reversed(enc):
        da = dh * (1 - state**2)
        de += np.outer(da, joined)
        dh = (encoder.T @ da)[:width]
    return loss, grads, predictions


def generate(params, xs=source, limit=6):
    encoder, decoder, read = params
    state = np.zeros(width)
    for token in xs:
        state, _ = step(encoder, state, token)
    token = 3
    result = []
    for _ in range(limit):
        state, _ = step(decoder, state, token)
        token = (read @ state).argmax()
        result.append(names[token])
        if token == 2:
            break
    return result


if __name__ == "__main__":
    params = initial
    for epoch in range(100):
        loss, grads, _ = evaluate(params)
        params = [w - .05 * g for w, g in zip(params, grads)]
    print("Forced", evaluate(params)[2], "free", generate(params))
    print("Held-out BA", generate(params, (1, 0)))
