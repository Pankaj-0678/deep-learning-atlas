import numpy as np

corpus = ["serve tea warm", "serve coffee warm",
          "pour tea slowly", "pour coffee slowly"]
words = sorted(set(" ".join(corpus).split()))
rows = [[words.index(w) for w in sentence.split()] for sentence in corpus]
counts = np.bincount([i for row in rows for i in row])
noise = counts ** 0.75
noise /= noise.sum()


def examples(cbow=False):
    for row in rows:
        for i, center in enumerate(row):
            context = row[max(0, i-1):i] + row[i+1:i+2]
            if cbow:
                yield context, center
            else:
                for target in context:
                    yield [center], target


def objective(E, U, ids, target, negatives=None):
    # A NumPy 1D array represents h. np.outer makes row/column roles explicit.
    h = E[ids].mean(axis=0)
    dU = np.zeros_like(U)
    if negatives is None:
        z = U @ h
        z -= z.max()
        weights = np.exp(z)
        loss = np.log(weights.sum()) - z[target]
        a = weights / weights.sum()
        a[target] -= 1
        dU = np.outer(a, h)
        dh = U.T @ a
    else:
        chosen = [target, *negatives]
        z = U[chosen] @ h
        y = np.zeros_like(z)
        y[0] = 1
        loss = (np.logaddexp(0, z) - y * z).sum()
        a = np.exp(-np.logaddexp(0, -z)) - y
        np.add.at(dU, chosen, np.outer(a, h))
        dh = U[chosen].T @ a
    dE = np.zeros_like(E)
    np.add.at(dE, ids, dh / len(ids))
    return loss, dE, dU


def train(cbow=False, sampled=False, epochs=60):
    rng = np.random.default_rng(7)
    E, U = rng.normal(0., 0.15, (2, len(words), 4))
    pairs = list(examples(cbow))
    for _ in range(epochs):
        rng.shuffle(pairs)
        for ids, target in pairs:
            neg = rng.choice(len(words), 3, p=noise) if sampled else None
            loss, dE, dU = objective(E, U, ids, target, neg)
            E -= 0.1 * dE
            U -= 0.1 * dU
    return E, U


if __name__ == "__main__":
    for cbow, sampled in [(False, False), (True, False), (False, True)]:
        E, U = train(cbow, sampled)
        unit = E / np.linalg.norm(E, axis=1, keepdims=True)
        scores = unit @ unit[words.index("tea")]
        order = np.argsort(-scores)
        print("CBOW", cbow, "sampled", sampled)
        print([(words[i], round(float(scores[i]), 3)) for i in order])
