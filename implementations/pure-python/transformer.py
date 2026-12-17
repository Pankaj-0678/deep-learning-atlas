"""One causal head at initialization, using only the standard library."""
from math import exp, sqrt, tanh, log


def normalize(row):
    center = sum(row) / len(row)
    variance = sum((v-center)**2 for v in row) / len(row)
    return [(v-center)/sqrt(variance+1e-5) for v in row]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def softmax(row):
    mass = [exp(v-max(row)) for v in row]
    return [m/sum(mass) for m in mass]


def forward():
    # Identity embeddings plus the positions in the numerical trace.
    rows = [[1., 0., 0.], [.1, 1., 0.], [1., .2, 0.]]
    normal = [normalize(row) for row in rows]
    result = []
    for t, x in enumerate(rows):
        # Identity projections. Only read keys and values through t.
        query, available = normal[t], normal[:t+1]
        weights = softmax([dot(query, k)/sqrt(3) for k in available])
        context = [dot(weights, column) for column in zip(*available)]
        y = [a+b for a, b in zip(x, context)]
        z = [a+.25*tanh(.5*b) for a, b in zip(y, normalize(y))]
        result.append(softmax(z))
    losses = [-log(p[i]) for p, i in zip(result, [1, 0, 1])]
    return sum(losses)/3, result


if __name__ == "__main__":
    print("Mean loss, probabilities", forward())
