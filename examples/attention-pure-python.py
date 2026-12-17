"""Standard Python. All three projections begin at the identity."""
from math import exp, sqrt


def transpose(a):
    return [list(col) for col in zip(*a)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def multiply(a, b, scale=1.):
    return [[dot(row, col) / scale for col in transpose(b)] for row in a]


def softmax(row):
    weights = [exp(s - max(row)) for s in row]
    return [w / sum(weights) for w in weights]


def evaluate():
    x = [[1, 0], [0, 1], [1, 1]]
    q = k = v = x
    scale = sqrt(len(k[0]))
    logits = multiply(q, transpose(k), scale)
    p = [softmax(row) for row in logits]
    out = multiply(p, v)
    dout = [[1, 0], [0, 0], [0, 0]]
    dv = multiply(transpose(p), dout)
    dp = multiply(dout, transpose(v))
    ds = []
    for probs, incoming in zip(p, dp):
        baseline = dot(probs, incoming)
        ds.append([a*(b-baseline) for a, b in zip(probs, incoming)])
    dq = multiply(ds, k, scale)
    dk = multiply(transpose(ds), q, scale)
    gradients = [multiply(transpose(x), g) for g in (dq, dk, dv)]
    return out[0][0], gradients, out


if __name__ == "__main__":
    print("Probe, gradients and output", evaluate())
